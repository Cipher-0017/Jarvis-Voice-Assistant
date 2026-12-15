"""Soft local audio cues generated purely in code (no downloads).

Features:
- Short (<400 ms) smooth-enveloped sine/harmonic chimes for:
  wake, listening, done, error, approval, reminder, interrupted,
  plus optional ultra-soft thinking and tool cues (off by default).
- Per-type toggle in config (`cues_enabled`), overall `cue_volume` (0.0-1.0),
  and automatic quieter scaling during quiet hours (`quiet_hours`, e.g. 23:00-07:00).
- Never plays over active speech; falls back to winsound.Beep if sounddevice fails.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("jarvis_cues")

SAMPLE_RATE = 24000

DEFAULT_CUES_ENABLED: Dict[str, bool] = {
    "wake": True,
    "listening": True,
    "done": True,
    "error": True,
    "approval": True,
    "reminder": True,
    "interrupted": True,
    "thinking": False,
    "tool": False,
}

# Precomputed cue specifications: list of (freq_hz, duration_ms, gain_rel)
_CUE_NOTES: Dict[str, List[Tuple[float, int, float]]] = {
    "wake": [(523.25, 75, 0.8), (659.25, 110, 0.9)],
    "listening": [(660.0, 80, 0.7)],
    "done": [(587.33, 75, 0.75), (783.99, 115, 0.85)],
    "error": [(392.0, 95, 0.85), (311.13, 145, 0.85)],
    "approval": [(659.25, 85, 0.9), (659.25, 110, 0.9)],
    "reminder": [(523.25, 85, 0.8), (659.25, 85, 0.85), (783.99, 130, 0.9)],
    "interrupted": [(466.16, 55, 0.75), (349.23, 75, 0.75)],
    "thinking": [(440.0, 50, 0.25)],
    "tool": [(587.33, 45, 0.25)],
}


def in_quiet_hours(quiet_spec: str = "23:00-07:00", now: Optional[datetime] = None) -> bool:
    """Return True if *now* falls inside HH:MM-HH:MM (supports midnight wrap)."""
    raw = (quiet_spec or "").strip()
    if "-" not in raw:
        return False
    try:
        start_s, end_s = [p.strip() for p in raw.split("-", 1)]
        sh, sm = [int(x) for x in start_s.split(":", 1)]
        eh, em = [int(x) for x in end_s.split(":", 1)]
        cur = now or datetime.now()
        cur_m = cur.hour * 60 + cur.minute
        start_m = sh * 60 + sm
        end_m = eh * 60 + em
    except Exception:
        return False
    if start_m == end_m:
        return False
    if start_m < end_m:
        return start_m <= cur_m < end_m
    return cur_m >= start_m or cur_m < end_m


def synthesize_cue(cue_name: str, volume: float = 0.35, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate a soft, smooth-enveloped float32 mono waveform (<400 ms)."""
    specs = _CUE_NOTES.get(cue_name, _CUE_NOTES["listening"])
    vol = max(0.0, min(1.0, float(volume)))
    if vol <= 0.0:
        return np.zeros(0, dtype=np.float32)

    pieces: List[np.ndarray] = []
    gap = np.zeros(int(sample_rate * 0.018), dtype=np.float32)
    total_samples = 0
    max_samples = int(sample_rate * 0.38)  # strictly under 400 ms

    for idx, (freq, dur_ms, rel) in enumerate(specs):
        n = min(int(sample_rate * (dur_ms / 1000.0)), max(64, max_samples - total_samples))
        if n <= 0:
            break
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        # Fundamental + subtle second harmonic for warm bell character
        wave = 0.88 * np.sin(2.0 * np.pi * freq * t) + 0.12 * np.sin(4.0 * np.pi * freq * t)
        fade = max(8, min(n // 3, int(sample_rate * 0.015)))
        env = np.ones(n, dtype=np.float32)
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        tone = (wave * env * (vol * rel * 0.35)).astype(np.float32)
        pieces.append(tone)
        total_samples += n
        if idx < len(specs) - 1 and (total_samples + gap.size) < max_samples:
            pieces.append(gap)
            total_samples += gap.size

    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


class CuePlayer:
    """Plays soft non-overlapping audio cues with quiet-hours attenuation."""

    def __init__(
        self,
        *,
        is_speaking_fn: Optional[Callable[[], bool]] = None,
        on_busy_start: Optional[Callable[[], None]] = None,
        on_busy_end: Optional[Callable[[], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.is_speaking_fn = is_speaking_fn
        self.on_busy_start = on_busy_start
        self.on_busy_end = on_busy_end

    def is_enabled(self, cue_name: str, config: Dict[str, Any]) -> bool:
        if not config.get("cue_sound_enabled", True):
            return False
        per_type = config.get("cues_enabled")
        if isinstance(per_type, dict) and cue_name in per_type:
            return bool(per_type[cue_name])
        return DEFAULT_CUES_ENABLED.get(cue_name, True)

    def effective_volume(self, config: Dict[str, Any], now: Optional[datetime] = None) -> float:
        vol = max(0.0, min(1.0, float(config.get("cue_volume", 0.35) or 0.35)))
        quiet_spec = str(config.get("quiet_hours", "23:00-07:00") or "23:00-07:00")
        if in_quiet_hours(quiet_spec, now=now):
            scale = float(config.get("quiet_hours_cue_scale", 0.35) or 0.35)
            vol *= max(0.0, min(1.0, scale))
        return vol

    def play(self, cue_name: str, config: Dict[str, Any], *, play_audio: bool = True) -> bool:
        if not self.is_enabled(cue_name, config):
            return False
        # Never play over active speech.
        if self.is_speaking_fn is not None and self.is_speaking_fn():
            return False

        vol = self.effective_volume(config)
        pcm = synthesize_cue(cue_name, volume=vol)
        if pcm.size == 0 or not play_audio:
            return pcm.size > 0

        with self._lock:
            if self.is_speaking_fn is not None and self.is_speaking_fn():
                return False
            if self.on_busy_start is not None:
                self.on_busy_start()
            try:
                import sounddevice as sd

                sd.play(pcm, SAMPLE_RATE, blocking=True)
                return True
            except Exception:
                # Fallback to built-in winsound tone
                try:
                    import winsound

                    notes = _CUE_NOTES.get(cue_name, _CUE_NOTES["listening"])
                    f, d, _ = notes[0]
                    winsound.Beep(int(f), int(d))
                    return True
                except Exception:
                    return False
            finally:
                time.sleep(0.05)
                if self.on_busy_end is not None:
                    self.on_busy_end()


__all__ = [
    "CuePlayer",
    "DEFAULT_CUES_ENABLED",
    "SAMPLE_RATE",
    "in_quiet_hours",
    "synthesize_cue",
]
