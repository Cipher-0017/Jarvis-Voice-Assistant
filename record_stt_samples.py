"""Standalone resumable 16 kHz mono WAV recorder for STT benchmarking.

Uses ONLY the OpenJarvis venv Python + sounddevice (+ stdlib / numpy / scipy).
Records 20 generic command sentences from the current Windows default input
device with no key presses required:
  - Sentences 1..10: normal speaking volume/distance ("normal" group)
  - Sentences 11..20: quieter voice or further from microphone ("quiet" group)
Each prompt shows a 3-2-1 countdown, plays a soft beep, records 6 seconds,
writes 16 kHz mono int16 WAV to Desktop\\Jarvis\\stt-samples\\, and atomically
updates manifest.json so interrupted runs resume cleanly on next launch.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
RECORD_SECONDS = 6.0
SAMPLES_DIR = Path(__file__).resolve().parent / "stt-samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

TEST_SENTENCES: List[Dict[str, str]] = [
    # Group 1: normal voice (1..10)
    {"id": "sample_01", "group": "normal", "text": "Hey Jarvis, what time is it right now?"},
    {"id": "sample_02", "group": "normal", "text": "Open YouTube and search for calm focus music."},
    {"id": "sample_03", "group": "normal", "text": "Remind me to check the laundry in twenty minutes."},
    {"id": "sample_04", "group": "normal", "text": "What is nineteen times seven plus three?"},
    {"id": "sample_05", "group": "normal", "text": "Search my notes for pull day workout plan."},
    {"id": "sample_06", "group": "normal", "text": "Take a note: buy coffee beans tomorrow morning."},
    {"id": "sample_07", "group": "normal", "text": "What is the weather forecast for London today?"},
    {"id": "sample_08", "group": "normal", "text": "Start a twenty five minute focus session please."},
    {"id": "sample_09", "group": "normal", "text": "Close the Jarvis browser window right now."},
    {"id": "sample_10", "group": "normal", "text": "Stop listening and go back to sleep."},
    # Group 2: quieter / further from microphone (11..20)
    {"id": "sample_11", "group": "quiet", "text": "Jarvis, run the morning routine please."},
    {"id": "sample_12", "group": "quiet", "text": "Set a timer for ten minutes called tea."},
    {"id": "sample_13", "group": "quiet", "text": "Remember that I prefer quiet mornings."},
    {"id": "sample_14", "group": "quiet", "text": "Look up the latest Python release online."},
    {"id": "sample_15", "group": "quiet", "text": "What reminders do I have scheduled today?"},
    {"id": "sample_16", "group": "quiet", "text": "Read my notes inbox and wait a second."},
    {"id": "sample_17", "group": "quiet", "text": "Turn the speaker volume down to thirty percent."},
    {"id": "sample_18", "group": "quiet", "text": "Summarize what I copied to the clipboard."},
    {"id": "sample_19", "group": "quiet", "text": "Run diagnostics and give me a status report."},
    {"id": "sample_20", "group": "quiet", "text": "Thanks Jarvis, that is all for now."},
]


def _beep() -> None:
    try:
        import winsound

        winsound.Beep(780, 120)
    except Exception:
        print("\a", end="", flush=True)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_manifest(path: Path) -> Dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("samples"), list):
                return data
        except Exception:
            pass
    return {"version": 1, "sample_rate": SAMPLE_RATE, "channels": CHANNELS, "samples": []}


def _pick_default_input_device(sd: Any) -> Tuple[int, str, int, int]:
    """Select the current Windows default non-mapper input device and a working (rate, ch)."""
    devices = list(sd.query_devices())
    hostapis = list(sd.query_hostapis())
    raw_def = sd.default.device[0]
    candidates: List[int] = []
    if isinstance(raw_def, int) and 0 <= raw_def < len(devices):
        candidates.append(raw_def)
    for ha in hostapis:
        idx = ha.get("default_input_device", -1)
        if isinstance(idx, int) and 0 <= idx < len(devices) and idx not in candidates:
            candidates.append(idx)

    def _probe(idx: int) -> Optional[Tuple[int, int]]:
        dev = devices[idx]
        max_ch = int(dev.get("max_input_channels", 0) or 0)
        if max_ch <= 0:
            return None
        def_rate = int(round(float(dev.get("default_samplerate") or 16000)))
        for ch in ([1, 2] if max_ch >= 2 else [1]):
            for r in (16000, def_rate, 48000, 44100):
                try:
                    sd.check_input_settings(device=idx, samplerate=r, channels=ch, dtype="int16")
                    return int(r), int(ch)
                except Exception:
                    continue
        return None

    for idx in candidates:
        nm = str(devices[idx].get("name", "")).strip()
        low = nm.lower()
        if "sound mapper" in low or "primary sound capture" in low or "stereo mix" in low or "loopback" in low:
            continue
        ok = _probe(idx)
        if ok is not None:
            return idx, nm, ok[0], ok[1]

    # Fallback: pick exact sd.default.device[0] if usable
    if candidates:
        idx = candidates[0]
        ok = _probe(idx)
        if ok is not None:
            return idx, str(devices[idx].get("name", "")).strip(), ok[0], ok[1]
    raise RuntimeError("No working default Windows input microphone found.")


def _resample_to_16k_mono(pcm: np.ndarray, in_rate: int, in_ch: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.int16)
    if in_ch > 1:
        arr = arr.reshape(-1, in_ch).mean(axis=1).astype(np.int16)
    if in_rate == SAMPLE_RATE or arr.size == 0:
        return arr.astype(np.int16)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(SAMPLE_RATE, in_rate)
        up = SAMPLE_RATE // g
        down = in_rate // g
        out = resample_poly(arr.astype(np.float32), up, down)
        return np.clip(out, -32768, 32767).astype(np.int16)
    except Exception:
        n_out = max(1, int(round(arr.size * SAMPLE_RATE / float(in_rate))))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        out = np.interp(x_new, x_old, arr.astype(np.float32))
        return np.clip(out, -32768, 32767).astype(np.int16)


def _record_clip(sd: Any, dev_idx: int, rate: int, ch: int, seconds: float) -> np.ndarray:
    q: "queue.Queue[bytes]" = queue.Queue()
    target_frames = int(round(rate * seconds))

    def cb(indata, frames, _time_info, _status) -> None:
        q.put(bytes(indata))

    chunks: List[bytes] = []
    collected = 0
    bytes_per_frame = 2 * ch
    with sd.RawInputStream(
        samplerate=rate,
        blocksize=max(256, int(rate * 0.08)),
        device=dev_idx,
        channels=ch,
        dtype="int16",
        callback=cb,
    ):
        deadline = time.time() + seconds + 2.0
        while collected < target_frames and time.time() < deadline:
            try:
                blk = q.get(timeout=0.3)
                chunks.append(blk)
                collected += len(blk) // bytes_per_frame
            except queue.Empty:
                continue

    pcm_raw = np.frombuffer(b"".join(chunks), dtype=np.int16)
    mono_16k = _resample_to_16k_mono(pcm_raw, rate, ch)
    exact_samples = int(round(SAMPLE_RATE * seconds))
    if mono_16k.size > exact_samples:
        mono_16k = mono_16k[:exact_samples]
    return mono_16k


def _write_wav_16k_mono(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
    os.replace(tmp, path)


def main() -> int:
    import sounddevice as sd

    redo_all = "--redo-all" in sys.argv
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "sample_rate": SAMPLE_RATE, "channels": CHANNELS, "samples": []} if redo_all else _load_manifest(MANIFEST_PATH)

    by_id: Dict[str, Dict[str, Any]] = {}
    for row in manifest.get("samples", []):
        if isinstance(row, dict) and row.get("id"):
            wav_p = SAMPLES_DIR / str(row.get("file") or "")
            if wav_p.is_file() and wav_p.stat().st_size > 1000:
                by_id[str(row["id"])] = row

    dev_idx, dev_name, in_rate, in_ch = _pick_default_input_device(sd)
    print("Jarvis STT Sample Recorder (16 kHz mono WAV)")
    print("==========================================")
    print(f"Default microphone: [{dev_idx}] {dev_name} ({in_rate} Hz, {in_ch} ch)")
    print(f"Output directory:   {SAMPLES_DIR}")
    print(f"Already recorded:   {len(by_id)} / {len(TEST_SENTENCES)} sentences (resumable)")
    print()

    if len(by_id) >= len(TEST_SENTENCES):
        print("All 20 sentences are already recorded. Run with --redo-all to re-record.")
        return 0

    last_group = None
    try:
        for idx, item in enumerate(TEST_SENTENCES, 1):
            sid = item["id"]
            if sid in by_id:
                print(f"[{idx:02d}/20] {sid} already exists; skipping.")
                continue
            grp = item["group"]
            if grp != last_group:
                last_group = grp
                print()
                if grp == "normal":
                    print(">>> PART 1 (1-10): Speak in your NORMAL voice at your usual desk distance. <<<")
                else:
                    print(">>> PART 2 (11-20): Speak QUIETER or FURTHER from the mic. <<<")
                time.sleep(1.5)

            print(f"\n[{idx:02d}/20] ({grp.upper()}) Read aloud:")
            print(f"    \"{item['text']}\"")
            for n in (3, 2, 1):
                print(f"  Starting in {n}...", flush=True)
                time.sleep(1.0)
            _beep()
            print("  RECORDING (6 seconds)...", flush=True)
            pcm = _record_clip(sd, dev_idx, in_rate, in_ch, RECORD_SECONDS)
            peak = int(np.max(np.abs(pcm))) if pcm.size else 0
            rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if pcm.size else 0.0
            fname = f"{sid}_{grp}.wav"
            _write_wav_16k_mono(SAMPLES_DIR / fname, pcm)
            print(f"  Saved {fname} (duration={pcm.size / SAMPLE_RATE:.2f}s, rms={rms:.0f}, peak={peak})")

            by_id[sid] = {
                "id": sid,
                "index": idx,
                "group": grp,
                "file": fname,
                "reference": item["text"],
                "sample_rate": SAMPLE_RATE,
                "channels": CHANNELS,
                "duration_sec": round(pcm.size / float(SAMPLE_RATE), 2),
                "rms": round(rms, 1),
                "peak": peak,
                "device_name": dev_name,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            ordered = [by_id[s["id"]] for s in TEST_SENTENCES if s["id"] in by_id]
            _atomic_write_json(
                MANIFEST_PATH,
                {"version": 1, "sample_rate": SAMPLE_RATE, "channels": CHANNELS, "samples": ordered},
            )
    except KeyboardInterrupt:
        print("\nInterrupted cleanly. Progress was saved — re-run to resume remaining sentences.")
        return 130

    print("\nAll 20 sample clips recorded and saved to manifest.json.")
    print("Next step: run  jarvis_voice.py --stt-bench --real")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
