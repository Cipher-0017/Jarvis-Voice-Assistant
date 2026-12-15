"""Speech-to-text tuning helpers for the local Jarvis voice assistant.

Everything here runs locally and uses only packages that are already installed
(numpy and scipy). It provides:

- resolution of the new ``stt_*`` settings (with fallback to the old
  ``whisper_*`` keys),
- peak/loudness normalization plus a gentle 80 Hz high-pass filter,
- an automatic initial_prompt / hotword list built from routine triggers,
  the app allowlist and the command phrases,
- an editable mis-hearing correction table in ``~/.openjarvis``,
- confidence reporting and "looks like a command" detection,
- benchmark helpers (word error rate, model cache detection, WAV writing).
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("jarvis_voice")

SAMPLE_RATE = 16000
CORRECTIONS_PATH = Path.home() / ".openjarvis" / "stt_corrections.json"

# Shipped as the only example entry; the file is writable by the voice process
# (and by you), while the agent file tools remain blocked in ~/.openjarvis.
SEED_CORRECTIONS: Dict[str, str] = {"jarvis mude": "jarvis mute"}

# Kept deliberately short: a long prompt can hurt accuracy.
MAX_PROMPT_CHARS = 240
MAX_HOTWORD_CHARS = 200

COMMAND_PHRASES: Tuple[str, ...] = (
    "Jarvis",
    "confirm action",
    "cancel action",
    "stop listening",
    "mute",
    "remember that",
    "forget",
)

# Phrases that mean "this is a command, worth double-checking a low-confidence
# transcript before acting".
COMMAND_HINTS: Tuple[str, ...] = (
    "remember",
    "forget",
    "delete routine",
    "remove routine",
    "list routine",
    "make a routine",
    "create a routine",
    "close ",
    "mute",
    "stop listening",
)

BENCH_SENTENCES: Tuple[str, ...] = (
    "Jarvis, run the morning routine.",
    "Jarvis, remember that I prefer tea in the morning.",
    "Jarvis, open the file explorer.",
    "Jarvis, confirm action.",
    "Jarvis, what is the weather today?",
)

# Approximate download sizes, used only to ask before downloading.
MODEL_SIZE_HINTS: Dict[str, str] = {
    "tiny": "75 MB",
    "tiny.en": "75 MB",
    "base": "145 MB",
    "base.en": "145 MB",
    "small": "480 MB",
    "small.en": "480 MB",
    "distil-small.en": "320 MB",
    "medium": "1.5 GB",
    "medium.en": "1.5 GB",
    "large-v3-turbo": "1.6 GB",
    "distil-large-v3": "1.5 GB",
}

SELECTABLE_STT_MODELS: Tuple[str, ...] = (
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "distil-small.en",
    "medium",
    "medium.en",
    "large-v3-turbo",
    "distil-large-v3",
)

STT_PROFILES: Dict[str, Dict[str, Any]] = {
    "accurate": {
        "stt_model": "small.en",
        "stt_vad_filter": True,
        "stt_normalize_audio": True,
        "stt_highpass_hz": 80,
        "stt_auto_prompt": True,
        "stt_hotwords": True,
    },
    "balanced": {
        "stt_model": "base",
        "stt_vad_filter": True,
        "stt_normalize_audio": True,
        "stt_highpass_hz": 80,
        "stt_auto_prompt": True,
        "stt_hotwords": True,
    },
    "fast": {
        "stt_model": "tiny",
        "stt_vad_filter": True,
        "stt_normalize_audio": True,
        "stt_highpass_hz": 80,
        "stt_auto_prompt": False,
        "stt_hotwords": False,
    },
}


def _pick(config: Dict[str, Any], new: str, legacy: Optional[str], default: Any) -> Any:
    value = config.get(new)
    if value is None or value == "":
        if legacy:
            value = config.get(legacy)
    if value is None or value == "":
        value = default
    return value


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the effective speech-to-text settings."""
    model = str(_pick(config, "stt_model", "whisper_model", "base")).strip()
    device = str(_pick(config, "stt_device", "whisper_device", "cpu")).strip() or "cpu"
    compute = str(
        _pick(config, "stt_compute_type", "whisper_compute_type", "int8")
    ).strip() or "int8"
    language = _pick(config, "stt_language", "language", "en")
    language = str(language or "").strip()
    if language.lower() in ("auto", "none"):
        language = ""
    try:
        beam = max(1, int(config.get("stt_beam_size", 5)))
    except (TypeError, ValueError):
        beam = 5
    try:
        highpass = float(config.get("stt_highpass_hz", 80.0))
    except (TypeError, ValueError):
        highpass = 80.0
    try:
        threshold = float(config.get("stt_low_confidence_threshold", 0.45))
    except (TypeError, ValueError):
        threshold = 0.45
    return {
        "model": model or "base",
        "device": device,
        "compute_type": compute,
        "language": language or None,
        "beam_size": beam,
        "vad_filter": _as_bool(config.get("stt_vad_filter", True), True),
        "condition_on_previous_text": _as_bool(
            config.get("stt_condition_on_previous_text", False), False
        ),
        "initial_prompt": str(config.get("stt_initial_prompt") or "").strip(),
        "auto_prompt": _as_bool(config.get("stt_auto_prompt", True), True),
        "hotwords": _as_bool(config.get("stt_hotwords", True), True),
        "normalize_audio": _as_bool(config.get("stt_normalize_audio", True), True),
        "highpass_hz": max(0.0, highpass),
        "low_confidence_threshold": max(0.0, min(1.0, threshold)),
        "confirm_low_confidence": _as_bool(
            config.get("stt_confirm_low_confidence", True), True
        ),
        "corrections_enabled": _as_bool(
            config.get("stt_corrections_enabled", True), True
        ),
        "corrections_path": str(
            config.get("stt_corrections_path") or CORRECTIONS_PATH
        ),
    }


# ---------------------------------------------------------------------------
# Audio preprocessing
# ---------------------------------------------------------------------------

_HP_CACHE: Dict[float, Any] = {}


def _to_float(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio)
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    if data.dtype == np.int32:
        return data.astype(np.float32) / 2147483648.0
    return data.astype(np.float32, copy=False)


def preprocess(audio: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
    """Gentle high-pass + loudness normalization, without new dependencies."""
    resolved = settings(config)
    samples = np.nan_to_num(_to_float(audio))
    if samples.size == 0:
        return samples

    highpass = float(resolved["highpass_hz"])
    if highpass > 0 and samples.size > 64:
        try:
            from scipy import signal

            if highpass not in _HP_CACHE:
                nyquist = SAMPLE_RATE / 2.0
                _HP_CACHE[highpass] = signal.butter(
                    2, min(highpass, nyquist * 0.9) / nyquist,
                    btype="highpass", output="sos",
                )
            samples = signal.sosfilt(_HP_CACHE[highpass], samples).astype(np.float32)
        except Exception as exc:  # never lose the transcript over a filter
            logger.debug("High-pass filter unavailable: %s", exc)

    if not resolved["normalize_audio"]:
        return np.clip(samples, -1.0, 1.0)

    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms > 1e-5:
        target = 10 ** (-20.0 / 20.0)  # -20 dBFS
        gain = target / rms
        gain = min(gain, 8.0)  # at most +18 dB, never amplify room noise wildly
        peak = float(np.max(np.abs(samples)))
        if peak * gain > 0.98 and peak > 0:
            gain = 0.98 / peak
        samples = samples * gain
    return np.clip(samples, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Automatic initial prompt / hotwords
# ---------------------------------------------------------------------------

_PROMPT_CACHE: Dict[Tuple[Any, ...], str] = {}


def _routines_doc(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def _dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        text = re.sub(r"\s+", " ", str(item or "")).strip(" ,.;")
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _truncate_words(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,.;")


def build_prompt(
    config: Dict[str, Any],
    routines_path: Optional[str] = None,
) -> str:
    """Build a short initial_prompt from routines, apps and command phrases."""
    path = routines_path or str(
        config.get("routines_path") or (Path.home() / ".openjarvis" / "routines.json")
    )
    try:
        stat = Path(path).stat()
        stamp: Tuple[Any, ...] = (str(path), stat.st_mtime_ns, stat.st_size)
    except Exception:
        stamp = (str(path), 0, 0)
    explicit = str(config.get("stt_initial_prompt") or "").strip()
    auto = _as_bool(config.get("stt_auto_prompt", True), True)
    key = (stamp, explicit, auto)
    if key in _PROMPT_CACHE:
        return _PROMPT_CACHE[key]

    if not auto:
        text = _truncate_words(explicit, MAX_PROMPT_CHARS)
        _PROMPT_CACHE[key] = text
        return text

    doc = _routines_doc(path)
    names = [
        str(item.get("name") or "")
        for item in doc.get("routines", [])
        if isinstance(item, dict)
    ]
    triggers = [
        str(item.get("trigger") or "")
        for item in doc.get("routines", [])
        if isinstance(item, dict)
    ]
    apps = [str(name) for name in doc.get("apps", {}) if str(name).strip()]
    parts = [explicit] if explicit else []
    parts.extend(COMMAND_PHRASES)
    parts.extend(names[:12])
    parts.extend(triggers[:12])
    parts.extend(apps[:12])
    text = _truncate_words(", ".join(_dedupe(parts)), MAX_PROMPT_CHARS)
    _PROMPT_CACHE[key] = text
    return text


def build_hotwords(
    config: Dict[str, Any],
    routines_path: Optional[str] = None,
) -> str:
    """A shorter hotword list; faster-whisper 1.2.x supports hotwords."""
    if not _as_bool(config.get("stt_hotwords", True), True):
        return ""
    path = routines_path or str(
        config.get("routines_path") or (Path.home() / ".openjarvis" / "routines.json")
    )
    doc = _routines_doc(path)
    names = [
        str(item.get("name") or "")
        for item in doc.get("routines", [])
        if isinstance(item, dict)
    ]
    triggers = [
        str(item.get("trigger") or "")
        for item in doc.get("routines", [])
        if isinstance(item, dict)
    ]
    apps = [str(name) for name in doc.get("apps", {}) if str(name).strip()]
    parts: List[str] = ["Jarvis"]
    parts.extend(names[:10])
    parts.extend(triggers[:10])
    parts.extend(apps[:8])
    parts.extend(["confirm action", "cancel action", "remember that", "forget"])
    return _truncate_words(", ".join(_dedupe(parts)), MAX_HOTWORD_CHARS)


def routine_triggers(config: Dict[str, Any], routines_path: Optional[str] = None) -> List[str]:
    path = routines_path or str(
        config.get("routines_path") or (Path.home() / ".openjarvis" / "routines.json")
    )
    doc = _routines_doc(path)
    result = []
    for item in doc.get("routines", []):
        if isinstance(item, dict):
            trigger = normalize(str(item.get("trigger") or ""))
            if trigger:
                result.append(trigger)
    return result


# ---------------------------------------------------------------------------
# Mis-hearing corrections
# ---------------------------------------------------------------------------

_CORRECTIONS_CACHE: Dict[str, Tuple[Any, Dict[str, str]]] = {}


def ensure_corrections_file(path: str = "") -> Path:
    """Create the seed corrections file once; never overwrite a real one."""
    target = Path(path) if path else CORRECTIONS_PATH
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(SEED_CORRECTIONS, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info("Created %s with the example correction.", target)
    return target


def _read_corrections(path: Path) -> Dict[str, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        logger.warning("%s must contain a JSON object; ignoring it.", path)
        return {}
    result: Dict[str, str] = {}
    for wrong, right in raw.items():
        if not isinstance(wrong, str) or not isinstance(right, str):
            continue
        wrong = re.sub(r"\s+", " ", wrong).strip()
        right = re.sub(r"\s+", " ", right).strip()
        if wrong and right:
            result[wrong] = right
    return result


def load_corrections(path: str = "") -> Dict[str, str]:
    """Load the correction table, hot-reloading when the file changes."""
    target = Path(path) if path else CORRECTIONS_PATH
    try:
        stat = target.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
    except Exception:
        stamp = (0, 0)
    key = str(target)
    cached = _CORRECTIONS_CACHE.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    result = _read_corrections(target)
    _CORRECTIONS_CACHE[key] = (stamp, result)
    return result


def apply_corrections(
    text: str, corrections: Dict[str, str]
) -> Tuple[str, List[Tuple[str, str]]]:
    """Replace known mis-hearings, returning the text and the applied pairs."""
    if not text or not corrections:
        return text, []
    hits: List[Tuple[str, str]] = []
    corrected = text
    for wrong, right in corrections.items():
        # Allow punctuation (commas, full stops) between the words, because
        # Whisper often inserts them: "Jarvis, mude" still matches.
        pattern = re.compile(
            r"\b" + r"[^a-z0-9]+".join(re.escape(part) for part in wrong.split()) + r"\b",
            re.IGNORECASE,
        )

        def _replace(match: "re.Match[str]", _right: str = right) -> str:
            hits.append((match.group(0), _right))
            return _right

        corrected = pattern.sub(_replace, corrected)
    return corrected, hits


# ---------------------------------------------------------------------------
# Confidence + command detection
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def looks_like_command(text: str, triggers: Sequence[str]) -> bool:
    norm = normalize(text)
    if not norm:
        return False
    for trigger in triggers:
        word = normalize(trigger)
        if word and (norm.startswith(word) or f"jarvis {word}" in norm):
            return True
    return any(hint in norm for hint in COMMAND_HINTS)


def transcribe_audio(
    model: Any,
    audio: np.ndarray,
    config: Dict[str, Any],
    prompt: Optional[str] = None,
    hotwords: Optional[str] = None,
) -> Dict[str, Any]:
    """Transcribe int16/float audio and report confidence information."""
    resolved = settings(config)
    samples = preprocess(audio, config)
    params: Dict[str, Any] = {
        "language": resolved["language"],
        "beam_size": resolved["beam_size"],
        "vad_filter": resolved["vad_filter"],
        "condition_on_previous_text": resolved["condition_on_previous_text"],
    }
    # Distilled Whisper models can loop when conditioned on initial_prompt/hotwords.
    is_distil = "distil" in str(resolved["model"]).lower()
    if not is_distil:
        if prompt is None:
            prompt = build_prompt(config)
        if prompt:
            params["initial_prompt"] = prompt
        if resolved["hotwords"]:
            if hotwords is None:
                hotwords = build_hotwords(config)
            if hotwords:
                params["hotwords"] = hotwords
    started = time.time()
    segments, info = model.transcribe(samples, **params)
    texts: List[str] = []
    logprobs: List[float] = []
    no_speech: List[float] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        texts.append(text)
        try:
            logprobs.append(float(segment.avg_logprob))
        except Exception:
            pass
        try:
            no_speech.append(float(segment.no_speech_prob))
        except Exception:
            pass
    if logprobs:
        confidence = float(np.exp(np.mean(logprobs)))
    else:
        confidence = 0.0
    return {
        "text": " ".join(texts).strip(),
        "confidence": max(0.0, min(1.0, confidence)),
        "avg_logprob": float(np.mean(logprobs)) if logprobs else None,
        "no_speech_prob": max(no_speech) if no_speech else None,
        "segments": len(texts),
        "language": getattr(info, "language", None),
        "duration": time.time() - started,
    }


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------

def normalize_words(text: str) -> List[str]:
    return [word for word in normalize(text).split() if word]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard word-level Levenshtein WER (0.0 = perfect)."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            cost = 0 if ref_word == hyp_word else 1
            current.append(
                min(
                    previous[j] + 1,          # deletion
                    current[j - 1] + 1,       # insertion
                    previous[j - 1] + cost,   # substitution
                )
            )
        previous = current
    return previous[-1] / len(ref)


def hf_hub_dir() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def find_cached_snapshot(model: str) -> Optional[Path]:
    """Return local HF snapshot path when faster-whisper model files exist on disk."""
    hub = hf_hub_dir()
    if not hub.exists():
        return None
    safe = model.replace("/", "--")
    patterns = [f"models--*--faster-whisper-{safe}", f"models--*--faster-{safe}"]
    if safe.startswith("distil-"):
        patterns.append(f"models--*--faster-distil-whisper-{safe[len('distil-'):]}")
    for pat in patterns:
        for folder in hub.glob(pat):
            snapshots = folder / "snapshots"
            if snapshots.exists():
                for snapshot in snapshots.iterdir():
                    if (snapshot / "model.bin").exists():
                        return snapshot
    return None


def model_cached(model: str) -> bool:
    """True when faster-whisper already has this model in the HF cache."""
    return find_cached_snapshot(model) is not None


def model_size_hint(model: str) -> str:
    return MODEL_SIZE_HINTS.get(model, "unknown size")


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write 16-bit mono PCM to a local WAV file."""
    import wave

    data = np.asarray(audio)
    if data.dtype != np.int16:
        data = np.clip(data * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data.tobytes())
