"""Local CPU neural TTS (Kokoro-82M via ONNX Runtime) + phrase cache + fallback.

Design constraints:
- CPUExecutionProvider only (zero GPU VRAM usage on 8 GB GPUs).
- Thread cap (tts_threads default 3) keeps CPU load modest.
- Sentence-level streaming: Sentence 1 plays while Sentence 2 renders.
- Pre-rendered cache for static non-personal acknowledgements in voice-cache/.
- Fully interruptible: stop_all() bumps epoch and halts sounddevice playback
  immediately (<100 ms), coordinating with SpeechController for SAPI fallback.
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("jarvis_tts")

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "models"
CACHE_DIR = SCRIPT_DIR / "voice-cache"
DEFAULT_KOKORO_MODEL = MODELS_DIR / "kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES = MODELS_DIR / "voices-v1.0.bin"

# Strictly non-personal static UI/voice phrases eligible for voice-cache/*.wav.
CACHEABLE_PHRASES = frozenset(
    {
        "yes sir?",
        "yes, sir?",
        "one moment.",
        "one moment, please.",
        "on it.",
        "done.",
        "done, sir.",
        "listening again.",
        "stopped.",
        "okay.",
        "got it.",
        "goodbye, sir.",
        "sorry, i didn't catch that.",
        "i didn't hear anything.",
        "muted. press control alt j to resume.",
    }
)


def clean_speech_text(text: str) -> str:
    """Clean markdown, code, URLs, symbols, and units into speakable English."""
    t = str(text or "").strip()
    if not t:
        return ""
    t = re.sub(r"```.*?```", " Code block omitted. ", t, flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", " link ", t)
    t = re.sub(r"\bwww\.\S+", " link ", t)
    # Collapse long Windows paths safely for ears
    t = re.sub(r"[A-Za-z]:\\[^\s,;]+", "that file path", t)
    # Friendly units / symbols
    t = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*F\b", r"\1 degrees Fahrenheit", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*MiB\b", r"\1 megabytes", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*GiB\b", r"\1 gigabytes", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*MB\b", r"\1 megabytes", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*GB\b", r"\1 gigabytes", t)
    t = re.sub(r"[*_#>~|•]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _lang_for_voice(voice: str) -> str:
    if voice.startswith(("hf_", "hm_")):
        return "hi"
    if voice.startswith(("bf_", "bm_")):
        return "en-gb"
    return "en-us"


def has_hindi_voice(voices_path: Path = DEFAULT_KOKORO_VOICES) -> bool:
    """Return True if installed Kokoro voices binary includes Hindi ('hf_'/'hm_') voices."""
    try:
        vp = Path(voices_path)
        if not vp.is_file():
            return False
        with np.load(str(vp), allow_pickle=False) as d:
            return any(k.startswith(("hf_", "hm_")) for k in d.files)
    except Exception:
        return False


def split_sentences(text: str) -> List[str]:
    """Split cleaned text into crisp speakable sentence chunks."""
    cleaned = clean_speech_text(text)
    if not cleaned:
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+", cleaned)
    out: List[str] = []
    for part in raw_parts:
        s = part.strip()
        if not s:
            continue
        if len(s) > 260:
            # Break overly long run-on sentences at commas/semicolons so first audio stays fast.
            sub_parts = re.split(r"(?<=[,;:])\s+", s)
            buf = ""
            for sp in sub_parts:
                cand = f"{buf} {sp}".strip() if buf else sp
                if len(cand) > 200 and buf:
                    out.append(buf)
                    buf = sp
                else:
                    buf = cand
            if buf:
                out.append(buf)
        else:
            out.append(s)
    return out


class LocalTTSEngine:
    """Thread-safe interruptible CPU TTS (Kokoro ONNX + static phrase cache)."""

    def __init__(
        self,
        *,
        model_path: Path = DEFAULT_KOKORO_MODEL,
        voices_path: Path = DEFAULT_KOKORO_VOICES,
        cache_dir: Path = CACHE_DIR,
        sapi_fallback: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self.cache_dir = Path(cache_dir)
        self.sapi_fallback = sapi_fallback

        self._model_lock = threading.Lock()
        self._kokoro: Any = None
        self._kokoro_threads: Optional[int] = None
        self._play_lock = threading.Lock()
        self._epoch_lock = threading.RLock()
        self._epoch = 0
        self._speaking = threading.Event()
        self._stop_event = threading.Event()
        self._active_stream: Any = None
        self.last_ttf_s: float = 0.0
        self.last_engine_used: str = ""

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def stop_all(self) -> bool:
        """Stop playback & cancel remaining sentence synthesis immediately (<100 ms)."""
        was_active = self._speaking.is_set()
        with self._epoch_lock:
            self._epoch += 1
            self._stop_event.set()
            stream = self._active_stream
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
        return was_active

    def _current_epoch(self) -> int:
        with self._epoch_lock:
            return self._epoch

    def _ensure_kokoro(self, threads: int = 3) -> Any:
        threads = max(1, min(4, int(threads)))
        with self._model_lock:
            if self._kokoro is not None and self._kokoro_threads == threads:
                return self._kokoro
            if not self.model_path.is_file() or not self.voices_path.is_file():
                raise FileNotFoundError(
                    f"Kokoro files missing in {self.model_path.parent}"
                )
            os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._kokoro = Kokoro.from_session(session, str(self.voices_path))
            self._kokoro_threads = threads
            return self._kokoro

    def warm_up(self, config: Dict[str, Any]) -> bool:
        """Preload Kokoro ONNX session on CPU at startup so first turn is instant."""
        engine = str(config.get("tts_engine", "kokoro") or "kokoro").lower()
        if engine != "kokoro":
            return False
        threads = int(config.get("tts_threads", 3) or 3)
        try:
            k = self._ensure_kokoro(threads=threads)
            voice = str(config.get("tts_voice", "bm_daniel") or "bm_daniel")
            lang = "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"
            k.create("Ready.", voice=voice, speed=float(config.get("tts_speed", 1.0) or 1.0), lang=lang)
            return True
        except Exception as exc:
            logger.warning("Kokoro warmup skipped (%s).", exc)
            return False

    def _cache_path(self, phrase: str, voice: str, speed: float) -> Optional[Path]:
        norm = re.sub(r"\s+", " ", (phrase or "").strip().lower())
        if norm not in CACHEABLE_PHRASES:
            return None
        key = hashlib.sha256(f"kokoro|{voice}|{speed:.2f}|{norm}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{key}.wav"

    def _synth_kokoro(self, sentence: str, voice: str, speed: float, threads: int) -> Tuple[np.ndarray, int]:
        import soundfile as sf

        cache_file = self._cache_path(sentence, voice, speed)
        if cache_file is not None and cache_file.is_file():
            try:
                data, sr = sf.read(str(cache_file), dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                return np.asarray(data, dtype=np.float32), int(sr)
            except Exception:
                pass

        kokoro = self._ensure_kokoro(threads=threads)
        lang = _lang_for_voice(voice)
        audio, sr = kokoro.create(sentence, voice=voice, speed=speed, lang=lang)
        pcm = np.asarray(audio, dtype=np.float32)

        if cache_file is not None and pcm.size > 0:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp.wav")
                sf.write(str(tmp), pcm, int(sr))
                os.replace(tmp, cache_file)
            except Exception:
                pass
        return pcm, int(sr)

    @staticmethod
    def compute_audio_envelope(chunk_f32: np.ndarray, bands: int = 16) -> Tuple[float, List[int]]:
        """Fast RMS + 16-band spectrum (0..100) from live float32 audio samples."""
        if chunk_f32.size == 0:
            return 0.0, [0] * bands
        rms = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))
        level = round(min(100.0, rms * 340.0), 1)
        try:
            n = chunk_f32.size
            win = np.hanning(n).astype(np.float32)
            spec = np.abs(np.fft.rfft(chunk_f32 * win))
            if spec.size < 4:
                return level, [int(level)] * bands
            edges = np.geomspace(1, spec.size - 1, bands + 1).astype(int)
            bars: List[int] = []
            for i in range(bands):
                lo = int(edges[i])
                hi = max(lo + 1, int(edges[i + 1]))
                mag = float(np.mean(spec[lo:hi])) / max(1.0, n * 0.03)
                bars.append(max(0, min(100, int(round(min(1.0, mag) * 100)))))
            return level, bars
        except Exception:
            return level, [int(level)] * bands

    def _play_pcm_chunk(
        self,
        pcm: np.ndarray,
        sr: int,
        my_epoch: int,
        on_audio_level: Optional[Callable[[float, List[int]], None]] = None,
    ) -> bool:
        """Play float32 mono PCM via sounddevice in ~40ms slices so stop_all aborts <100ms."""
        if pcm.size == 0 or self._current_epoch() != my_epoch:
            return False
        import sounddevice as sd

        block = max(256, int(sr * 0.04))
        try:
            stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
            with self._epoch_lock:
                if self._epoch != my_epoch:
                    stream.close()
                    return False
                self._active_stream = stream
            stream.start()
            pos = 0
            while pos < pcm.size:
                if self._current_epoch() != my_epoch or self._stop_event.is_set():
                    try:
                        stream.abort()
                    except Exception:
                        pass
                    return False
                end = min(pcm.size, pos + block)
                sl = pcm[pos:end]
                if on_audio_level is not None:
                    try:
                        lvl, bars = self.compute_audio_envelope(sl)
                        on_audio_level(lvl, bars)
                    except Exception:
                        pass
                chunk = np.ascontiguousarray(sl.reshape(-1, 1), dtype=np.float32)
                stream.write(chunk)
                pos = end
            return self._current_epoch() == my_epoch and not self._stop_event.is_set()
        except Exception as exc:
            logger.warning("Audio output error: %s", exc)
            return False
        finally:
            with self._epoch_lock:
                stream_cur = self._active_stream
                self._active_stream = None
            if stream_cur is not None:
                try:
                    stream_cur.stop()
                except Exception:
                    pass
                try:
                    stream_cur.close()
                except Exception:
                    pass

    def speak(
        self,
        text: str,
        config: Dict[str, Any],
        *,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
        on_audio_level: Optional[Callable[[float, List[int]], None]] = None,
        play_audio: bool = True,
    ) -> bool:
        """Speak *text* using configured engine, with sentence streaming & interrupt."""
        engine = str(config.get("tts_engine", "kokoro") or "kokoro").lower()
        if engine == "windows":
            if self.sapi_fallback is not None:
                self.last_engine_used = "windows"
                return self.sapi_fallback(text, config)
            return False

        sentences = split_sentences(text)
        if not sentences:
            return False

        voice = str(config.get("tts_voice", "bm_daniel") or "bm_daniel")
        speed = max(0.6, min(1.5, float(config.get("tts_speed", 1.0) or 1.0)))
        threads = int(config.get("tts_threads", 3) or 3)

        with self._play_lock:
            with self._epoch_lock:
                my_epoch = self._epoch
                self._stop_event.clear()
            self._speaking.set()
            if on_start is not None:
                on_start()

            t0 = time.perf_counter()
            audio_q: "queue.Queue[Optional[Tuple[np.ndarray, int]]]" = queue.Queue(maxsize=2)
            synth_err: List[Exception] = []

            def _producer() -> None:
                try:
                    for sent in sentences:
                        if self._current_epoch() != my_epoch or self._stop_event.is_set():
                            break
                        pcm, sr = self._synth_kokoro(sent, voice, speed, threads)
                        if self._current_epoch() != my_epoch or self._stop_event.is_set():
                            break
                        audio_q.put((pcm, sr))
                except Exception as exc:
                    synth_err.append(exc)
                finally:
                    try:
                        audio_q.put(None, timeout=1.0)
                    except Exception:
                        pass

            prod = threading.Thread(target=_producer, name="jarvis-tts-synth", daemon=True)
            prod.start()

            played_any = False
            aborted = False
            try:
                first_chunk = True
                while True:
                    if self._current_epoch() != my_epoch or self._stop_event.is_set():
                        aborted = True
                        break
                    try:
                        item = audio_q.get(timeout=0.05)
                    except queue.Empty:
                        if not prod.is_alive():
                            break
                        continue
                    if item is None:
                        break
                    pcm, sr = item
                    if first_chunk:
                        self.last_ttf_s = round(time.perf_counter() - t0, 3)
                        self.last_engine_used = "kokoro"
                        first_chunk = False
                        if self.last_ttf_s > 2.5:
                            logger.warning(
                                "Kokoro first-audio latency %.2fs exceeded 2.5s budget.",
                                self.last_ttf_s,
                            )
                    if play_audio:
                        if not self._play_pcm_chunk(pcm, sr, my_epoch, on_audio_level=on_audio_level):
                            aborted = True
                            break
                    played_any = True
            finally:
                self._stop_event.set()
                # Drain producer queue so it never deadlocks on put()
                while not audio_q.empty():
                    try:
                        audio_q.get_nowait()
                    except queue.Empty:
                        break
                if not aborted:
                    prod.join(timeout=1.5)
                if not aborted and play_audio:
                    time.sleep(0.22)
                self._speaking.clear()
                if on_end is not None:
                    on_end()

            if aborted:
                return False
            if played_any:
                return True
            if synth_err:
                logger.warning("Kokoro TTS failed (%s); falling back to Windows voice.", synth_err[0])
                if self.sapi_fallback is not None:
                    self.last_engine_used = "windows_fallback"
                    return self.sapi_fallback(text, config)
            return False

    def render_to_wav(self, text: str, config: Dict[str, Any], out_path: Path) -> bool:
        """Render cleaned *text* to WAV without playing (used by --test-mode / samples)."""
        import soundfile as sf

        sentences = split_sentences(text)
        if not sentences:
            return False
        voice = str(config.get("tts_voice", "bm_daniel") or "bm_daniel")
        speed = max(0.6, min(1.5, float(config.get("tts_speed", 1.0) or 1.0)))
        threads = int(config.get("tts_threads", 3) or 3)
        chunks: List[np.ndarray] = []
        sr = 24000
        for s in sentences:
            pcm, sr = self._synth_kokoro(s, voice, speed, threads)
            chunks.append(pcm)
        full = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), full, sr)
        return out_path.is_file() and out_path.stat().st_size > 100


__all__ = [
    "CACHEABLE_PHRASES",
    "CACHE_DIR",
    "DEFAULT_KOKORO_MODEL",
    "DEFAULT_KOKORO_VOICES",
    "LocalTTSEngine",
    "clean_speech_text",
    "split_sentences",
]
