"""Multimodal first slice (Issue 3): media *inspection*, not understanding.

Honest scope — read this before using the results:

* :func:`inspect_media` returns **metadata only**: image format/dimensions
  (parsed from file headers with the standard library), simple colour
  statistics if Pillow happens to be installed, OCR text if tesseract
  happens to be installed, WAV header facts + loudness (RMS/peak), and
  ffprobe stream facts for other audio/video. It does **not** see what is
  in a picture, recognise objects/faces, or understand a scene. Every
  result carries ``"understanding": False`` and a ``"limits"`` note so
  callers (and the chat layer) cannot mistake metadata for vision.
* :func:`transcribe_audio` is a thin wrapper over an *external* speech
  model (whisper CLI / faster-whisper / openai-whisper) when one is
  installed. Kai Model itself has no speech model; without those optional
  tools it raises :class:`SetupRequired` with install instructions.

No hard dependencies: stdlib first, optional tools detected at runtime.
All subprocess calls use argv lists (never ``shell=True``).
"""

from __future__ import annotations

import array
import importlib
import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

try:  # package import (normal) / direct module import (fallback)
    from .ocr import OCRSetupRequired, ocr_image
except ImportError:  # pragma: no cover
    from ocr import OCRSetupRequired, ocr_image  # type: ignore

__all__ = ["SetupRequired", "TranscriptionSetupRequired", "inspect_media",
           "transcribe_audio"]


class SetupRequired(RuntimeError):
    """Raised when an optional external tool (e.g. whisper) is not installed."""


TranscriptionSetupRequired = SetupRequired

_LIMITS = ("metadata/OCR only — no vision or speech understanding; "
           "Kai Model cannot see image contents or hear audio meaning")
_FFMPEG_HINT = ("install ffmpeg for ffprobe: "
                "Ubuntu/Debian `sudo apt install ffmpeg`, macOS `brew install ffmpeg`")
_WHISPER_HINT = (
    "Speech transcription needs an external whisper model (Kai Model has none "
    "built in). Install one of:\n"
    "  pip install faster-whisper     (recommended, CPU-friendly)\n"
    "  pip install openai-whisper     (also provides the `whisper` CLI)\n"
    "Both need ffmpeg on PATH for non-WAV audio: "
    "Ubuntu/Debian `sudo apt install ffmpeg`, macOS `brew install ffmpeg`."
)
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
_AUDIO_EXTS = {".mp3", ".m4a", ".ogg", ".oga", ".flac", ".aac", ".opus", ".wma", ".aiff"}
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".3gp", ".wmv"}
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# --------------------------------------------------------------------------
# Image header parsing (stdlib only)
# --------------------------------------------------------------------------

def _png_info(data: bytes) -> dict | None:
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return {"format": "PNG", "width": width, "height": height,
            "bit_depth": data[24], "color_type": data[25]}


def _jpeg_info(data: bytes) -> dict | None:
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(data)
    # Start-of-frame markers carry dimensions (exclude DHT C4, JPG C8, DAC CC).
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
           0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while i + 1 < n:
        if data[i] != 0xFF:  # resync to next marker
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # standalone
            i += 2
            continue
        if marker == 0xDA or i + 3 >= n:  # start of scan / truncated
            break
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in sof and seg_len >= 8 and i + 2 + seg_len <= n + 2:
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return {"format": "JPEG", "width": width, "height": height,
                    "bit_depth": data[i + 4], "components": data[i + 9]}
        i += 2 + seg_len
    return {"format": "JPEG", "width": None, "height": None,
            "note": "no start-of-frame marker found in header bytes read"}


def _gif_info(data: bytes) -> dict | None:
    if len(data) < 10 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    width, height = struct.unpack("<HH", data[6:10])
    return {"format": "GIF", "width": width, "height": height,
            "version": data[3:6].decode("ascii")}


def _bmp_info(data: bytes) -> dict | None:
    if len(data) < 18 or data[:2] != b"BM":
        return None
    dib_size = struct.unpack("<I", data[14:18])[0]
    if dib_size >= 40 and len(data) >= 30:  # BITMAPINFOHEADER and later
        width, height = struct.unpack("<ii", data[18:26])
        return {"format": "BMP", "width": width, "height": abs(height),
                "bits_per_pixel": struct.unpack("<H", data[28:30])[0]}
    if dib_size == 12 and len(data) >= 24:  # BITMAPCOREHEADER
        width, height = struct.unpack("<HH", data[18:22])
        return {"format": "BMP", "width": width, "height": height,
                "bits_per_pixel": struct.unpack("<H", data[24:26])[0] if len(data) >= 26 else None}
    return {"format": "BMP", "width": None, "height": None}


def _webp_info(data: bytes) -> dict | None:
    if len(data) < 21 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:  # extended: 24-bit canvas-1
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return {"format": "WebP", "width": width, "height": height, "variant": "VP8X"}
    if chunk == b"VP8L" and len(data) >= 25:  # lossless: 14-bit dims-1 packed
        bits = int.from_bytes(data[21:25], "little")
        return {"format": "WebP", "width": (bits & 0x3FFF) + 1,
                "height": ((bits >> 14) & 0x3FFF) + 1, "variant": "VP8L"}
    if chunk == b"VP8 " and len(data) >= 30:  # lossy
        width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        return {"format": "WebP", "width": width, "height": height, "variant": "VP8"}
    return {"format": "WebP", "width": None, "height": None}


def _sniff_image(data: bytes) -> dict | None:
    for parser in (_png_info, _jpeg_info, _gif_info, _bmp_info, _webp_info):
        info = parser(data)
        if info is not None:
            return info
    return None


def _pil_stats(path: Path) -> dict:
    """Mode + mean colour/brightness via Pillow, only if it is installed."""
    if not _module_available("PIL"):
        return {"pil": {"available": False,
                        "note": "Pillow not installed (pip install Pillow) — "
                                "header metadata only"}}
    try:
        from PIL import Image

        with Image.open(path) as img:
            mode, size = img.mode, img.size
            small = img.convert("RGB")
            small.thumbnail((64, 64))  # bound the work on huge images
            pixels = list(small.getdata())
        count = max(len(pixels), 1)
        mean_rgb = [round(sum(px[c] for px in pixels) / count, 2) for c in range(3)]
        brightness = round(sum(0.299 * r + 0.587 * g + 0.114 * b
                               for r, g, b in pixels) / count, 2)
        return {"pil": {"available": True, "mode": mode, "size": list(size),
                        "mean_rgb": mean_rgb, "mean_brightness": brightness}}
    except Exception as exc:  # corrupt/unsupported image: report, don't fail
        return {"pil": {"available": True, "error": f"{type(exc).__name__}: {exc}"}}


def _inspect_image(path: Path, data: bytes, runner, run_ocr: bool) -> dict:
    result = {"kind": "image", "understanding": False, "limits": _LIMITS,
              "path": str(path), "size_bytes": path.stat().st_size}
    result.update(_sniff_image(data) or
                  {"format": None, "width": None, "height": None,
                   "note": "unrecognised image header (PNG/JPEG/GIF/BMP/WebP parsed)"})
    result.update(_pil_stats(path))
    if not run_ocr:
        result.update(ocr_text=None, ocr_note="OCR skipped (run_ocr=False)")
    elif shutil.which("tesseract") is None:
        result.update(ocr_text=None,
                      ocr_note="setup-required: tesseract not installed, so no OCR "
                               "text. Ubuntu/Debian `sudo apt install tesseract-ocr "
                               "tesseract-ocr-hin`, macOS `brew install tesseract "
                               "tesseract-lang`.")
    else:
        try:
            result.update(ocr_text=ocr_image(path, runner=runner), ocr_note="ok")
        except (OCRSetupRequired, RuntimeError) as exc:
            result.update(ocr_text=None, ocr_note=f"OCR failed: {exc}")
    return result


# --------------------------------------------------------------------------
# Audio / video
# --------------------------------------------------------------------------

def _inspect_wav(path: Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        channels, sampwidth = wav.getnchannels(), wav.getsampwidth()
        framerate, n_frames = wav.getframerate(), wav.getnframes()
        comptype = wav.getcomptype()
        raw = wav.readframes(n_frames)
    # Decode samples (all channels mixed) for RMS/peak loudness.
    if sampwidth == 1:        # 8-bit WAV samples are unsigned, centred at 128
        samples = [b - 128 for b in raw]
        full_scale = 128.0
    elif sampwidth == 3:      # 24-bit: no array typecode, decode manually
        samples = [int.from_bytes(raw[i:i + 3], "little", signed=True)
                   for i in range(0, len(raw) - 2, 3)]
        full_scale = float(1 << 23)
    elif sampwidth in (2, 4):
        samples = array.array("h" if sampwidth == 2 else "i")
        samples.frombytes(raw[:len(raw) - (len(raw) % sampwidth)])
        if sys.byteorder == "big":  # WAV is little-endian
            samples.byteswap()
        full_scale = float(1 << (8 * sampwidth - 1))
    else:
        samples, full_scale = [], 1.0
    if samples:
        peak = max(abs(s) for s in samples)
        rms = math.sqrt(sum(float(s) * s for s in samples) / len(samples))
    else:
        peak, rms = 0, 0.0
    return {
        "kind": "audio", "format": "WAV", "understanding": False,
        "limits": _LIMITS, "path": str(path), "size_bytes": path.stat().st_size,
        "channels": channels, "sample_rate_hz": framerate,
        "sample_width_bytes": sampwidth, "frames": n_frames,
        "duration_s": round(n_frames / framerate, 6) if framerate else None,
        "compression": comptype,
        "peak_normalized": round(peak / full_scale, 6),
        "rms_normalized": round(rms / full_scale, 6),
        "transcript": None,
        "transcript_note": "not transcribed by inspect_media; call "
                           "transcribe_audio() (needs an external whisper tool)",
    }


def _inspect_ffprobe(path: Path, kind_hint: str, runner) -> dict:
    result = {"kind": kind_hint, "understanding": False, "limits": _LIMITS,
              "path": str(path), "size_bytes": path.stat().st_size,
              "format": path.suffix.lstrip(".").upper() or None}
    if shutil.which("ffprobe") is None:
        result.update(streams=None,
                      probe_note=f"setup-required: ffprobe not installed — {_FFMPEG_HINT}")
        return result
    argv = ["ffprobe", "-v", "error", "-show_format", "-show_streams",
            "-of", "json", str(path)]
    try:
        proc = runner(argv, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        result.update(streams=None,
                      probe_note=f"setup-required: ffprobe not found — {_FFMPEG_HINT}")
        return result
    if proc.returncode != 0:
        result.update(streams=None,
                      probe_note=f"ffprobe failed (exit {proc.returncode}): "
                                 f"{(proc.stderr or '').strip()[:300]}")
        return result
    try:
        probe = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        result.update(streams=None, probe_note=f"ffprobe returned invalid JSON: {exc}")
        return result
    streams = []
    for stream in probe.get("streams", []):
        entry = {key: stream.get(key) for key in
                 ("codec_type", "codec_name", "width", "height",
                  "sample_rate", "channels", "duration")
                 if stream.get(key) is not None}
        streams.append(entry)
    fmt = probe.get("format", {})
    result["streams"] = streams
    result["container"] = {key: fmt.get(key) for key in
                           ("format_name", "duration", "size", "bit_rate")
                           if fmt.get(key) is not None}
    if any(s.get("codec_type") == "video" for s in streams):
        result["kind"] = "video"
    elif streams:
        result["kind"] = "audio"
    result["probe_note"] = "ok (ffprobe metadata only — no frames/speech analysed)"
    return result


def inspect_media(path, runner=subprocess.run, run_ocr: bool = True) -> dict:
    """Inspect a media file and return a JSON-friendly metadata dict.

    Dispatch is by magic bytes first, then file extension. Missing optional
    tools (tesseract/ffprobe/Pillow) produce ``setup-required`` notes in the
    result instead of raising. This is metadata + OCR only — the result
    always has ``"understanding": False``; it is not vision/speech
    understanding.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    if not p.is_file():
        raise ValueError(f"not a file: {p}")
    with p.open("rb") as fh:
        head = fh.read(262144)  # headers live at the front; JPEG SOF included
    ext = p.suffix.lower()

    if _sniff_image(head) is not None or ext in _IMAGE_EXTS:
        return _inspect_image(p, head, runner, run_ocr)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE" or ext == ".wav":
        try:
            return _inspect_wav(p)
        except (wave.Error, EOFError) as exc:
            return {"kind": "audio", "format": "WAV", "understanding": False,
                    "limits": _LIMITS, "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "error": f"unreadable WAV: {exc}"}
    if ext in _VIDEO_EXTS:
        return _inspect_ffprobe(p, "video", runner)
    if ext in _AUDIO_EXTS:
        return _inspect_ffprobe(p, "audio", runner)
    return {"kind": "unknown", "understanding": False, "limits": _LIMITS,
            "path": str(p), "size_bytes": p.stat().st_size,
            "note": "unrecognised media type (image/WAV headers parsed natively; "
                    "other audio/video need a known extension + ffprobe)"}


def transcribe_audio(path, runner=subprocess.run, model: str = "base",
                     language: str | None = None) -> str:
    """Transcribe speech with an external whisper tool; return plain text.

    Tries, in order: ``whisper`` CLI, ``faster-whisper``, ``openai-whisper``.
    Kai Model has no built-in speech model, so when none is installed this
    raises :class:`SetupRequired` with install instructions.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    if not p.is_file():
        raise ValueError(f"not a file: {p}")
    for label, value in (("model", model), ("language", language)):
        if value is not None and not _SAFE_TOKEN.match(str(value)):
            raise ValueError(f"invalid {label} {value!r}")

    if shutil.which("whisper") is not None:
        with tempfile.TemporaryDirectory(prefix="kai-whisper-") as tmp:
            argv = ["whisper", str(p), "--model", model,
                    "--output_format", "txt", "--output_dir", tmp]
            if language:
                argv += ["--language", language]
            try:
                proc = runner(argv, capture_output=True, text=True, check=False)
            except FileNotFoundError as exc:
                raise SetupRequired(_WHISPER_HINT) from exc
            if proc.returncode != 0:
                raise RuntimeError(
                    f"whisper CLI failed (exit {proc.returncode}): "
                    f"{(proc.stderr or '').strip()[:500]}")
            txt_files = sorted(Path(tmp).glob("*.txt"))
            if not txt_files:
                raise RuntimeError("whisper CLI produced no .txt transcript")
            return txt_files[0].read_text(encoding="utf-8",
                                          errors="replace").strip()

    if _module_available("faster_whisper"):
        faster_whisper = importlib.import_module("faster_whisper")
        whisper_model = faster_whisper.WhisperModel(model)
        segments, _info = whisper_model.transcribe(str(p), language=language)
        return " ".join(seg.text.strip() for seg in segments).strip()

    if _module_available("whisper"):  # openai-whisper package
        whisper = importlib.import_module("whisper")
        result = whisper.load_model(model).transcribe(
            str(p), **({"language": language} if language else {}))
        return str(result.get("text", "")).strip()

    raise SetupRequired(_WHISPER_HINT)
