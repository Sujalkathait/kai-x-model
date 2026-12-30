"""Tests for Issue 2 (OCR) + Issue 3 (multimodal first slice).

No network, no real tesseract/whisper needed: CLIs are faked with an
injectable runner, tool presence is monkeypatched, and PNG/WAV fixtures are
generated with the standard library.
"""
import json
import math
import struct
import sys
import tempfile
import unittest
import wave
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kai_model import multimodal, ocr
from kai_model.multimodal import SetupRequired, inspect_media, transcribe_audio
from kai_model.ocr import OCRSetupRequired, ocr_image, ocr_pdf, ocr_status


def fake_which(present):
    """shutil.which stand-in: only names in `present` resolve."""
    return lambda name: f"/usr/bin/{name}" if name in present else None


class RecordingRunner:
    """subprocess.run stand-in; `handler(argv) -> (rc, stdout, stderr)`."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def __call__(self, argv, **kwargs):
        assert isinstance(argv, list), "argv must be a list (no shell strings)"
        assert not kwargs.get("shell"), "shell=True is forbidden"
        self.calls.append(list(argv))
        rc, out, err = self.handler(argv)
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)


def make_png(path, width=3, height=2, rgb=(255, 0, 0)):
    def chunk(tag, payload):
        body = tag + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(
            ">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    Path(path).write_bytes(data)
    return path


def make_wav(path, seconds=0.5, rate=8000, amplitude=16384):
    frames = int(seconds * rate)
    samples = b"".join(
        struct.pack("<h", int(amplitude * math.sin(2 * math.pi * 440 * i / rate)))
        for i in range(frames))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples)
    return path


class TestOCR(unittest.TestCase):
    def test_ocr_status_shape(self):
        status = ocr_status()
        for key in ("tesseract", "ocrmypdf", "pdftoppm",
                    "pytesseract", "pdf2image", "pypdfium2"):
            self.assertIn(key, status)
            self.assertIn("available", status[key])
        self.assertIn("ready_image_ocr", status)
        self.assertIn("ready_pdf_ocr", status)
        json.dumps(status)  # must be JSON-friendly

    def test_ocr_image_fake_runner_argv(self):
        with tempfile.TemporaryDirectory() as d:
            img = make_png(Path(d) / "scan.png")
            runner = RecordingRunner(lambda argv: (0, "hello duniya\n", ""))
            with mock.patch.object(ocr.shutil, "which", fake_which({"tesseract"})):
                text = ocr_image(img, lang="eng+hin", runner=runner)
            self.assertEqual(text, "hello duniya")
            self.assertEqual(runner.calls,
                             [["tesseract", str(img), "stdout", "-l", "eng+hin"]])

    def test_ocr_image_missing_tool_setup_required(self):
        with tempfile.TemporaryDirectory() as d:
            img = make_png(Path(d) / "scan.png")
            with mock.patch.object(ocr.shutil, "which", fake_which(set())):
                with self.assertRaises(OCRSetupRequired) as ctx:
                    ocr_image(img)
            self.assertIn("tesseract-ocr-hin", str(ctx.exception))  # Hindi data
            self.assertIn("apt install", str(ctx.exception))
            self.assertIn("brew install", str(ctx.exception))

    def test_ocr_rejects_unsafe_lang_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            img = make_png(Path(d) / "scan.png")
            with self.assertRaises(ValueError):
                ocr_image(img, lang="eng; rm -rf /")
            with self.assertRaises(ValueError):
                ocr_image(img, lang="$(whoami)")
            with self.assertRaises(FileNotFoundError):
                ocr_image(Path(d) / "nope.png")

    def test_ocr_pdf_pdftoppm_plus_tesseract(self):
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "scanned.pdf"
            pdf.write_bytes(b"%PDF-1.4 fake")

            def handler(argv):
                if argv[0] == "pdftoppm":
                    prefix = argv[-1]
                    Path(prefix + "-1.png").write_bytes(b"page1")
                    Path(prefix + "-2.png").write_bytes(b"page2")
                    return 0, "", ""
                page = Path(argv[1]).name
                return 0, f"text of {page}\n", ""

            runner = RecordingRunner(handler)
            with mock.patch.object(ocr.shutil, "which",
                                   fake_which({"pdftoppm", "tesseract"})):
                text = ocr_pdf(pdf, runner=runner)
            self.assertEqual(text, "text of page-1.png\n\ntext of page-2.png")
            self.assertEqual(runner.calls[0][:4],
                             ["pdftoppm", "-png", "-r", "300"])

    def test_ocr_pdf_prefers_ocrmypdf_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "scanned.pdf"
            pdf.write_bytes(b"%PDF-1.4 fake")

            def handler(argv):
                sidecar = argv[argv.index("--sidecar") + 1]
                Path(sidecar).write_text("sidecar text\n", encoding="utf-8")
                return 0, "", ""

            runner = RecordingRunner(handler)
            with mock.patch.object(ocr.shutil, "which",
                                   fake_which({"ocrmypdf", "pdftoppm", "tesseract"})):
                self.assertEqual(ocr_pdf(pdf, runner=runner), "sidecar text")
            self.assertEqual([c[0] for c in runner.calls], ["ocrmypdf"])

    def test_ocr_pdf_no_backend_setup_required(self):
        # e.g. this machine: pdftoppm alone is not a complete backend.
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "scanned.pdf"
            pdf.write_bytes(b"%PDF-1.4 fake")
            with mock.patch.object(ocr.shutil, "which", fake_which({"pdftoppm"})), \
                 mock.patch.object(ocr, "_module_available", return_value=False):
                with self.assertRaises(OCRSetupRequired) as ctx:
                    ocr_pdf(pdf)
            self.assertIn("pdftoppm", str(ctx.exception))


class TestMultimodalImages(unittest.TestCase):
    def test_png_dimensions_and_honest_limits(self):
        with tempfile.TemporaryDirectory() as d:
            img = make_png(Path(d) / "red.png", width=3, height=2)
            with mock.patch.object(multimodal.shutil, "which", fake_which(set())):
                info = inspect_media(img)
            self.assertEqual(info["kind"], "image")
            self.assertEqual(info["format"], "PNG")
            self.assertEqual((info["width"], info["height"]), (3, 2))
            self.assertFalse(info["understanding"])
            self.assertIn("no vision", info["limits"])
            # No tesseract: note, not failure.
            self.assertIsNone(info["ocr_text"])
            self.assertIn("setup-required", info["ocr_note"])
            json.dumps(info)
            if info["pil"]["available"]:
                self.assertEqual(info["pil"]["mode"], "RGB")
                self.assertEqual(info["pil"]["mean_rgb"], [255.0, 0.0, 0.0])

    def test_image_ocr_text_when_tesseract_present(self):
        with tempfile.TemporaryDirectory() as d:
            img = make_png(Path(d) / "scan.png")
            runner = RecordingRunner(lambda argv: (0, "namaste\n", ""))
            with mock.patch.object(multimodal.shutil, "which",
                                   fake_which({"tesseract"})), \
                 mock.patch.object(ocr.shutil, "which", fake_which({"tesseract"})):
                info = inspect_media(img, runner=runner)
            self.assertEqual(info["ocr_text"], "namaste")

    def test_gif_bmp_jpeg_webp_headers(self):
        with tempfile.TemporaryDirectory() as d:
            gif = Path(d) / "a.gif"
            gif.write_bytes(b"GIF89a" + struct.pack("<HH", 7, 5) + b"\x00" * 10)
            bmp = Path(d) / "a.bmp"
            bmp.write_bytes(b"BM" + b"\x00" * 12 + struct.pack("<I", 40)
                            + struct.pack("<ii", 11, -4) + b"\x01\x00"
                            + struct.pack("<H", 24) + b"\x00" * 24)
            # JPEG: SOI + APP0 + SOF0 (height 9, width 13, 3 components)
            jpeg = Path(d) / "a.jpg"
            jpeg.write_bytes(
                b"\xff\xd8"
                b"\xff\xe0" + struct.pack(">H", 4) + b"ab"
                b"\xff\xc0" + struct.pack(">H", 11) + bytes([8])
                + struct.pack(">HH", 9, 13) + bytes([3]) + b"\x00" * 6
                + b"\xff\xd9")
            webp = Path(d) / "a.webp"  # VP8X canvas 20x10 stored as -1
            webp.write_bytes(b"RIFF" + struct.pack("<I", 22) + b"WEBP" + b"VP8X"
                             + struct.pack("<I", 10) + b"\x00" * 4
                             + (19).to_bytes(3, "little")
                             + (9).to_bytes(3, "little"))
            for path, fmt, wh in ((gif, "GIF", (7, 5)), (bmp, "BMP", (11, 4)),
                                  (jpeg, "JPEG", (13, 9)), (webp, "WebP", (20, 10))):
                with mock.patch.object(multimodal.shutil, "which", fake_which(set())):
                    info = inspect_media(path)
                self.assertEqual(info["format"], fmt, path)
                self.assertEqual((info["width"], info["height"]), wh, path)


class TestMultimodalAudioVideo(unittest.TestCase):
    def test_wav_metadata_and_rms(self):
        with tempfile.TemporaryDirectory() as d:
            wav_path = make_wav(Path(d) / "tone.wav")
            info = inspect_media(wav_path)
            self.assertEqual(info["kind"], "audio")
            self.assertEqual(info["format"], "WAV")
            self.assertEqual(info["channels"], 1)
            self.assertEqual(info["sample_rate_hz"], 8000)
            self.assertEqual(info["frames"], 4000)
            self.assertAlmostEqual(info["duration_s"], 0.5, places=6)
            # Sine at amplitude 16384/32768 = 0.5 full scale:
            # peak ~0.5, RMS ~0.5/sqrt(2).
            self.assertAlmostEqual(info["peak_normalized"], 0.5, delta=0.01)
            self.assertAlmostEqual(info["rms_normalized"], 0.5 / math.sqrt(2),
                                   delta=0.01)
            self.assertFalse(info["understanding"])
            json.dumps(info)

    def test_ffprobe_fake_runner(self):
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / "clip.mp4"
            video.write_bytes(b"\x00" * 32)
            payload = {
                "streams": [
                    {"codec_type": "video", "codec_name": "h264",
                     "width": 640, "height": 360, "duration": "2.0"},
                    {"codec_type": "audio", "codec_name": "aac",
                     "sample_rate": "48000", "channels": 2},
                ],
                "format": {"format_name": "mov,mp4", "duration": "2.0",
                           "size": "12345", "bit_rate": "500000"},
            }
            runner = RecordingRunner(lambda argv: (0, json.dumps(payload), ""))
            with mock.patch.object(multimodal.shutil, "which",
                                   fake_which({"ffprobe"})):
                info = inspect_media(video, runner=runner)
            self.assertEqual(info["kind"], "video")
            self.assertEqual(info["streams"][0]["codec_name"], "h264")
            self.assertEqual(info["streams"][1]["channels"], 2)
            self.assertEqual(info["container"]["duration"], "2.0")
            self.assertEqual(runner.calls[0][0], "ffprobe")
            self.assertIn("json", runner.calls[0])
            json.dumps(info)

    def test_ffprobe_missing_is_note_not_failure(self):
        with tempfile.TemporaryDirectory() as d:
            audio = Path(d) / "song.mp3"
            audio.write_bytes(b"ID3" + b"\x00" * 32)
            with mock.patch.object(multimodal.shutil, "which", fake_which(set())):
                info = inspect_media(audio)
            self.assertEqual(info["kind"], "audio")
            self.assertIsNone(info["streams"])
            self.assertIn("setup-required", info["probe_note"])
            self.assertFalse(info["understanding"])

    def test_unknown_and_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            blob = Path(d) / "data.bin"
            blob.write_bytes(b"\x01\x02\x03")
            self.assertEqual(inspect_media(blob)["kind"], "unknown")
            with self.assertRaises(FileNotFoundError):
                inspect_media(Path(d) / "nope.png")


class TestTranscribe(unittest.TestCase):
    def test_transcribe_setup_required_without_whisper(self):
        with tempfile.TemporaryDirectory() as d:
            wav_path = make_wav(Path(d) / "tone.wav", seconds=0.1)
            with mock.patch.object(multimodal.shutil, "which", fake_which(set())), \
                 mock.patch.object(multimodal, "_module_available",
                                   return_value=False):
                with self.assertRaises(SetupRequired) as ctx:
                    transcribe_audio(wav_path)
            self.assertIn("faster-whisper", str(ctx.exception))
            self.assertIn("ffmpeg", str(ctx.exception))

    def test_transcribe_whisper_cli_fake_runner(self):
        with tempfile.TemporaryDirectory() as d:
            wav_path = make_wav(Path(d) / "tone.wav", seconds=0.1)

            def handler(argv):
                out_dir = argv[argv.index("--output_dir") + 1]
                Path(out_dir, "tone.txt").write_text("hello world\n",
                                                     encoding="utf-8")
                return 0, "", ""

            runner = RecordingRunner(handler)
            with mock.patch.object(multimodal.shutil, "which",
                                   fake_which({"whisper"})):
                text = transcribe_audio(wav_path, runner=runner, language="hi")
            self.assertEqual(text, "hello world")
            argv = runner.calls[0]
            self.assertEqual(argv[:2], ["whisper", str(wav_path)])
            self.assertIn("--language", argv)
            self.assertIn("hi", argv)


if __name__ == "__main__":
    unittest.main()
