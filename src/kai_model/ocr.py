"""Optional OCR pipeline for scanned PDFs / images (Issue 2).

Kai Model's core is numpy-only, so OCR is an *optional* extra: this module
uses only the standard library and shells out to system tools when they are
installed. Nothing here is a hard dependency and importing this module never
fails because a tool is missing.

Backends, in preference order for PDFs:
  1. ``ocrmypdf --sidecar``            (best quality, handles layout)
  2. ``pdftoppm`` render + ``tesseract`` per page
  3. ``pytesseract`` + ``pdf2image``   (if those pip packages are installed)

Images go straight to the ``tesseract`` CLI (stdout mode).

When no usable backend exists, :class:`OCRSetupRequired` is raised with
install instructions instead of failing obscurely or returning empty text
that looks like a successful OCR of a blank page.

All subprocess calls use argv lists (never ``shell=True``) and the language
string is validated, so a crafted ``lang`` cannot inject shell commands.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["OCRSetupRequired", "INSTALL_HINT", "ocr_status", "ocr_image", "ocr_pdf"]


class OCRSetupRequired(RuntimeError):
    """Raised when no OCR backend is installed. Message says how to fix it."""


INSTALL_HINT = (
    "OCR needs external tools (Kai Model core stays numpy-only). Install:\n"
    "  Ubuntu/Debian: sudo apt install tesseract-ocr tesseract-ocr-hin poppler-utils\n"
    "                 (optional, better PDFs: sudo apt install ocrmypdf)\n"
    "  macOS:         brew install tesseract tesseract-lang poppler ocrmypdf\n"
    "  pip extras:    pip install pytesseract pdf2image pypdfium2 ocrmypdf\n"
    "                 (pytesseract/pdf2image still need the tesseract/poppler\n"
    "                  system binaries above; 'hin' data is needed for Hindi)"
)

# e.g. "eng", "eng+hin", "hin+eng", "chi_sim". Nothing else is ever passed
# to a subprocess, so reject anything that is not plain language codes.
_LANG_RE = re.compile(r"^[A-Za-z0-9_]+(\+[A-Za-z0-9_]+)*$")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def ocr_status() -> dict:
    """Report which OCR tools are available on this machine (JSON-friendly)."""
    tools = {
        "tesseract": shutil.which("tesseract"),
        "ocrmypdf": shutil.which("ocrmypdf"),
        "pdftoppm": shutil.which("pdftoppm"),
    }
    modules = {
        "pytesseract": _module_available("pytesseract"),
        "pdf2image": _module_available("pdf2image"),
        "pypdfium2": _module_available("pypdfium2"),
    }
    status = {
        name: {"available": path is not None, "path": path}
        for name, path in tools.items()
    }
    status.update(
        {name: {"available": ok, "path": None} for name, ok in modules.items()}
    )
    status["ready_image_ocr"] = tools["tesseract"] is not None
    status["ready_pdf_ocr"] = bool(
        tools["ocrmypdf"]
        or (tools["pdftoppm"] and tools["tesseract"])
        or (modules["pytesseract"] and modules["pdf2image"])
    )
    status["install_hint"] = None if status["ready_pdf_ocr"] else INSTALL_HINT
    return status


def _validate_file(path) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    if not p.is_file():
        raise ValueError(f"not a file: {p}")
    return p


def _validate_lang(lang: str) -> str:
    if not isinstance(lang, str) or len(lang) > 64 or not _LANG_RE.match(lang):
        raise ValueError(
            f"invalid OCR language {lang!r}: expected codes like 'eng' or 'eng+hin'"
        )
    return lang


def _run(runner, argv: list[str]) -> subprocess.CompletedProcess:
    """Run argv (list only, no shell); translate a missing binary to setup-required."""
    try:
        return runner(argv, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:  # binary vanished / PATH changed
        raise OCRSetupRequired(
            f"OCR tool not found ({argv[0]}).\n{INSTALL_HINT}"
        ) from exc


def _tesseract_text(path: Path, lang: str, runner, psm: int | None = None) -> str:
    argv = ["tesseract", str(path), "stdout", "-l", lang]
    if psm is not None:
        argv += ["--psm", str(psm)]
    result = _run(runner, argv)
    if result.returncode != 0:
        detail = (result.stderr or "").strip()[:500]
        raise RuntimeError(f"tesseract failed on {path} (exit {result.returncode}): {detail}")
    return (result.stdout or "").strip()


def ocr_image(path, lang: str = "eng+hin", runner=subprocess.run,
              psm: int | None = None) -> str:
    """OCR one image file with the tesseract CLI; return the extracted text.

    ``runner`` is injectable (defaults to ``subprocess.run``) so tests can
    fake the CLI. Raises :class:`OCRSetupRequired` if tesseract is absent.
    """
    p = _validate_file(path)
    lang = _validate_lang(lang)
    if psm is not None and not (isinstance(psm, int) and 0 <= psm <= 13):
        raise ValueError(f"invalid tesseract psm {psm!r}: expected int 0-13")
    if shutil.which("tesseract") is None:
        raise OCRSetupRequired(f"tesseract CLI not installed.\n{INSTALL_HINT}")
    return _tesseract_text(p, lang, runner, psm=psm)


def ocr_pdf(path, lang: str = "eng+hin", runner=subprocess.run,
            dpi: int = 300) -> str:
    """OCR a (scanned) PDF; return the extracted text, pages joined by blank lines.

    Prefers ocrmypdf's sidecar text, then pdftoppm+tesseract, then
    pytesseract+pdf2image. Raises :class:`OCRSetupRequired` when none of
    those backends is usable, naming what was found/missing.
    """
    p = _validate_file(path)
    lang = _validate_lang(lang)
    if not (isinstance(dpi, int) and 72 <= dpi <= 600):
        raise ValueError(f"invalid dpi {dpi!r}: expected int 72-600")

    # 1) ocrmypdf --sidecar (writes plain text next to an OCR'd PDF copy).
    if shutil.which("ocrmypdf") is not None:
        with tempfile.TemporaryDirectory(prefix="kai-ocr-") as tmp:
            sidecar = Path(tmp) / "sidecar.txt"
            argv = ["ocrmypdf", "--sidecar", str(sidecar), "-l", lang,
                    "--force-ocr", str(p), str(Path(tmp) / "out.pdf")]
            result = _run(runner, argv)
            if result.returncode != 0:
                detail = (result.stderr or "").strip()[:500]
                raise RuntimeError(
                    f"ocrmypdf failed on {p} (exit {result.returncode}): {detail}")
            return sidecar.read_text(encoding="utf-8", errors="replace").strip()

    # 2) pdftoppm renders pages to PNG, tesseract OCRs each page.
    if shutil.which("pdftoppm") is not None and shutil.which("tesseract") is not None:
        with tempfile.TemporaryDirectory(prefix="kai-ocr-") as tmp:
            prefix = Path(tmp) / "page"
            argv = ["pdftoppm", "-png", "-r", str(dpi), str(p), str(prefix)]
            result = _run(runner, argv)
            if result.returncode != 0:
                detail = (result.stderr or "").strip()[:500]
                raise RuntimeError(
                    f"pdftoppm failed on {p} (exit {result.returncode}): {detail}")
            pages = sorted(Path(tmp).glob("page-*.png")) or sorted(Path(tmp).glob("page*.png"))
            if not pages:
                raise RuntimeError(f"pdftoppm produced no pages for {p}")
            return "\n\n".join(_tesseract_text(page, lang, runner) for page in pages)

    # 3) pytesseract + pdf2image pip packages (still need system binaries).
    if _module_available("pytesseract") and _module_available("pdf2image"):
        import pytesseract  # optional extra, imported lazily
        from pdf2image import convert_from_path

        images = convert_from_path(str(p), dpi=dpi)
        return "\n\n".join(
            pytesseract.image_to_string(img, lang=lang).strip() for img in images
        )

    found = [name for name in ("tesseract", "ocrmypdf", "pdftoppm")
             if shutil.which(name) is not None]
    missing_note = (
        f" Found on this machine: {', '.join(found)} — but no complete backend "
        "(PDF OCR needs ocrmypdf, or pdftoppm + tesseract together)."
        if found else ""
    )
    raise OCRSetupRequired(f"No OCR backend available for PDF.{missing_note}\n{INSTALL_HINT}")
