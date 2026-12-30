"""Dataset pipeline: collect -> clean -> prepare.

Reads your own files: TXT, MD, CSV, JSON, DOCX (zip+XML), PDF (basic text
extraction from uncompressed/flate streams). Q&A JSON/CSV becomes
"Q: ... A: ..." training text. Everything cleaned to plain text.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    for p in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
        paras.append("".join(t.text or "" for t in p.iter(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")))
    return "\n".join(paras)


def read_pptx(path: Path) -> str:
    """PPTX is zip+XML: pull text runs from each slide in order."""
    ns_a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    slides = []
    with zipfile.ZipFile(path) as z:
        names = sorted(
            (n for n in z.namelist()
             if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
            key=lambda n: int(re.search(r"slide(\d+)", n).group(1)))
        for name in names:
            root = ElementTree.fromstring(z.read(name))
            paras = ["".join(t.text or "" for t in para.iter(ns_a + "t"))
                     for para in root.iter(ns_a + "p")]
            slides.append("\n".join(x for x in paras if x.strip()))
    return "\n\n".join(slides)


def read_pdf(path: Path) -> str:
    """Basic extraction: pull text-showing operators from PDF streams.
    Works for simple text PDFs; scanned/image PDFs need OCR (roadmap)."""
    raw = path.read_bytes()
    texts = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
        chunk = m.group(1)
        try:
            chunk = zlib.decompress(chunk)
        except zlib.error:
            pass
        for s in re.findall(rb"\((?:\\.|[^()\\])*\)\s*Tj", chunk):
            inner = s[1:s.rfind(b")")]
            texts.append(inner.decode("latin-1").replace("\\(", "(").replace("\\)", ")"))
        for arr in re.findall(rb"\[(.*?)\]\s*TJ", chunk, re.S):
            parts = re.findall(rb"\((?:\\.|[^()\\])*\)", arr)
            texts.append("".join(p[1:-1].decode("latin-1") for p in parts))
    return "\n".join(texts)


def read_file(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        return clean(path.read_text(encoding="utf-8", errors="replace"))
    if ext == ".docx":
        return clean(read_docx(path))
    if ext == ".pptx":
        return clean(read_pptx(path))
    if ext == ".pdf":
        text = clean(read_pdf(path))
        if len(text) < 20:  # scanned/image PDF: OCR fallback if tools exist
            try:
                from .ocr import ocr_pdf
                text = clean(ocr_pdf(path))
            except Exception:
                pass  # setup-required: collect() reports it, never fakes text
        return text
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
        from .ocr import ocr_image
        return clean(ocr_image(path))
    if ext == ".csv":
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
        return clean(qa_rows_to_text(rows) or "\n".join(", ".join(str(v) for v in r.values()) for r in rows))
    if ext == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return clean(qa_rows_to_text(rows))
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return clean(qa_rows_to_text(data) or json.dumps(data, ensure_ascii=False))
        return clean(json.dumps(data, ensure_ascii=False))
    raise ValueError(f"Unsupported file type: {ext} (use txt/md/csv/json/docx/pptx/pdf or image with OCR)")


def qa_rows_to_text(rows: list[dict]) -> str:
    out = []
    for r in rows:
        keys = {k.lower(): k for k in r}
        q = r.get(keys.get("question", ""), r.get(keys.get("q", ""), ""))
        a = r.get(keys.get("answer", ""), r.get(keys.get("a", ""), ""))
        if q and a:
            out.append(f"Q: {q}\nA: {a}")
    return "\n\n".join(out)


def collect(paths: list[str | Path]) -> tuple[str, list[str]]:
    """Returns (combined_text, per-file report lines)."""
    texts, report = [], []
    for p in paths:
        path = Path(p)
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for f in files:
            if f.is_file() and f.suffix.lower() in (".txt", ".md", ".csv", ".json", ".jsonl", ".docx", ".pptx", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
                try:
                    text = read_file(f)
                    if text:
                        texts.append(text)
                        report.append(f"{f.name}: {len(text)} chars")
                    else:
                        report.append(f"{f.name}: 0 chars (scanned/image? "
                                      "OCR setup-required: python -m kai_model ocr --status)")
                except Exception as e:
                    report.append(f"{f.name}: SKIPPED ({e})")
    return clean("\n\n".join(texts)), report
