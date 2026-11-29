"""Стадия 1. INGESTION: достаём текст из DOCX / PDF / MD.

Функция read_document(path) возвращает (название документа, [(заголовок раздела, текст), ...]).
Запуск для проверки:  python ingest.py
"""
import glob
import os
import re
import sys

from config import DOCS_DIR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Заголовок раздела в PDF и MD: "## 1. Название", "1. Название" или "1.Название"
# (в некоторых PDF после номера теряется пробел)
HEADING_RE = re.compile(r"^(?:#{2,6}\s+|\d{1,2}\.\s*(?=[A-Za-zА-Яа-яЁё]))", re.M)


def _split_plain(text):
    """PDF и MD: делим текст на разделы по строкам-заголовкам."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:                       # заголовков нет: первая строка = название, остальное = текст
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title = lines[0].lstrip("# ").strip() if lines else ""
        return title, [("", " ".join(" ".join(lines[1:]).split()))]
    title = " ".join(text[: matches[0].start()].replace("#", " ").split())
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[m.start():end].strip()
        head, _, body = block.partition("\n")
        sections.append((head.lstrip("# ").strip(), " ".join(body.split())))
    return title, sections


def read_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        from docx import Document
        title, sections, head, body = "", [], "", []
        for p in Document(path).paragraphs:
            if not p.text.strip():
                continue
            style = p.style.name
            if style == "Title":                      # название документа
                title = p.text.strip()
            elif style.startswith("Heading"):         # начало нового раздела
                if head or body:
                    sections.append((head, " ".join(body)))
                head, body = p.text.strip(), []
            else:                                     # обычный абзац
                body.append(p.text.strip())
        if head or body:
            sections.append((head, " ".join(body)))
        return title, sections
    if ext == ".pdf":
        from pypdf import PdfReader
        text = "\n".join(pg.extract_text() or "" for pg in PdfReader(path).pages)
        return _split_plain(text)
    if ext in (".md", ".txt"):
        with open(path, encoding="utf-8") as f:
            return _split_plain(f.read())
    return "", []


if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*"))):
        title, sections = read_document(path)
        print(f"{os.path.basename(path):22} разделов: {len(sections)}  | {title}")
