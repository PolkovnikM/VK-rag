"""Стадия 2. CHUNKING: раздел документа = один кусок.

Почему по разделам: в разделе законченная мысль, ответ не разрывается на границе.
К тексту куска добавляем название документа и заголовок, чтобы кусок был понятен сам по себе.
Запуск для проверки:  python chunking.py
"""
import glob
import os
import re
import sys

from config import DOCS_DIR, MAX_CHARS
from ingest import read_document

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _pieces(body):
    """Страховка: слишком длинный раздел режем по предложениям."""
    if len(body) <= MAX_CHARS:
        return [body]
    pieces, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", body):
        if cur and len(cur) + len(s) > MAX_CHARS:
            pieces.append(cur)
            cur = ""
        cur = (cur + " " + s).strip()
    if cur:
        pieces.append(cur)
    return pieces


def build_chunks():
    chunks = []
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*"))):
        title, sections = read_document(path)
        for head, body in sections:
            for piece in _pieces(body):
                chunks.append({
                    "source": os.path.basename(path),
                    "title": title,
                    "heading": head,
                    "text": ". ".join(x for x in (title, head, piece) if x),
                })
    return chunks


if __name__ == "__main__":
    chunks = build_chunks()
    for i, c in enumerate(chunks):
        print(f"#{i:02d} {c['source']:20} | {c['heading']} | {len(c['text'])} симв.")
    print(f"\nВсего кусков: {len(chunks)}")
