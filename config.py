"""Общие настройки проекта. Всё, что можно захотеть поменять, лежит здесь."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")                  # папка с документами
EVAL_FILE = os.path.join(BASE_DIR, "eval_questions.json")  # эталонные вопросы

QDRANT_URL = "http://localhost:6333"
COLLECTION = "football"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # вектор из 384 чисел

MAX_CHARS = 900     # раздел длиннее режем по предложениям
CANDIDATES = 10     # сколько кандидатов берём у каждого поиска перед слиянием
RRF_K = 60          # константа Reciprocal Rank Fusion


def qdrant():
    """Подключение к Qdrant (импорт внутри, чтобы офлайн-режим работал без библиотеки)."""
    from qdrant_client import QdrantClient
    return QdrantClient(url=QDRANT_URL)
