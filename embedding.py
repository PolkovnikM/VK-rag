"""Стадия 3. EMBEDDING: текст -> вектор из 384 чисел (fastembed, многоязычная MiniLM).

Важно: вопрос и документы кодируются ОДНОЙ моделью, иначе векторы нельзя сравнивать.
"""
from config import MODEL

_model = None


def _get_model():
    global _model
    if _model is None:                 # модель скачивается при первом запуске
        from fastembed import TextEmbedding
        _model = TextEmbedding(MODEL)
    return _model


def embed(texts):
    return [v.tolist() for v in _get_model().embed(texts)]
