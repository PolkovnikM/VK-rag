"""Стадия 4 (запись). Загрузка кусков и их векторов в Qdrant.

Запуск:  python index.py
"""
import sys

from chunking import build_chunks
from config import COLLECTION, qdrant
from embedding import embed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    from qdrant_client.models import Distance, HnswConfigDiff, PointStruct, VectorParams

    chunks = build_chunks()
    print(f"Кусков: {len(chunks)}")
    vectors = embed([c["text"] for c in chunks])

    client = qdrant()
    if client.collection_exists(COLLECTION):          # индексируем заново с нуля
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),   # параметры индекса HNSW
    )
    client.upsert(COLLECTION, points=[
        PointStruct(id=i, vector=v, payload=c)       # payload: файл, заголовок, текст
        for i, (v, c) in enumerate(zip(vectors, chunks))
    ])
    print(f"Загружено в Qdrant: {len(vectors)} векторов размерности {len(vectors[0])}")


if __name__ == "__main__":
    main()
