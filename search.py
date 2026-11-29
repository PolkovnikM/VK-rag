"""Стадия 4 (чтение). ПОИСК: вектор (Qdrant) + слова (BM25) + слияние RRF.

Запуск:
    python search.py "Какой штраф за красную карточку"
    python search.py "вопрос" --mode vector      # только по смыслу
    python search.py "вопрос" --mode bm25        # только по словам
    python search.py "вопрос" --offline          # без Qdrant (только BM25)
"""
import argparse
import math
import re
import sys
from collections import Counter

from chunking import build_chunks
from config import CANDIDATES, COLLECTION, RRF_K, qdrant
from prompt import build_prompt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

STOP = set("""и в во не на с со по к у о об от до за из для что как это или а но же бы ли при над под
какой какая какие какое каком какую каких кто где когда сколько можно нужно есть быть будет
если то ни да нет ещё еще уже весь все всё""".split())


def tokens(text):
    """Слова в нижнем регистре без стоп-слов. Обрезка до 5 букв - крошечный «стеммер»:
    красную / красной / красная -> «красн»."""
    return [w[:5] for w in re.findall(r"[0-9a-zа-яё]+", text.lower()) if w not in STOP]


class BM25:
    """Поиск по словам: чем реже слово в корпусе и чаще в куске, тем выше оценка."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def rank(self, query, k):
        q = tokens(query)
        scores = []
        for i, c in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in c:
                    f = c[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(i, s) for s, i in scores[:k] if s > 0]


def load_chunks(offline=False):
    """Онлайн: куски берём из Qdrant (payload). Офлайн: пересобираем из docs/."""
    if offline:
        return build_chunks()
    chunks, offset = [], None
    client = qdrant()
    while True:
        points, offset = client.scroll(COLLECTION, limit=256, offset=offset, with_payload=True)
        chunks += [(p.id, p.payload) for p in points]
        if offset is None:
            break
    chunks.sort(key=lambda x: x[0])
    return [c for _, c in chunks]


def vector_rank(question, k):
    from embedding import embed
    vec = embed([question])[0]
    res = qdrant().query_points(COLLECTION, query=vec, limit=k, with_payload=True).points
    return [(p.id, p.score) for p in res]


def rrf(rankings):
    """Reciprocal Rank Fusion: оценка = сумма 1/(60 + место) по всем спискам.
    Объединяем места, а не оценки: cosine (0..1) и BM25 (без границы) несравнимы."""
    scores = Counter()
    for ranking in rankings:
        for place, (idx, _s) in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (RRF_K + place)
    return sorted(scores.items(), key=lambda x: -x[1])


def search(question, bm25, mode="hybrid", k=3):
    """Возвращает (топ-k, полный список кандидатов)."""
    if mode == "bm25":
        ranked = bm25.rank(question, CANDIDATES)
    elif mode == "vector":
        ranked = vector_rank(question, CANDIDATES)
    else:
        ranked = rrf([vector_rank(question, CANDIDATES), bm25.rank(question, CANDIDATES)])
    return ranked[:k], ranked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--offline", action="store_true", help="только BM25, без Qdrant")
    args = ap.parse_args()
    if args.offline:
        args.mode = "bm25"

    question = " ".join(args.question)
    chunks = load_chunks(args.offline)
    bm25 = BM25([c["text"] for c in chunks])
    hits, _ = search(question, bm25, args.mode, args.k)

    print(f"Режим: {args.mode}. Топ-{args.k}:")
    for rank, (i, score) in enumerate(hits, 1):
        c = chunks[i]
        print(f"{rank}. {score:.3f}  {c['source']}  |  {c['heading']}")
        print(f"     {c['text'][:110]}...")
    print("\n--- ПРОМПТ ДЛЯ LLM (стадия 5; саму LLM не вызываем) ---")
    print(build_prompt(question, hits, chunks))


if __name__ == "__main__":
    main()
