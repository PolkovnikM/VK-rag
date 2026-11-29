"""ОЦЕНКА КАЧЕСТВА ПОИСКА: hit@1, hit@3, MRR на эталонных вопросах из eval_questions.json.

Запуск:
    python evaluate.py                  # сравнить vector, bm25 и hybrid
    python evaluate.py --mode hybrid    # один режим
    python evaluate.py --offline        # только BM25, без Qdrant
"""
import argparse
import json
import sys

from config import CANDIDATES, EVAL_FILE
from search import BM25, load_chunks, search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "hybrid", "vector", "bm25"], default="all")
    ap.add_argument("--offline", action="store_true", help="только BM25, без Qdrant")
    args = ap.parse_args()

    with open(EVAL_FILE, encoding="utf-8") as f:
        tests = json.load(f)
    chunks = load_chunks(args.offline)
    bm25 = BM25([c["text"] for c in chunks])
    modes = ["bm25"] if args.offline else (
        ["vector", "bm25", "hybrid"] if args.mode == "all" else [args.mode])

    print(f"Вопросов: {len(tests)}, кусков в индексе: {len(chunks)}\n")
    print(f"{'режим':8} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}")
    all_misses = {}
    for mode in modes:
        h1 = h3 = 0
        rr = 0.0
        misses = []
        for t in tests:
            expected = t["expected"] if isinstance(t["expected"], list) else [t["expected"]]
            _, ranked = search(t["q"], bm25, mode, 3)
            first = None                      # место первого правильного куска
            for place, (i, _s) in enumerate(ranked[:CANDIDATES], 1):
                if any(chunks[i]["source"].startswith(e) for e in expected):
                    first = place
                    break
            h1 += first == 1
            if first and first <= 3:
                h3 += 1
            else:
                misses.append(t["q"])
            rr += 1.0 / first if first else 0.0
        n = len(tests)
        print(f"{mode:8} {h1 / n:6.2f} {h3 / n:6.2f} {rr / n:6.2f}")
        all_misses[mode] = misses

    for mode, misses in all_misses.items():
        if misses:
            print(f"\n[{mode}] не попали в топ-3:")
            for q in misses:
                print("  -", q)


if __name__ == "__main__":
    main()
