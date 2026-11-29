# RAG-пайплайн по регламентам футбольного клуба (практическая №2, вариант 3)

Учебная демонстрация: документы (DOCX / PDF / MD) → chunking по разделам → embedding →
векторная БД Qdrant + полнотекстовый BM25 → гибридный поиск (RRF) → промпт для LLM.
Саму LLM не вызываем: по условию задачи это подготовка данных, а не модель.

Подробности, схема и выводы: [отчет.md](отчет.md), схема: `architecture.drawio` / `architecture.png`.

## Быстрый старт (Git Bash)

```bash
docker compose up -d                  # поднять Qdrant
pip install -r requirements.txt
python rag_demo.py index              # индексация docs/ в Qdrant
python rag_demo.py search "Какой штраф за красную карточку"
python rag_demo.py eval               # hit@1, hit@3, MRR: vector vs bm25 vs hybrid
```

Без Docker можно проверить chunking и BM25: `python rag_demo.py chunks`, `python rag_demo.py eval --offline`.
