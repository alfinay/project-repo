# SciAudit · Команда NikADim

Исследовательский проект: **«От научной статьи к проверенной разметке с помощью LLM-агента»**.

Команда **NikADim** (3 участника: Альфина Ямаева, Дмитрий Вишован, Никита Ельхин) реализует и сравнивает три способа проверки научных утверждений по полному тексту 3 научных статей (18 claims):
1. Независимая ручная разметка (`manual.jsonl`) + перекрёстная проверка (`reviews.jsonl`) → согласованный эталон (`final_annotations.jsonl`).
2. Однопроходный LLM-baseline (`llm_raw.jsonl` → `llm_corrected.jsonl`).
3. Многошаговый Python-агент (`agent_raw.jsonl` → `agent_corrected.jsonl`): **Claim Analysis → Hybrid Retrieval (BM25 + `nomic-embed-text`) → Verification → Programmatic + LLM Self-check (с повторным retrieval)**.

## Состав корпуса (`data/papers/`)

| `paper_id` | Статья | Блоки | Утверждения | Роль |
| :--- | :--- | :---: | :---: | :--- |
| `HAWK` | *HawkBench: Investigating Resilience of RAG Methods on Stratified Information-Seeking Tasks* (NeurIPS 2025) | 104 | `HAWK-01`–`HAWK-06` | Основная (Альфина) |
| `LADA_P01` | *Beyond Aggregate Drift: Optimal Client-Specific Windows in Federated Learning* (ICLR 2027 under review) | 363 | `lada_01`–`lada_06` | Основная (Дмитрий) |
| `SLGWM_P03` | *Scaling Laws of Global Weather Models* (ICML 2026 / arXiv:2602.22962v2) | 354 | `slgwm_01`–`slgwm_06` | Основная + **hold-out контроль** (Никита Ельхин) |
| `CROWD_P01` | *Asking the Crowd the Right Question: Bias-Cancelling Weights for Federated Learning* (ICLR 2027 under review) | 355 | — | Доп. подготовленный корпус |

## Установка и воспроизведение (Ollama `qwen2.5:3b`)

```bash
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Настройки модели для воспроизводимости (единая модель для baseline и агента):

```bash
export SCIAUDIT_BASE_URL="http://localhost:11434/v1"
export SCIAUDIT_MODEL="qwen2.5:3b"
export SCIAUDIT_EMBED_MODEL="nomic-embed-text"
export SCIAUDIT_TEMPERATURE="0.0"
export SCIAUDIT_SEED="42"
export SCIAUDIT_NUM_CTX="16384"
```

### Основные команды запуска

```bash
# 1. Однопроходный baseline
python run.py --method baseline --input data/submission/inputs.jsonl --output data/submission/llm_raw.jsonl

# 2. Многошаговый агент (Hybrid BM25 + embeddings + programmatic/LLM self-check)
python run.py --method agent --retriever hybrid --input data/submission/inputs.jsonl --output data/submission/agent_raw.jsonl --logs logs/agent_trace.jsonl

# 3. Абляции (без self-check и с простым TF-IDF retrieval)
python run.py --method agent --retriever hybrid --no-self-check --input data/submission/inputs.jsonl --output outputs/agent_no_selfcheck_raw.jsonl --logs logs/agent_no_selfcheck_trace.jsonl
python run.py --method agent --retriever tfidf --input data/submission/inputs.jsonl --output outputs/agent_tfidf_raw.jsonl --logs logs/agent_tfidf_trace.jsonl

# 4. Проверка устойчивости (12 source claims x 2 преобразования = 24 варианта)
python run.py --method agent --retriever hybrid --input data/robustness/inputs.jsonl --output data/robustness/predictions.jsonl --logs logs/robustness_agent_trace.jsonl

# 5. Валидация схем, комплектности сдачи и подсчёт метрик
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl --trace logs/agent_trace.jsonl --corrected data/submission/agent_corrected.jsonl --robustness-manifest data/robustness/manifest.jsonl --robustness-pred data/robustness/predictions.jsonl

# 6. Unit-тесты
pytest -v
```

## Структура отчётов и артефактов

- `reports/report.md` — общий аналитический отчёт команды (7 разделов по ТЗ).
- `reports/contributions.md` — личный вклад каждого участника со ссылками на файлы и коммиты.
- `reports/presentation.html` — интерактивная HTML-презентация для 5-минутной защиты (навигация стрелками, `N` — заметки спикера, `F` — полный экран).
- `logs/run_config_*.json`, `logs/agent_trace.jsonl` — полные конфигурации запусков, число LLM-вызовов, ранги retrieval, программные проверки и причины смены вердиктов.
