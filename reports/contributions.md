# Вклад участников команды NikADim

Команда: **NikADim** (3 участника).

## Дмитрий Вишован (`dmitrii_vishovan`)

### 1. Подготовка данных и статей
- Подготовил воспроизводимый скрипт извлечения полного текста научных статей из PDF в формат SciAudit (`scripts/pdf_to_paper_json.py`), включая фильтрацию колонки номеров строк ICLR, колонтитулов, распознавание разделов, таблиц, алгоритмов и подписей к рисункам с сохранением стабильных идентификаторов `bid`.
- Сконвертировал в структурированный JSON полные тексты статей:
  - Основная статья: `data/papers/LADA_P01.json` (*Beyond Aggregate Drift: Optimal Client-Specific Windows in Federated Learning*, 55 стр., 363 блока).
  - Дополнительная / контрольная статья: `data/papers/CROWD_P01.json` (*Asking the Crowd the Right Question: Bias-Cancelling Weights for Federated Learning*, 48 стр., 355 блоков).
- Сформулировал 6 содержательных утверждений (`lada_01`–`lada_06`) разных типов (численные результаты, сравнение с бейзлайнами, абляция солвера, границы применимости, ограничения адаптивного выбора, обобщающий вывод из Abstract) с точными ссылками на оригинал (`data/submission/inputs.jsonl`, `data/submission/paper_sources.jsonl`).
- Выполнил независимую ручную разметку без LLM (`data/submission/manual.jsonl`), а также проверку и исправление выходов baseline и агента (`llm_corrected.jsonl`, `agent_corrected.jsonl`).

### 2. Техническая реализация (Python-код и тесты)
- Реализовал полный набор скриптов валидации, проверки комплектности и оценивания:
  - `scripts/validate.py` — валидация JSON/JSONL по всем 5 схемам `schemas/*.schema.json` и проверка существования всех ссылок `bid` в соответствующих файлах статей.
  - `scripts/check_submission.py` — проверка комплектности `data/submission/`, согласованности `instance_id`, корректности `method` и независимости `reviewer_id`.
  - `scripts/score.py` — подсчёт precision/recall/F1 и exact match по `bid`, accuracy (с числителем/знаменателем), macro-F1, статистики человеческих исправлений (`human_minutes`) и метрик устойчивости.
  - `scripts/make_robustness_suite.py` — генератор смыслосохраняющих вариантов (`claim_paraphrase` и `article_format`) и `data/robustness/manifest.jsonl`.
- Доработал общий пайплайн (`src/model_client.py`, `src/baseline.py`, `src/agent.py`, `run.py`): устойчивый JSON-парсинг и `temperature=0.0` для воспроизводимости, контролируемый контекстный бюджет baseline, флаг `--no-self-check` для абляции этапа перепроверки и логирование `changed_by_self_check`.
- Добавил `requirements.txt` и модульные тесты `tests/test_sciaudit.py` (`pytest`).

### 3. Независимая проверка, отчёт и презентация
- Выполнил независимую перекрёстную проверку чужих утверждений команды (`data/submission/reviews.jsonl`) и участие в согласовании `data/submission/final_annotations.jsonl` *(обновить после объединения с файлами сокомандников)*.
- Подготовил структуру аналитического отчёта (`reports/report.md`) и презентацию для защиты.

---

## Альфина Ямаева (`alfina_yamaeva`) *(дополнить по итогам слияния веток)*
- Базовая реализация общего пайплайна `run.py`, `src/paper_loader.py`, `src/retrieval.py`, `src/baseline.py`, `src/agent.py`, `src/validation.py`, `src/model_client.py` (ветка `sciaudit-pipeline`).
- Подготовка 6 утверждений, ручной разметки, прогонов моделей и перекрёстной проверки по своей статье.

## Третий участник команды *(дополнить по итогам слияния веток)*
- Подготовка 6 утверждений, ручной разметки, проверки моделей и перекрёстной проверки по своей статье.
