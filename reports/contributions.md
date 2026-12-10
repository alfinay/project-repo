# Вклад участников команды NikADim

**Команда:** NikADim (3 участника)  
**Итоговая ветка сдачи:** `main` (объединяет ветки `sciaudit-pipeline`, `nikita`, `dmitrii/paper-and-tooling` и данные HawkBench).

---

## 1. Альфина Ямаева (`alfinay`)

- **Статья (`HAWK`):** *HawkBench: Investigating Resilience of RAG Methods on Stratified Information-Seeking Tasks* (NeurIPS 2025, `doi:10.52202/085713-2087`, `data/papers/HAWK.json`, 104 блока).
- **Разметка и данные:**
  - Подготовила полный структурированный JSON статьи `HAWK.json`, 6 английских утверждений (`HAWK-01`–`HAWK-06`) с точными ссылками на таблицы/рисунки (`reports/HAWK-cards.txt`) и ручную разметку `manual.jsonl` (4 `warranted`, 1 `insufficient` по противоречию единиц QPS vs latency в Table 2, 1 `overclaimed` по контрпримеру MemoRAG Level-2 на Fig. 5).
  - Выполнила независимую перекрёстную проверку всех 6 утверждений Дмитрия (`lada_01`–`lada_06` в `data/submission/reviews.jsonl`), в том числе аргументированно выявила и обосновала смену вердикта на `lada_06` (`overclaimed -> contradicted` на основе Table 4, `b284`) и проверила семантическую эквивалентность перефразировок `LADA_P01` в `data/robustness/manifest.jsonl`.
- **Код и технический вклад:**
  - Реализовала базовый общий пайплайн SciAudit в ветке `sciaudit-pipeline` (коммит `e03ff63`): `run.py`, `src/paper_loader.py`, `src/retrieval.py`, `src/baseline.py`, `src/agent.py`, `src/validation.py`, `src/model_client.py` с единым OpenAI-совместимым клиентом под локальный Ollama.
  - Провела координацию команды, сборку материалов и загрузку итогового комплекта на Moodle.

---

## 2. Дмитрий Вишован (`dmitrii_vishovan`)

- **Статьи (`LADA_P01`, `CROWD_P01`):**
  - Основная: *Beyond Aggregate Drift: Optimal Client-Specific Windows in Federated Learning* (ICLR 2027 under review, 55 стр., `data/papers/LADA_P01.json`, 363 блока).
  - Дополнительная подготовленная статья: *Asking the Crowd the Right Question* (48 стр., `data/papers/CROWD_P01.json`, 355 блоков).
- **Разметка и независимая проверка:**
  - Сформулировал 6 разнотипных утверждений `lada_01`–`lada_06` (`data/submission/inputs.jsonl`), выполнил ручную разметку (`manual.jsonl`), а также проверку и исправление ответов моделей (`llm_corrected.jsonl`, `agent_corrected.jsonl`).
  - Выполнил независимую перекрёстную проверку всех 6 утверждений Никиты Ельхина (`slgwm_01`–`slgwm_06` по оригинальному PDF `arXiv:2602.22962v2` и `SLGWM_P03.json`), проверил семантическую эквивалентность 12 вариантов `SLGWM_P03` в `data/robustness/manifest.jsonl`, а также провёл итоговый аудит и сверку корпуса `HAWK.json`.
- **Код и технический вклад** (коммит `f0d97fb` и финальные улучшения агента в `main`):
  - **Компоненты агента:**
    - `src/claim_analysis.py` — этап 1 (детерминированное извлечение чисел, ссылок на таблицы/рисунки, маркеров силы/области утверждения и ключевых терминов).
    - `src/retrieval.py` — этап 2 (BM25 + буст совпадения чисел и таблиц + гибридный dense rerank через Ollama `nomic-embed-text` + сохранение рангов/скоров для `recall@k`).
    - `src/self_check.py` — этап 4 (программная проверка покрытия чисел и over-citation + целевой повторный retrieval при нехватке данных + логирование причины изменения вердикта).
    - `src/model_client.py`, `src/validation.py`, `src/agent.py`, `src/baseline.py`, `run.py` — retry-цикл при ошибках JSON/схемы, фиксированный `seed=42`, `temperature=0.0`, логирование `logs/run_config_*.json`, флаги абляций `--no-self-check` и `--retriever`.
  - **Инфраструктура, валидация и тестирование:**
    - `scripts/pdf_to_paper_json.py`, `scripts/validate.py`, `scripts/check_submission.py`, `scripts/score.py` (включая `recall@k`, confusion matrix и разбивку по статьям/hold-out), `scripts/make_robustness_suite.py`, `requirements.txt`, `tests/test_sciaudit.py` (8 unit-тестов `pytest`).
  - **Единый прогон и презентация:** объединение всех веток в `main`, единый прогон всех 18 claims, 2 абляций и 24 тестов устойчивости на `qwen2.5:3b`, финальный отчёт `reports/report.md` и HTML-презентация `reports/presentation.html`.

---

## 3. Никита Ельхин (`nikita_elkhin`)

- **Статья (`SLGWM_P03`, выделена как контрольная hold-out статья при доработке агента):** *Scaling Laws of Global Weather Models* (Yuejiang Yu, Langwen Huang, Alexandru Calotoiu, Torsten Hoefler, ICML 2026 / `arXiv:2602.22962v2`, 21 стр., `data/papers/SLGWM_P03.json`, 354 блока, 10 таблиц).
- **Разметка, перекрёстная проверка и устойчивость** (коммиты `1f414af`, `90601b6`, `059572e`, `90ed496`, `9ad146b`–`dae3a19` в ветке `nikita`):
  - Подготовил побайтово воспроизводимое извлечение всех 21 страниц и 10 таблиц (`SLGWM_P03.json`, PyMuPDF + Poppler), 6 английских утверждений (`slgwm_01`–`slgwm_06`, `reports/SLGWM_P03-cards.txt`) и ручную разметку (`manual.jsonl`, `annotator_id: "nikita_elkhin"`), охватывающую data-scaling, parameter efficiency, width-vs-depth, compute-optimal allocation, 2T RMSE и H100 GPU utilization.
  - Подготовил смыслосохраняющий набор устойчивости для `SLGWM_P03`: 6 английских перефразирований и переформатированную копию статьи `data/robustness/papers/SLGWM_P03_reformatted.json` (12 вариантов, вошедших в итоговый 24-вариантный командный эксперимент).
  - Участвовал в кольцевой перекрёстной проверке команды (`HAWK-01`–`HAWK-06` в `data/submission/reviews.jsonl`, проверка Table 1/2 и склеенной подписи Figure 4 в `b044`) и проверке выходов моделей по `SLGWM_P03`.
