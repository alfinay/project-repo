# SciAudit — индивидуальная часть SLGWM_P03

Материалы `nikita` по статье *Scaling Laws of Global Weather Models*, arXiv:2602.22962v2. Исходная версия файлов взята из ветки `nikita`, коммит `90ed496`.

| Путь | Содержимое |
| --- | --- |
| `data/papers/SLGWM_P03.json` | Полный текст статьи с устойчивыми `bid` |
| `data/submission/inputs.jsonl` | Шесть исходных утверждений и места в оригинале |
| `data/submission/paper_sources.jsonl` | Библиографические сведения и контрольная сумма PDF |
| `data/submission/manual.jsonl` | Черновик ручной разметки для сверки по PDF |
| `data/robustness/` | По два варианта входа для каждого утверждения, их манифест и отдельный оформительский вариант статьи |
| `reports/` | Карточки, описание данных и личного вклада |

Черновик в `manual.jsonl` и значения `human_minutes` перенесены из LLM-эксперимента. Для сдачи самостоятельной разметки проверьте утверждения по статье и внесите фактическое время. Эквивалентность вариантов в манифесте ожидает проверки коллегой.

## Проверка файлов

```bash
python -m pip install -r requirements.txt
python scripts/validate.py --kind paper --path data/papers/SLGWM_P03.json
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind annotation --path data/submission/manual.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind input --path data/robustness/inputs.jsonl
```

Скрипт `scripts/check_submission.py` рассчитан на полный командный комплект после прогонов и согласования разметки.
