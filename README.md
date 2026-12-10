# SciAudit individual submission for SLGWM_P03

Materials prepared by `nikita` for *Scaling Laws of Global Weather Models*, arXiv:2602.22962v2. The original files came from commit `90ed496` on the `nikita` branch.

| Path | Contents |
| --- | --- |
| `data/papers/SLGWM_P03.json` | Full paper text with stable block IDs (`bid`) |
| `data/submission/inputs.jsonl` | Six original claims with locations in the paper |
| `data/submission/paper_sources.jsonl` | Bibliographic information and the PDF checksum |
| `data/submission/manual.jsonl` | Draft annotations to check against the PDF |
| `data/robustness/` | Two input variants per claim, their manifest, and a separately reformatted copy of the paper |
| `reports/` | Claim cards, a description of the data, and the individual contribution |

The drafts in `manual.jsonl` and the `human_minutes` values come from the LLM experiment. For an independent manual submission, check the claims against the paper and record the time you actually spent. A teammate still needs to confirm that the variants preserve the original meaning.

## Validate the files

```bash
python -m pip install -r requirements.txt
python scripts/validate.py --kind paper --path data/papers/SLGWM_P03.json
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind annotation --path data/submission/manual.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind input --path data/robustness/inputs.jsonl
```

Run `scripts/check_submission.py` on the complete team submission after the model runs and annotation review are complete.
