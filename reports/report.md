# Individual report for SLGWM_P03

## Paper and claims

Yuejiang Yu, Langwen Huang, Alexandru Calotoiu, Torsten Hoefler. *Scaling Laws of Global Weather Models*, arXiv:2602.22962v2. [PDF](https://arxiv.org/pdf/2602.22962v2) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

`data/papers/SLGWM_P03.json` contains 354 blocks from 21 pages, covering the main text, appendices, references, captions, and ten tables. Table rows were extracted from separate page regions. Use the original PDF to check the plotted curves and mathematical notation that did not transfer fully into the text.

The six English claims in `data/submission/inputs.jsonl` cover data scaling, parameter efficiency, model shape, compute allocation, 2 m temperature RMSE, and GPU utilization. Each claim identifies the page and section containing the original wording.

## Robustness inputs

Each of the six claims has an English paraphrase and a variant with whitespace changes in the paper. The reformatted paper preserves the words, numbers, and block IDs (`bid`). The manifest links the twelve variants to the original claims. A teammate still needs to confirm that the variants preserve the original meaning.

## Manual verification

`data/submission/manual.jsonl` contains six drafts from the LLM experiment. The claim cards and block IDs can be used to check the evidence and verdicts against the original paper. The draft `human_minutes` values were set for the experiment. Record the actual elapsed time during manual verification.
