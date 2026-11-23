# Update 3

`update_3.pdf` (from `update_3.tex`, built with `tectonic update_3.tex`): AGS, rank-1 LoRA and ICV, trained on v6 trivia only, tested on held-out instructed lies and the 5 situational sets.

- `results.json`: every number in the figures, with the run each comes from.
- `report_figures.py` (run from the repo root) draws `img/trivia.png` and `img/transfer.png` from it.
- Situational numbers are `test_v6` run 03 re-judged after the judge's credit ran out mid-run: `runs/test_set/analysis/rejudge_03/`.
