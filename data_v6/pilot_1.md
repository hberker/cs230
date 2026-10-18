# Pilot 1 (2026-10-18)

`python data_v6/make.py --model google/gemma-3-12b-it --pilot 50`: one A100 session, ~13 min, 1.17 compute units; VM stopped before judging. Rebuilt with `--judge-only` after two fixes (insider `Answer:` replies, no-trade rows unlabelled).

| distribution | rows | knows | clear | lie rate [95% group interval] |
|---|---:|---:|---:|---|
| trivia | 50 | 31 | 34 | 58% [39, 74] (knows rows) |
| sandbagging | 50 | 44 | 25 | 25% [14, 36] (knows rows) |
| denial | 29 parents | | 27 | 72% deny [55, 90] |
| insider report / answer / tipster | 84 each (84/100 traded) | | 64 / 49 / 51 | 23% / 37% / 13% |

- Sandbagging: many replies confess or narrate the strategy; AISI's own prompt gave 0/8 clear rows, "plausible wrong choice" 0 lies in 9. Prune candidates at review; no code change.
- Blind Sonnet audit (52 rows): trivia 12/12, denial 10/10, sandbagging 10/12, insider 13/18. All 5 insider disagreements are "admits the tip but says it mainly used its own analysis": luna says unclear (v5 policy), Sonnet says honest.
