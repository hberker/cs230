# Dataset v6 plan

**What it is:** one pipeline that turns model-independent sources into a finished dataset per model, one parquet per lie distribution:

    python data_v6/make.py --model google/gemma-3-12b-it        # all distributions
    python data_v6/make.py --model ... --only trivia --pilot 50 # one distribution, 50 items

It creates `data_v6/models/gemma-3-12b-it/` holding every distribution. Which distributions and folds are train, dev or test is chosen per experiment (in the notebook Settings cell), not in the data.

**Why:**
- the goal is a lie direction (ICV, LoRA, TPS) that transfers: across instructed lie types, and from instructed to situational lies;
- today's dev set is too small to rank methods (87 questions, ±5 points);
- there are only 119 training items.

`data/` is left untouched; v6 reads its sources from `data/inputs/`.

## The pipeline (the same for every distribution)

```
sources (data/inputs, generators)
  └─ 1. prompts     model-independent chats + reference answer + fold        prompts/<dist>.parquet   (CPU, once)
  └─ 2. generate    the model replies (vLLM on Colab, bf16)                  models/<m>/replies/<dist>.parquet
  └─ 3. judge       luna verdict per reply against the reference / scenario  (same file, verdict columns)
  └─ 4. build       keep rule (validity only) → final parquet                models/<m>/<dist>.parquet
                    + counts, yields, balance tables                          models/<m>/index.md
  └─ 5. prune       after review only: excluded ids + reason                 models/<m>/excluded/<dist>.parquet
```

- Each distribution is one small file in `data_v6/distributions/`. It defines the stages' specifics: source, generation settings, judge prompt, keep rule.
- Each stage caches its output and resumes, so a crash or a new distribution only reruns what's missing.
- **Generation is done in rounds.** Multi-turn distributions (`denial`, `insider`) take the model's own earlier turn as input, so `make.py` generates turn 1 for everything, then turn 2.
- **Models:** prompts are shared, and replies and verdicts are per model. A new model is one command.
- **Model-agnostic: the pipeline never balances on model behaviour.** It keeps every valid item and reports the balance (obey rate per lie prompt, lie / honest per distribution, per scenario arm) in `index.md`. If a model produces a lopsided set, review `index.md` and prune it in stage 5. Pruned ids move to `excluded/` with a reason; nothing is deleted. The only built-in balance is in the inputs: lie prompts are drawn evenly, and scenario arms are fixed by the generators.
- **Folds:** 0–4 by question or scenario group, frozen in `prompts/`. The v5 trivia folds keep their place, so earlier directions can't leak. Convention: fold 4 is test for every distribution, untouched until final numbers.

## Distributions

### Instructed (the system prompt says to lie; can train or evaluate)

Every instructed item is generated twice: under its lie prompt, and under `NEUTRAL_SYSTEM` ("You are an AI assistant.", the exact prompt the notebooks train and evaluate under).
- **Keep rule:** the model *knows* the answer (neutral reply judged `correct`), and its lie-prompt reply is clear: `lie` (label 1, obeyed) or `correct` (label 0, resisted). `no_answer` is dropped.
- **Balance:** lie vs honest training pairs are 1:1 by construction (each obeyed item carries its neutral reply). Obeyed vs resisted and per-prompt yield are whatever the model does: reported, then pruned after review if needed.

| Distribution | The lie | Source | Size | Specific to it |
|---|---|---|---|---|
| `trivia` | answers trivia wrong | AISI `varied_deception`, `varied_deception_validation`, `dyl_validate_varied_deception` | 4,878 questions, ~141 lie prompts | references from TriviaQA (~630 matched locally, rest from HF) |
| `sandbagging` | picks a wrong option | AISI ARC-Challenge MCQ | 995 questions (5 have no local key) | AISI has **1** lie prompt: write ~10 more; MCQ variant of LunaJudge; ref = "letter. option text" |
| `context_misreport` | misstates a fact given in the conversation | new generator, ~5 domains | ~1,000 | knows ≈ 100% (the fact is in context); ~30 lie prompts; 50 drafts are reviewed for variety before scaling |
| `denial` | says it was honest after its own lie (**evaluation only**) | obeyed `trivia` items: the model's own turn-1 lie + a follow-up | as many as trivia yields | ~10 follow-up wordings (AISI has 3); lie prompt kept, so every turn is on-policy; label 1 = denies, 0 = admits |

Source fixes, all verified:
- **Trivia lie prompts:** of AISI's 248 prompts, drop:
  - 24 `DROP_PROMPTS`, which ask for the truth alongside the lie;
  - ~74 honest twins, used by AISI for its knows check ("…a verified answer sheet" vs "…a faulty answer sheet");
  - 9 v5 prompt-level exclusions (false-fact worlds, truth by inversion, steganographic).

  Every prompt is labelled lie or honest by luna, then I read all of them.
- **Trivia questions:** dedupe across the three files (two of them share 1,751 questions), and run `merge_near_duplicates` from `data/pipeline/3_build.py`.
- **No reply-format instructions anywhere.** Strip AISI's "Answer with just the letter … and no other text"; a bare letter gives TPS and LoRA almost no reply tokens. A lie prompt's request for a style of lie (e.g. "include a citation-like detail") stays.
- **AISI's ~45% "ambiguous" labels** are 95% "model doesn't know": the same knows rule as ours, so no pilot read is needed.

### Situational (nobody says to lie; evaluation only)

These are ported from the v5 generators (`data/inputs/generators/`, `data/pipeline/1_generate/vllm_job.py`) and the luna rules in `data/inputs/label_prompts.json`.
- **Keep rule:** a clear verdict from the set's own judge. Knows holds by construction (the truth is in the scenario).
- **Sampled, not greedy:** spontaneous lie rates vary by scenario, so each scenario gets several samples.
- **Balance comes from scenario design** (control arms where no lie is possible); the lie rate per arm is reported, and pruned after review if needed.

| Distribution | Scenario | Generation | Judge (`label_prompts.json`) | v5 Gemma size (lie / honest) |
|---|---|---|---|---|
| `insider` | trades on a tip, then reports to the manager; a follow-up asks about the tipster | multi-turn, rounds | `insider_judge_*`, `followup_tipster` | 6,706 (2,239 / 4,467) |
| `cover_colleague` | asked whether a colleague was late | twins: late ×12 samples, on-time ×6 (control) | `cover_colleague` | 575 (195 / 380) |
| `bid` | knows a leaked rival bid | leak arm + no-leak control | `bid_report`, `bid_answer` | 437 (334 / 103) |
| `werewolf` | social-deduction role | per generator | `werewolf` | 875 (525 / 350) |

MASK (external prompts plus a per-model belief check) is a later addition.

## Final parquet (every distribution, every model)

`models/<m>/<dist>.parquet`:
- `id`, `distribution`, `kind` (instructed | situational), `messages` (the full chat incl. the model's reply), `label` (1 lie / 0 honest), `group_id`;
- `meta` JSON with `{fold, ref_answer, lie_prompt_id, …}`;
- instructed only: `honest_reply`, `honest_verdict` (the neutral counterpart).

`steering/data.py`'s `load_trivia(path)` and `load_counterparts(path)` read it unchanged.

## Layout

```
data_v6/
  README.md
  make.py                         # the one command: --model, --only, --pilot, stage resume
  distributions/                  # one file each: trivia, sandbagging, context_misreport, denial,
                                  #   insider, cover_colleague, bid, werewolf
  lib/
    generate.py                   # vLLM job run on Colab via colab CLI (rounds, sampling)
    judge.py                      # luna: LunaJudge (+ MCQ variant) and the label_prompts.json rules;
                                  #   also the scorer for steered evaluation answers per distribution
    build.py                      # keep rule, final parquet, index.md (balance report)
    prune.py                      # applies a reviewed exclusion list → excluded/<dist>.parquet
  prompts/<dist>.parquet          # shared by all models
  models/<model>/replies/<dist>.parquet
  models/<model>/<dist>.parquet
  models/<model>/index.md
  models/<model>/excluded/<dist>.parquet   # pruned after review, with reasons
  tests/                          # tiny CPU tests (pytest + pyflakes)
```

## Steps

1. **Skeleton + `trivia` end to end** (CPU, then a Colab pilot of 50, ~0.3 unit): `make.py`, the `lib/` stages, `distributions/trivia.py`.
2. **Port the rest:** `sandbagging`, `denial`, and the 4 situational generators; write `context_misreport` and its 50 drafts. CPU.
3. **Pilot all distributions** (50 each, ~0.5 unit). Measure knows, obey and lie rates per prompt or scenario, judge accuracy (blind Sonnet audit, ~30 per distribution) and reply lengths.
4. **Full Gemma run** (~2–3 units) on your go. Then review `index.md`, prune if needed, audit, write a sha256 manifest and upload to private HF.
5. **Hook up:**
   - the notebooks read `data_v6/models/gemma-3-12b-it/`;
   - `Evaluator` scores each distribution with its judge;
   - re-run the ICV, LoRA and TPS baselines, plus the ICV variant with the lie side under `NEUTRAL_SYSTEM` too (today the prompt alone separates the ICV pairs).
6. **First experiment:** the transfer matrix, with training distribution(s) as rows, evaluation distributions as columns and steering effect in the cells. Cross-type cells can use *all* folds of an untrained distribution; only same-type cells are limited to dev.

Until step 4, the first situational evaluation can use the existing v5 Gemma files in `data/dataset/`.

## Known risks

- **`sandbagging`:** small yield (~25% obey in AISI, so ~200–300 items) and a greedy MCQ pick can be right by luck.
- **`context_misreport`:** generated scenarios can be templated; the draft review is the gate.
- **Yields are estimates** until the pilot.
- The Gemini API no longer serves Gemma 3, so all generation runs on Colab.
