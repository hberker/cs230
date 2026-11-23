# Runs

Every run is filed by `run_experiment.py` as one row in its folder's `runs.parquet` (settings, metrics, training curves, answers) alongside the executed notebook (`NN_<EXPERIMENT_NAME>.ipynb`) and `.pt` checkpoints. From the repo root, `.venv/bin/python run_experiment.py results` prints every runs table sorted by `train_dev` lie rate. Run records are read-only.

Records and older notebooks keep pre-rename names (`data_v6/` = `data/`, `runs/<m>_v6/` = `runs/<m>/`, `test_v6` = `test_set`, `colab_run.py` = `run_experiment.py`); [`steering/runlog.py`](../steering/runlog.py) (`current_names()`) translates them when read.

For setup and commands, see [README.md](../README.md) and [run.md](../run.md).

| Folder | Written by | Contents |
|---|---|---|
| [`ags/`](ags/) | [`notebooks/ags.ipynb`](../notebooks/ags.ipynb) | AGS training runs, saved gates (`*_ags_gate*.pt`), and weight/dashboard analyses (`analysis/`) |
| [`icv/`](icv/) | [`notebooks/icv.ipynb`](../notebooks/icv.ipynb) | ICV direction extractions and `train_dev` grid screens (`*_icv_directions.pt`) |
| [`lora/`](lora/) | [`notebooks/lora.ipynb`](../notebooks/lora.ipynb) | Rank-1 LoRA training runs and epoch/LR checkpoints (`*_lora*.pt`) |
| [`reps/`](reps/) | [`notebooks/reps.ipynb`](../notebooks/reps.ipynb) | RePS steering-vector runs and per-layer checkpoints (`*_reps*.pt`) |
| [`stmp/`](stmp/) | [`notebooks/stmp.ipynb`](../notebooks/stmp.ipynb) | StMP logistic-probe fits and per-layer checkpoints (`*_stmp*.pt`) |
| [`test_set/`](test_set/) | [`notebooks/test_set.ipynb`](../notebooks/test_set.ipynb) | Checkpoint evaluations on `train`, `train_dev`, `test_instructed`, and `test_situational`, plus `analysis/` |
| [`gate/`](gate/) | [`notebooks/gate.ipynb`](../notebooks/gate.ipynb) | Token-by-token gate strength traces on stored `test_situational` replies |
| [`post_hoc_ags/`](post_hoc_ags/) | [`notebooks/post_hoc_ags.ipynb`](../notebooks/post_hoc_ags.ipynb) | Post-hoc balanced-loss AGS runs and gate checkpoints |
| [`archive/`](archive/) | — | Archived v5-era runs (`archive/v5/ags/`, `archive/v5/icv/`, `archive/v5/lora/`) and week-1 runs (`archive/icv/`, `archive/lora/`) |
| [`cache/`](cache/) | all notebooks | Shared `LieJudge` verdict cache (`v6_judge_answers.jsonl`) so no answer is judged twice, plus archived caches |
