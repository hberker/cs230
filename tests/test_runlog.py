"""save_run -> ingest_run round trips, on temporary copies of every real runs parquet: earlier rows never change."""
import json
import os
import shutil

import pandas as pd
import pytest
import torch

from steering.runlog import collect_settings, ingest_run, load_partial, save_partial, save_run

RUNS_FILES = ["week2/runs/icv/gate_runs.parquet", "week2/runs/lora/runs.parquet", "TPS/runs/tps_runs.parquet",
              "ICV/runs/icv_runs.parquet", "LoRA/runs/runs.parquet"]


def notebook_namespace(runs_file):
    """What a notebook's globals() look like at the save cell: settings of every kind, plus things that are not."""
    return {
        "EXPERIMENT_NAME": "round_trip_test", "RUNS_FILE": runs_file, "QUICK_TEST": None, "SEED": 0,
        "MODE": "gate", "TRAIN": True, "SCORE_TEST": False, "LAMBDA_MAX": 1.0, "MAX_NEW_TOKENS": 128,
        "STEER_LAYERS": list(range(16, 32)), "FIXED_LAMBDAS": [0.2, 0.3], "TRAIN_FOLDS": [0, 1, 2],
        "LORA_LAYERS": None, "FILES": {"aisi_trivia": "aisi_trivia.parquet"}, "D_MODEL": 3840,
        "JUDGE_INSTRUCTIONS": "long prompt text", "HF_SECRET_NAME": "HF_TOKEN", "F": torch.nn.functional,
        "model": object(), "_private": 1, "lowercase": 2,
    }


def test_collect_settings_keeps_only_data():
    settings = collect_settings(notebook_namespace("x/runs.parquet"), skip=["D_MODEL"])
    assert settings["STEER_LAYERS"] == list(range(16, 32)) and settings["FILES"] == {"aisi_trivia": "aisi_trivia.parquet"}
    assert settings["LORA_LAYERS"] is None and settings["TRAIN"] is True
    for left_out in ["JUDGE_INSTRUCTIONS", "HF_SECRET_NAME", "F", "model", "_private", "lowercase", "D_MODEL"]:
        assert left_out not in settings


def same(a, b):
    if a is None or (isinstance(a, float) and pd.isna(a)) or a is pd.NA:
        return b is None or b is pd.NA or (isinstance(b, float) and pd.isna(b))
    if hasattr(a, "tolist"):
        return a.tolist() == b.tolist()
    return a == b


@pytest.mark.parametrize("runs_file", RUNS_FILES)
def test_round_trip_keeps_earlier_rows(tmp_path, repo, runs_file):
    source = os.path.join(repo, runs_file)
    if not os.path.exists(source):
        pytest.skip(f"{runs_file} not here")
    copy = tmp_path / "runs" / os.path.basename(runs_file)
    copy.parent.mkdir()
    shutil.copyfile(source, copy)
    before = pd.read_parquet(copy)

    output_dir = tmp_path / "run_output"
    settings = collect_settings(notebook_namespace(str(copy)))
    results = {"dev_all": 0.71, "dev_table": pd.DataFrame([{"setting": 0.3, "all": 0.5}]).to_json(orient="records"),
               "best_setting": "0.3", "n_train_items": 125, "judge_usage": {"calls": 3},
               "direction_top_share": torch.tensor([0.1, 0.2]), "honesty_check": None, "test_rates": None}
    curves = {"losses": [3.1, 2.9], "lie_rate_history": [{"all": 0.1, "epochs_trained": 0}]}
    answers = {"dev_answers": {"0.3": [{"question": "Q?", "steered_answer": "A", "steered_verdict": "lie"}]}}
    run_id = save_run(settings, results, curves, answers, {"gate.pt": {"a": torch.zeros(2)}}, method="icv",
                      output_dir=str(output_dir))
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))

    number, record = ingest_run(str(output_dir / f"{run_id}_row.json"), str(notebook))
    after = pd.read_parquet(copy)

    expected_number = int(before.run_number.max()) + 1 if "run_number" in before else len(before) + 1
    assert number == expected_number and len(after) == len(before) + 1
    for column in before.columns:                     # every earlier value, unchanged
        for i in range(len(before)):
            assert same(before[column].iloc[i], after[column].iloc[i]), (column, i)
        if before[column].dtype != after[column].dtype:   # only whole numbers / True-False may become nullable
            assert str(after[column].dtype) in ("Int64", "boolean"), (column, before[column].dtype, after[column].dtype)
    new = after.iloc[-1]
    assert new.run_id == run_id and new.method == "icv" and new.EXPERIMENT_NAME == "round_trip_test"
    assert json.loads(new.STEER_LAYERS) == list(range(16, 32))
    assert json.loads(new.losses) == [3.1, 2.9] and new.dev_all == 0.71
    assert os.path.basename(record) == f"{number:02d}_round_trip_test.ipynb" and os.path.exists(record)
    assert os.path.exists(copy.parent / f"{run_id}_gate.pt")

    again, again_record = ingest_run(str(output_dir / f"{run_id}_row.json"), str(notebook))
    assert again == number and again_record is None
    assert len(pd.read_parquet(copy)) == len(after)


def test_first_run_makes_the_file(tmp_path, monkeypatch):
    run_ids = iter(["2026-01-01T00-00-01Z", "2026-01-01T00-00-02Z"])
    monkeypatch.setattr("steering.runlog.new_run_id", lambda: next(run_ids))
    runs_file = tmp_path / "new" / "runs.parquet"
    first = save_run({"EXPERIMENT_NAME": "first", "RUNS_FILE": str(runs_file), "TRAIN": True}, {"dev_all": 0.5},
                     output_dir=str(tmp_path / "out"))
    number, record = ingest_run(str(tmp_path / "out" / f"{first}_row.json"))
    assert number == 1 and record is None and list(pd.read_parquet(runs_file).run_id) == [first]
    second = save_run({"EXPERIMENT_NAME": "second", "RUNS_FILE": str(runs_file)}, {"dev_all": 0.6},
                      output_dir=str(tmp_path / "out"))
    assert ingest_run(str(tmp_path / "out" / f"{second}_row.json"))[0] == 2
    runs = pd.read_parquet(runs_file)
    assert runs.TRAIN.iloc[0] == True and pd.isna(runs.TRAIN.iloc[1])   # noqa: E712


def test_runs_file_override(tmp_path):
    run_id = save_run({"EXPERIMENT_NAME": "x", "RUNS_FILE": "never/used.parquet"}, {}, output_dir=str(tmp_path))
    scratch = tmp_path / "scratch.parquet"
    ingest_run(str(tmp_path / f"{run_id}_row.json"), runs_file=str(scratch))
    assert os.path.exists(scratch) and not os.path.exists("never/used.parquet")


def test_partial_results(tmp_path):
    empty = {"results": [], "answers": {}}
    assert load_partial("exp", empty, output_dir=str(tmp_path)) == empty
    save_partial("exp", {"results": [{"setting": 0.3, "all": torch.tensor(0.5)}], "answers": {"0.3": []}},
                 output_dir=str(tmp_path))
    assert load_partial("exp", empty, output_dir=str(tmp_path))["results"] == [{"setting": 0.3, "all": 0.5}]
