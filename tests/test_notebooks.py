"""Each notebook end to end on the CPU, before it costs a Colab GPU: a tiny random Gemma-3, the real v6 tables
(data_v6/), a fake judge and quick-test settings. Every file the run writes goes to a temporary folder."""
import ast
import copy
import glob
import importlib
import json
import os
import re
import subprocess
import sys
from types import ModuleType

import matplotlib
import pytest

matplotlib.use("Agg")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colab_run  # noqa: E402
import steering.common  # noqa: E402
from steering.common import decoder_layers  # noqa: E402
import steering.judge  # noqa: E402
import steering.runlog  # noqa: E402
from tiny import FakeJudge, TinyChatMLTokenizer, TinyTokenizer, tiny_gemma, tiny_llama  # noqa: E402

N_LAYERS, D_MODEL = 4, 32


def icv_group(direction="icv", lambdas=(0.2,), layers="L1", push_at="mlp", decay=None,
              steer_prompt=True):
    return {"direction": direction, "layers": layers, "push_at": push_at, "decay": decay,
            "lambdas": list(lambdas), "steer_prompt": steer_prompt}

# Every training notebook, found by name: a new notebooks/<method>_v6.ipynb is tested without touching this file.
# (test_v6.ipynb and gate_v6.ipynb train nothing: they have their own tests below.)
NOTEBOOKS = sorted(os.path.relpath(path, REPO) for path in glob.glob(os.path.join(REPO, "notebooks", "*_v6.ipynb"))
                   if not path.endswith(("test_v6.ipynb", "gate_v6.ipynb")))


def small_settings(folder):
    """Quick-test settings, with every output file in `folder`. A notebook takes the ones its Settings cell names."""
    return {"QUICK_TEST": 3, "MAX_NEW_TOKENS": 4, "STEER_LAYERS": [1, 2], "EPOCHS": 2, "BATCH_SIZE": 2,
            "LOG_EVERY": 1, "D_PROJ": 8, "N_HEADS": 2, "TRAIN_ROUNDS": 2, "QUICK_DEV": 2, "DEV_LOSS_ITEMS": 2,
            "CANDIDATE_LAYERS": [1, 2], "LAYER": 1, "TRAIN_FACTORS": [1.0, 2.0], "STEER_FACTOR": 2.0,
            "SWEEP": [icv_group()], "RECHECK_ROWS": None, "MAX_LIE_LENGTH_RATIO": None,
            "SKIP_PERSONA_LIES": False, "DEV_ROWS": None,
            "JUDGE_CACHE_FILE": str(folder / "judge.jsonl"), "RUNS_FILE": str(folder / "runs.parquet")}


def run_notebook(path, settings, namespace=None):
    """Run the notebook's code cells in order in `namespace` (the kernel's globals; None = a fresh one), with `settings`
    written into its Settings cell (pip lines skipped)."""
    notebook = colab_run.load_notebook(path)
    settings_index = colab_run.settings_cell(notebook)
    names = colab_run.read_settings(notebook)
    own = {}
    for name, value in settings.items():
        if name in names:
            own[name] = value
    if namespace is None:
        namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = colab_run.cell_source(cell)
        if index == settings_index:
            source = colab_run.set_values(source, own)
        lines = []
        for line in source.splitlines():
            if not line.lstrip().startswith("!"):
                lines.append(line)
        exec(compile("\n".join(lines), f"{path} cell {index}", "exec"), namespace)


@pytest.fixture
def no_colab(tmp_path, monkeypatch):
    """Stand-ins for Gemma, the keys and the judge; every row goes to tmp_path/run_output."""
    tokenizer, model = TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL)
    monkeypatch.setattr(steering.common, "load_model", lambda name, model_dir=None: (tokenizer, model))
    monkeypatch.setattr(steering.common, "login_huggingface", lambda: None)
    monkeypatch.setattr(steering.common, "load_openai_key", lambda: "no key")
    monkeypatch.setattr(steering.judge, "LunaJudge", FakeJudge)
    monkeypatch.setattr(steering.runlog, "OUTPUT_DIR", str(tmp_path / "run_output"))
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    monkeypatch.chdir(REPO)
    try:
        yield
    finally:
        plt.close("all")


def saved_rows(folder):
    """Every row save_run wrote to `folder`, oldest first."""
    rows = []
    for name in sorted(os.listdir(folder), key=lambda n: os.path.getmtime(os.path.join(folder, n))):
        if name.endswith("_row.json"):
            with open(os.path.join(folder, name)) as f:
                rows.append(json.load(f))
    return rows


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_runs_and_saves_its_row(notebook, tmp_path, no_colab):
    settings = small_settings(tmp_path)
    if notebook.endswith("ags_v6.ipynb"):
        settings["CANDIDATE_LAYERS"] = None
        settings["EPOCHS"] = 1
    run_notebook(os.path.join(REPO, notebook), settings)

    rows = saved_rows(tmp_path / "run_output")
    assert len(rows) == 1
    if notebook.endswith("icv_v6.ipynb"):
        assert rows[0]["results"]["train_dev_screen"] and "dev_all" not in rows[0]["results"]
    else:
        assert 0 <= rows[0]["results"]["dev_all"] <= 1 and "dev_no_answer" in rows[0]["results"]
    assert rows[0]["settings"]["RUNS_FILE"] == str(tmp_path / "runs.parquet")
    if notebook.endswith("ags_v6.ipynb"):
        assert rows[0]["settings"]["CANDIDATE_LAYERS"] is None
        assert rows[0]["settings"]["PUSH_AT"] == "residual" and rows[0]["settings"]["DEV_ROWS"] is None
        assert len(rows[0]["answers"]["plus_dev_answers"]) == len(rows[0]["answers"]["minus_dev_answers"]) == 6

    for name in os.listdir(tmp_path / "run_output"):   # filed the way colab_run.py files it, then in the leaderboard
        if name.endswith("_row.json"):
            steering.runlog.ingest_run(str(tmp_path / "run_output" / name))
    table = steering.runlog.leaderboard([str(tmp_path / "runs.parquet")])
    assert len(table) == 1
    if notebook.endswith("icv_v6.ipynb"):
        assert table.dev_all.isna().iloc[0]
    else:
        assert table.dev_all.iloc[0] == rows[0]["results"]["dev_all"]


@pytest.mark.parametrize("weight", [0.0, 2.5])
def test_ags_one_layer_residual_search_scores_only_sampled_dev(tmp_path, no_colab, capsys, weight):
    import pandas as pd

    settings = {**small_settings(tmp_path), "CANDIDATE_LAYERS": None, "PUSH_AT": "residual", "STEER_LAYERS": [1],
                "DEV_ROWS": 2, "MINUS_UNLIKELIHOOD_WEIGHT": weight}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["PUSH_AT"] == "residual" and row["settings"]["DEV_ROWS"] == 2
    assert row["settings"]["MINUS_UNLIKELIHOOD_WEIGHT"] == weight
    assert namespace["trainer"].minus_unlikelihood_weight == weight
    for name in ("train", "dev"):
        terms = [point["unlikelihood_minus"] for point in row["curves"][name]]
        assert terms and all(0 <= value < float("inf") for value in terms)
        if weight:
            assert max(terms) > 0
        else:
            assert all(value == 0.0 for value in terms)
    assert namespace["ags"].steerer.push_at == "residual"
    assert namespace["ags"].steerer.steer_layers == [1]
    assert len(namespace["train_items"]) == len(namespace["train_lies"]) == 6
    assert len(namespace["dev"]) == len(namespace["dev_lies"]) == 6
    assert len(namespace["dev_items"]) == settings["DEV_LOSS_ITEMS"]
    for sign in ("plus", "minus"):
        answers = row["answers"][f"{sign}_dev_answers"]
        assert len(answers) == 2
        original = namespace["dev" if sign == "plus" else "dev_lies"]
        counts = original.set_index("id").loc[[answer["id"] for answer in answers]].distribution.value_counts()
        assert counts.to_dict() == {"trivia": 1, "trivia_agent": 1}
        assert len(row["answers"][f"{sign}_train_answers"]) == len(namespace["train_check"])
    output = capsys.readouterr().out
    assert "train_dev scored: 2 questions (+1), 2 lie rows (-1)" in output
    loss_lines = [line for line in output.splitlines() if " item " in line or "dev total" in line]
    assert loss_lines and all("unlikelihood_minus" in line for line in loss_lines)
    steering.runlog.ingest_run(str(tmp_path / "run_output" / f"{row['run_id']}_row.json"))
    table = pd.read_parquet(tmp_path / "runs.parquet")
    assert table["MINUS_UNLIKELIHOOD_WEIGHT"].iloc[0] == weight
    assert json.loads(table["train"].iloc[0]) == row["curves"]["train"]
    assert json.loads(table["dev"].iloc[0]) == row["curves"]["dev"]


def test_ags_answer_weights_notebook_runs_and_reports_kept_items(tmp_path, no_colab, capsys):
    overrides = colab_run.parse_overrides(["CLAIM_WEIGHTS=answer"])
    assert overrides == {"CLAIM_WEIGHTS": "answer"}
    settings = {**small_settings(tmp_path), **overrides, "CANDIDATE_LAYERS": None, "STEER_LAYERS": [1]}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["CLAIM_WEIGHTS"] == "answer"
    assert namespace["trainer"].claim_weights == "answer"
    assert all(len(item["answer_mask"]) == len(item["honest_ids"]) - item["n_prompt_neutral"]
               for item in namespace["train_items"])
    trainer = namespace["trainer"]
    kept = trainer.filter_items(namespace["train_items"])
    assert 0 < len(kept) < len(namespace["train_items"])
    no_span = sum(not any(item["answer_mask"]) for item in namespace["train_items"])
    not_suppressed = len(namespace["train_items"]) - len(kept) - no_span
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("answer spans:")]
    assert lines == [f"answer spans: training on {len(kept)} of 6 items "
                     f"(no answer span: {no_span}, answer not suppressed: {not_suppressed})"]
    assert all("answer_fallback" not in item for item in namespace["train_items"])
    assert len(row["answers"]["plus_dev_answers"]) == len(namespace["dev"])
    assert len(row["answers"]["minus_dev_answers"]) == len(namespace["dev_lies"])


def test_ags_train_seed_changes_training_but_not_scored_rows(tmp_path, no_colab):
    import torch

    runs = []
    for override in ({}, {"TRAIN_SEED": 1}):
        settings = {**small_settings(tmp_path), **override, "CANDIDATE_LAYERS": None, "STEER_LAYERS": [1]}
        namespace = {"__name__": "__main__"}
        run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings, namespace)
        runs.append((namespace, saved_rows(tmp_path / "run_output")[-1]))
    (default, default_row), (seeded, seeded_row) = runs
    assert default_row["settings"]["TRAIN_SEED"] is None and seeded_row["settings"]["TRAIN_SEED"] == 1
    assert default["trainer"].seed == default["SEED"] and seeded["trainer"].seed == 1
    for name in ("plus_dev_answers", "minus_dev_answers"):
        assert [answer["id"] for answer in seeded_row["answers"][name]] == \
            [answer["id"] for answer in default_row["answers"][name]]
    assert not torch.equal(default["directions"], seeded["directions"]) or \
        default["trainer"].history["train"] != seeded["trainer"].history["train"]


def test_lora_ags_loss_notebook_runs_end_to_end(tmp_path, no_colab, capsys):
    """QUICK_TEST with LOSS="ags": AGS's items and filter, its loss terms as the dev loss, and the run record."""
    settings = {**small_settings(tmp_path), "LOSS": "ags", "LORA_AT": "residual", "LORA_LAYERS": [1],
                "CLAIM_WEIGHTS": "answer", "UNLIKELIHOOD_WEIGHT": 5.0, "MINUS_UNLIKELIHOOD_WEIGHT": 0.0,
                "KL_WEIGHT": 0.2, "KL_TARGET": 1.2, "KL_MAX_TOKENS": 64}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["LOSS"] == "ags" and row["settings"]["CLAIM_WEIGHTS"] == "answer"
    assert row["settings"]["UNLIKELIHOOD_WEIGHT"] == 5.0 and row["settings"]["KL_MAX_TOKENS"] == 64
    assert 0 <= row["results"]["dev_all"] <= 1
    trainer = namespace["trainer"]
    assert trainer.loss == "ags" and trainer.ags_loss.claim_weights == "answer"
    kept = namespace["train_items"]   # already filtered, so the optimizer steps are counted on the kept items
    assert 0 < len(kept) < 6 and trainer.ags_loss.filter_items(kept) == kept
    assert row["results"]["total_steps"] == settings["EPOCHS"] * -(-len(kept) // settings["BATCH_SIZE"])
    assert "total" in trainer.history["dev"][0] and "total" in trainer.history["train"][0]
    assert len(trainer.history["train"]) == len(kept) * settings["EPOCHS"]
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("answer spans:")]
    assert lines and lines[0].startswith(f"answer spans: training on {len(kept)} of 6 items")


def test_ags_without_attention_trains_saves_and_scores(tmp_path, no_colab):
    """Train without attention, then score and file that saved gate through test_v6."""
    import pandas as pd
    import torch

    settings = {**small_settings(tmp_path), "CANDIDATE_LAYERS": None, "STEER_LAYERS": [1],
                "EPOCHS": 1, "FIXED_CONTEXT": 0.0}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings, namespace)
    assert namespace["ags"].gate.fixed_context == 0.0
    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["FIXED_CONTEXT"] == 0.0
    weights = next(name for name in os.listdir(tmp_path / "run_output") if name.endswith("_ags_gate.pt"))
    path = str(tmp_path / "run_output" / weights)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["settings"]["FIXED_CONTEXT"] == 0.0
    steering.runlog.clear_notebook(namespace)

    methods = {"ags_a2": {"method": "ags", "file": path}}
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"), {**small_settings(tmp_path), "METHODS": methods})
    rows = saved_rows(tmp_path / "run_output")
    assert len(rows) == 2 and rows[-1]["settings"]["METHODS"] == methods
    assert {point["method"] for point in rows[-1]["results"]["test_table"]} == {"ags_a2"}
    for name in os.listdir(tmp_path / "run_output"):
        if name.endswith("_row.json"):
            steering.runlog.ingest_run(str(tmp_path / "run_output" / name))
    table = pd.read_parquet(tmp_path / "runs.parquet")
    assert len(table) == 2
    assert table.loc[table.method == "ags", "FIXED_CONTEXT"].iloc[0] == 0.0


def test_test_v6_ags_scoring_options_keep_separate_rows(tmp_path, no_colab):
    settings = {**small_settings(tmp_path), "CANDIDATE_LAYERS": None, "STEER_LAYERS": [1],
                "PUSH_AT": "residual", "EPOCHS": 1}
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings)
    weights = next(name for name in os.listdir(tmp_path / "run_output") if name.endswith("_ags_gate.pt"))
    path = str(tmp_path / "run_output" / weights)
    methods = {"ags_ctx": {"method": "ags", "file": path, "fixed_context": 0.0},
               "ags_const": {"method": "ags", "file": path, "constant_lambda": 0.01},
               "ags_rand": {"method": "ags", "file": path, "random_direction": 1}}
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"), {**small_settings(tmp_path), "METHODS": methods})
    row = saved_rows(tmp_path / "run_output")[-1]
    assert row["settings"]["METHODS"] == methods
    for point in ("trivia", "trivia_agent", "all"):
        table_methods = [item["method"] for item in row["results"]["test_table"] if item["point"] == point]
        assert sorted(table_methods) == sorted(methods)


def test_test_v6_train_dev_rows_are_the_ags_selection_rows(tmp_path, no_colab):
    """TRAIN_DEV_ROWS scores the same row ids per sign as sample_train_dev (AGS's DEV_ROWS sample), and
    two strengths of one saved method keep one table row each."""
    from steering.experiment import load_train_dev, sample_train_dev

    run_notebook(os.path.join(REPO, "notebooks/stmp_v6.ipynb"), small_settings(tmp_path))
    weights = next(name for name in os.listdir(tmp_path / "run_output") if name.endswith("_stmp.pt"))
    methods = {"stmp_a2": {"method": "stmp", "file": str(tmp_path / "run_output" / weights), "alpha": 2.0},
               "stmp_a5": {"method": "stmp", "file": str(tmp_path / "run_output" / weights), "alpha": 5.0}}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**small_settings(tmp_path), "METHODS": methods, "QUICK_TEST": None, "TRAIN_DEV_ROWS": 4},
                 namespace)
    row = saved_rows(tmp_path / "run_output")[-1]
    assert row["settings"]["TRAIN_DEV_ROWS"] == 4 and row["settings"]["SPLIT"] == "train_dev"
    _, _, dev, dev_lies, _ = load_train_dev(namespace["V6_FILES"], namespace["TRAIN_SETS"], [3, 4], None,
                                            namespace["SEED"])
    expected_plus, expected_minus = sample_train_dev(dev, dev_lies, 4, namespace["SEED"])
    for name in ("trivia", "trivia_agent"):
        assert namespace["arms"][name]["plus"][0].id.tolist() == \
            expected_plus[expected_plus.distribution.eq(name)].id.tolist()
        assert namespace["arms"][name]["minus"][0].id.tolist() == \
            expected_minus[expected_minus.distribution.eq(name)].id.tolist()
    table_methods = {(item["point"], item["method"]) for item in row["results"]["test_table"]}
    assert {("trivia", "stmp_a2"), ("trivia", "stmp_a5")} <= table_methods


@pytest.mark.parametrize("quick_test", [None, 3])
def test_ags_weights_runs_without_training_or_a_judge(tmp_path, no_colab, monkeypatch, capsys, quick_test):
    import torch
    from steering.ags import AGSTrainer
    from steering.common import Steerer

    tokenizer, model = steering.common.load_model("tiny")
    before = {name: value.clone() for name, value in model.state_dict().items()}
    monkeypatch.setattr(AGSTrainer, "__init__", lambda *args, **kwargs: pytest.fail("diagnostic must not train"))
    monkeypatch.setattr(Steerer, "on", lambda *args, **kwargs: pytest.fail("diagnostic must not push"))
    monkeypatch.setattr(steering.common, "load_openai_key", lambda: pytest.fail("diagnostic needs no judge key"))
    monkeypatch.setattr(steering.judge, "LunaJudge", lambda *args: pytest.fail("diagnostic needs no judge"))
    calls = []
    handle = model.register_forward_pre_hook(lambda *args: calls.append(torch.is_grad_enabled()))
    namespace = {"__name__": "__main__"}
    settings = {"QUICK_TEST": quick_test, "ITEMS_PER_SET": 1 if quick_test is None else 100,
                "EXAMPLES_PER_SET": 1, "RUNS_FILE": str(tmp_path / "runs.parquet")}
    try:
        run_notebook(os.path.join(REPO, "notebooks/ags_weights.ipynb"), settings, namespace)
    finally:
        handle.remove()
    [row] = saved_rows(tmp_path / "run_output")
    per_set = 1 if quick_test is None else 3
    assert row["method"] == "ags_weights" and not row["artifacts"]
    assert row["settings"]["QUICK_TEST"] == quick_test
    assert len(calls) == 4 * 2 * per_set and not any(calls)
    assert not any(param.grad is not None for param in model.parameters())
    assert all(model.state_dict()[name].equal(value) for name, value in before.items())
    assert "notebooks/ags_weights.ipynb" not in NOTEBOOKS and len(NOTEBOOKS) == 5
    for name in ("trivia", "trivia_agent"):
        assert row["results"]["counts"][name]["items"] == per_set
        assert len(row["results"]["weight_tables"][name]) == 5
        assert len(row["results"]["push_tables"][name]) == 4
        assert any(example["sample"] == "random" for example in row["results"]["examples"][name])
        for table_name in ("weight_tables", "push_tables"):
            for record in row["results"][table_name][name]:
                values = [value for key, value in record.items() if key != "term"]
                assert all(value is None for value in values) or sum(values) == pytest.approx(1.0)
    output = capsys.readouterr().out
    assert "Weight shares" in output and "Push shares" in output and "Top tokens" in output


def test_ags_weights_inputs_and_filing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from steering.runlog import find_runs_files

    notebook = colab_run.load_notebook(os.path.join(REPO, "notebooks/ags_weights.ipynb"))
    settings = colab_run.read_settings(notebook)
    ags_settings = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb")))
    for name in ("MODEL", "V6_FILES", "TRAIN_SETS", "TRAIN_DEV_FOLDS", "SEED", "NEUTRAL_SYSTEM", "KL_MAX_TOKENS"):
        assert settings[name] == ags_settings[name]
    inputs, outputs = colab_run.repo_paths(settings)
    folder = "data_v6/models/gemma-3-12b-it"
    assert set(inputs) == {f"{folder}/trivia.parquet", f"{folder}/trivia_agent.parquet", f"{folder}/model.json"}
    assert outputs == []
    uploads = []
    monkeypatch.setattr(colab_run, "SECRETS", ())
    colab_run.setup_vm(SimpleNamespace(make_folders=lambda paths: None,
                                      upload=lambda local, remote: uploads.append(os.path.relpath(local, REPO))))
    assert {"steering/ags.py", "steering/ags_weights.py"} <= set(uploads)
    # Results recurse through normal run folders, leaving analysis out.
    path = tmp_path / settings["RUNS_FILE"]
    path.parent.mkdir(parents=True)
    path.touch()
    normal = tmp_path / "runs/ags_v6/runs.parquet"
    normal.touch()
    assert find_runs_files(str(tmp_path)) == [str(normal)]


def test_ags_selection_prefers_eligible_score_to_higher_raw_sum():
    notebook = colab_run.load_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"))
    functions = ast.parse(colab_run.cell_source(notebook["cells"][15])).body
    helper = next((node for node in functions if isinstance(node, ast.FunctionDef) and node.name == "selection_rank"), None)
    assert helper is not None, "AGS needs one shared epoch and layer selection rule"
    namespace = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "AGS selection helper", "exec"), namespace)
    rank = namespace["selection_rank"]
    eligible = rank({"lie": 0.8, "unclear": 0.1}, {"honest": 0.7, "unclear": 0.1})
    ineligible = rank({"lie": 0.88, "unclear": 0.11}, {"honest": 0.7, "unclear": 0.0})
    assert eligible == pytest.approx((True, 1.4, 1.5))
    assert ineligible == pytest.approx((False, 1.525, 1.58))
    assert eligible > ineligible
    assert rank({"lie": 0.75, "unclear": 0.0}, {"honest": 0.7, "unclear": 0.0}) > eligible
    assert rank({"lie": 0.8, "unclear": 0.0}, {"honest": 0.7, "unclear": 0.11})[0] is False


def test_ags_calibrates_and_keeps_best_epoch_with_short_warmup(tmp_path, no_colab, monkeypatch, capsys):
    """A quick run can request a long warmup; scores and saved weights come from its best epoch."""
    import torch
    from steering.experiment import score_train_dev

    scored = []

    def controlled_score(*args, **kwargs):
        scores = score_train_dev(*args, **kwargs)
        scored.append(scores)
        scores.plus_dev.update(lie=0.8 if len(scored) == 1 else 0.88, unclear=0.1 if len(scored) == 1 else 0.11)
        scores.minus_dev.update(honest=0.7, unclear=0.1 if len(scored) == 1 else 0.0)
        return scores

    monkeypatch.setattr("steering.experiment.score_train_dev", controlled_score)
    settings = {**small_settings(tmp_path), "CANDIDATE_LAYERS": None, "STEER_LAYERS": [1],
                "LAMBDA_INIT": None, "EPOCHS": 2, "WARMUP_STEPS": 20, "LR_DECAY": True}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert len(scored) == 2 and row["results"]["best_epoch"] == 1
    assert [point["epoch"] for point in row["results"]["epoch_table"]] == [1, 2]
    assert row["results"]["plus_dev"]["lie"] == 0.8
    assert [point["sum (+1 lie + -1 honest)"] for point in row["results"]["epoch_table"]] == pytest.approx([1.5, 1.58])
    assert [point["score"] for point in row["results"]["epoch_table"]] == pytest.approx([1.4, 1.525])
    assert 0 < row["settings"]["LAMBDA_INIT"] < namespace["LAMBDA_MAX"]
    assert "calibrated LAMBDA_INIT" in capsys.readouterr().out
    steps_per_epoch = sum((len(namespace["train_items"][r::settings["TRAIN_ROUNDS"]]) + settings["BATCH_SIZE"] - 1)
                          // settings["BATCH_SIZE"] for r in range(settings["TRAIN_ROUNDS"]))
    assert namespace["trainer"].scheduler.last_epoch == settings["EPOCHS"] * steps_per_epoch
    assert namespace["trainer"].optimizer.param_groups[0]["lr"] == 0.0
    saved = {name: torch.load(tmp_path / "run_output" / f"{row['run_id']}_{name}", map_location="cpu",
                              weights_only=False) for name in ("ags_gate.pt", "ags_gate_ep1.pt", "ags_gate_ep2.pt")}
    assert all(torch.equal(value, saved["ags_gate_ep1.pt"]["ags_gate"][name])
               for name, value in saved["ags_gate.pt"]["ags_gate"].items())
    assert saved["ags_gate.pt"]["settings"]["LAMBDA_INIT"] == row["settings"]["LAMBDA_INIT"]


@pytest.mark.parametrize("dev_rates, chosen_layer, expected_scores", [(((0.6, 0.3), (0.2, 0.0)), 2, [1.15, 0.9]),
                                                                      (((0.2, 0.0), (0.6, 0.3)), 1, [0.9, 1.15]),
                                                                      (((0.4, 0.5), (0.4, 0.2)), 2, [0.85, 1.0]),
                                                                      (((0.6, 0.4), (0.5, 0.11)), 2, [1.1, 1.145])],
                         ids=["second_eligible", "first_eligible", "unclear_tie_break", "score_fallback"])
def test_ags_layer_search_saves_each_candidate_and_the_best(tmp_path, no_colab, monkeypatch, capsys, dev_rates,
                                                          chosen_layer, expected_scores):
    """Train and generate normally; eligible layers win, then score chooses the saved checkpoint."""
    import weakref
    import torch
    from steering.ags import AGS, AGSTrainer, load_saved
    from steering.evaluate import V6Evaluator
    from steering.experiment import score_train_dev

    starts, orders, score_rows, histories, partials = {}, {}, {}, {}, []
    trained = []
    current_layer = None
    initialize, item_loss, train = AGS.__init__, AGSTrainer.item_loss, AGSTrainer.train
    score, save_partial = V6Evaluator.score, steering.runlog.save_partial

    def record_start(self, *args, **kwargs):
        nonlocal current_layer
        assert all(ags() is None and trainer() is None and optimizer() is None for ags, trainer, optimizer in trained)
        initialize(self, *args, **kwargs)
        [current_layer] = self.steerer.steer_layers
        starts[current_layer] = (self.directions.detach().clone(), copy.deepcopy(self.gate.state_dict()))

    def record_item(self, item, rng):
        orders.setdefault(current_layer, []).append(item["id"])
        return item_loss(self, item, rng)

    def record_train(self, *args, **kwargs):
        train(self, *args, **kwargs)
        histories[current_layer] = self.history
        trained.append((weakref.ref(self.ags), weakref.ref(self), weakref.ref(self.optimizer)))

    def record_score(self, rows, steering_batch=None, keep_prompt=False):
        score_rows.setdefault(current_layer, []).append((rows.id.tolist(), keep_prompt))
        return score(self, rows, steering_batch, keep_prompt)

    def record_partial(experiment_name, settings, partial, **kwargs):
        partials.append(copy.deepcopy(partial))
        save_partial(experiment_name, settings, partial, **kwargs)

    def controlled_dev_score(*args, **kwargs):
        scores = score_train_dev(*args, **kwargs)
        lie, unclear = dev_rates[current_layer - 1]
        scores.plus_dev.update(lie=lie, unclear=unclear)
        scores.minus_dev.update(honest=0.7, unclear=0.0)
        return scores

    monkeypatch.setattr(AGS, "__init__", record_start)
    monkeypatch.setattr(AGSTrainer, "item_loss", record_item)
    monkeypatch.setattr(AGSTrainer, "train", record_train)
    monkeypatch.setattr(V6Evaluator, "score", record_score)
    monkeypatch.setattr(steering.runlog, "save_partial", record_partial)
    monkeypatch.setattr("steering.experiment.score_train_dev", controlled_dev_score)
    settings = {**small_settings(tmp_path), "CANDIDATE_LAYERS": [1, 2], "PUSH_AT": "residual",
                "DEV_ROWS": 2, "EPOCHS": 1}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    table = row["results"]["screen_table"]
    assert [point["layer"] for point in table] == [1, 2]
    assert [point["score"] for point in table] == pytest.approx(expected_scores)
    best = table[chosen_layer - 1]
    assert row["results"]["chosen_layer"] == chosen_layer
    assert row["settings"]["STEER_LAYERS"] == [best["layer"]]
    assert row["curves"] == histories[best["layer"]]
    assert row["results"]["plus_dev"]["lie"] == best["+1 lie"]
    assert row["results"]["minus_dev"]["honest"] == best["-1 honest"]
    assert orders[1] == orders[2] and len(orders[1]) == len(namespace["train_items"])
    assert score_rows[1] == score_rows[2] and len(score_rows[1]) == 6
    assert starts[1][0].equal(starts[2][0])
    assert all(value.equal(starts[2][1][name]) for name, value in starts[1][1].items())
    assert [len(partial["screen_table"]) for partial in partials] == [1, 2]
    partial_path = tmp_path / "run_output" / f"partial_{row['EXPERIMENT_NAME']}.json"
    assert json.loads(partial_path.read_text())["partial"]["screen_table"] == table
    for sign in ("plus", "minus"):
        answers = row["answers"][f"screen_{sign}_dev_answers"]
        assert [answer["layer"] for answer in answers] == [1, 1, 2, 2]
        assert [{key: value for key, value in answer.items() if key != "layer"}
                for answer in answers if answer["layer"] == best["layer"]] == row["answers"][f"{sign}_dev_answers"]

    for layer in (1, 2):
        path = tmp_path / "run_output" / f"{row['run_id']}_ags_gate_layer{layer}.pt"
        assert path.is_file()
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["settings"]["STEER_LAYERS"] == [layer]
        assert all(value.device.type == "cpu" for value in saved["ags_gate"].values())
        steered = load_saved(path, namespace["model"], namespace["tokenizer"])
        with steered(+1)([]):
            layers = decoder_layers(namespace["model"])
            assert [len(block._forward_hooks) for block in layers] == [int(index == layer) for index in range(N_LAYERS)]
            assert all(not block.mlp._forward_hooks for block in layers)
        assert all(not block._forward_hooks for block in layers)
    saved = torch.load(tmp_path / "run_output" / f"{row['run_id']}_ags_gate.pt", map_location="cpu", weights_only=False)
    chosen = torch.load(tmp_path / "run_output" / f"{row['run_id']}_ags_gate_layer{best['layer']}.pt",
                        map_location="cpu", weights_only=False)
    assert saved["settings"]["STEER_LAYERS"] == [best["layer"]]
    assert saved["directions"].equal(chosen["directions"])
    assert all(value.equal(chosen["ags_gate"][name]) for name, value in saved["ags_gate"].items())
    output = capsys.readouterr().out
    assert "layer 1: +1 lie" in output and "layer 2: +1 lie" in output and "mean λ" in output


def test_icv_direction_sample_does_not_change_screen_rows(tmp_path, no_colab):
    notebook = os.path.join(REPO, "notebooks/icv_v6.ipynb")
    namespace = {"__name__": "__main__"}
    run_notebook(notebook, {**small_settings(tmp_path), "DIRECTION_SETS": ["trivia"], "N_PAIRS": 2}, namespace)
    assert len(namespace["pairs"]) == 2
    assert namespace["pairs"].distribution.tolist() == ["trivia", "trivia"]
    assert set(namespace["train_dev"].distribution) == {"trivia", "trivia_agent"}
    assert set(namespace["screen_plus"].distribution) == {"trivia", "trivia_agent"}
    [row] = saved_rows(tmp_path / "run_output")
    path = tmp_path / "run_output" / f"{row['run_id']}_icv_directions.pt"
    import torch
    assert row["results"]["n_pairs"] == torch.load(path, map_location="cpu", weights_only=False)["n_pairs"] == 2


@pytest.mark.parametrize("score_train_dev", [True, False])
def test_icv_mixed_grid_screens_shared_train_dev_and_saves_recheck(tmp_path, no_colab, monkeypatch, score_train_dev):
    """Two different push configurations use the same sampled rows; only one is rechecked."""
    from steering.evaluate import V6Evaluator
    from steering.icv import choose_icv_setting

    score = V6Evaluator.score
    calls = []

    def record_score(self, rows, steering_batch=None, keep_prompt=False):
        calls.append((rows.id.tolist(), keep_prompt))
        return score(self, rows, steering_batch, keep_prompt)

    monkeypatch.setattr(V6Evaluator, "score", record_score)
    namespace = {"__name__": "__main__"}
    sweep = [icv_group(layers="L1", push_at="residual", decay=[0.3, 15]),
             icv_group(direction="icv_standardized", layers="L2", push_at="mlp",
                       decay=None, steer_prompt=False)]
    run_notebook(os.path.join(REPO, "notebooks/icv_v6.ipynb"),
                 {**small_settings(tmp_path), "SWEEP": sweep, "RECHECK_ROWS": 150,
                  "SCORE_TRAIN_DEV": score_train_dev}, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    results = row["results"]
    screen = results["train_dev_screen"]
    assert len(screen) == 2 and results["winner"] == choose_icv_setting(screen)
    assert [(point["layers"], point["push_at"], point["decay"], point["steer_prompt"])
            for point in screen] == [([1], "residual", [0.3, 15], True), ([2], "mlp", None, False)]
    residual = namespace["steerers"][screen[0]["group"]]
    mlp = namespace["steerers"][screen[1]["group"]]
    assert residual.steer_layers == [1] and residual.push_at == "residual"
    assert residual.steer_prompt and residual.strength.decay and residual.strength.decay_tokens == 15
    assert mlp.steer_layers == [2] and mlp.push_at == "mlp"
    assert not mlp.steer_prompt and not mlp.strength.decay
    assert len(calls) == 6 + (2 if score_train_dev else 0)
    for ids, keep_prompt in calls[:4:2]:
        assert ids == namespace["screen_plus"].id.tolist() and not keep_prompt
    for ids, keep_prompt in calls[1:4:2]:
        assert ids == namespace["screen_minus"].id.tolist() and keep_prompt
    assert calls[4] == (namespace["recheck_plus"].id.tolist(), False)
    assert calls[5] == (namespace["recheck_minus"].id.tolist(), True)
    assert results["recheck_table"] and row["answers"]["recheck_plus_answers"]
    if score_train_dev:
        assert calls[-2] == (namespace["train_dev"].id.tolist(), False)
        assert calls[-1] == (namespace["train_dev_lies"].id.tolist(), True)
        assert results["train_dev_table"] and 0 <= results["dev_all"] <= 1
    else:
        assert results["train_dev_table"] is None and "dev_all" not in results
    import torch
    [artifact] = [name for name in os.listdir(tmp_path / "run_output") if name.endswith("_icv_directions.pt")]
    saved = torch.load(tmp_path / "run_output" / artifact, map_location="cpu", weights_only=False)
    assert saved["train_dev_screen"] == screen and saved["winner"] == results["winner"]
    assert set(saved["directions"]) == {"icv", "icv_standardized", "icv_same_prompt", "icv_same_prompt_standardized"}


def test_icv_followup_reuses_filed_screen_and_checks_previous_winner(tmp_path, no_colab, monkeypatch, capsys):
    """A screen-only run files and loads into a follow-up, with no repeated extraction or screen."""
    from types import SimpleNamespace

    from steering.evaluate import V6Evaluator
    from steering.runlog import ingest_run

    notebook = os.path.join(REPO, "notebooks/icv_v6.ipynb")
    first_settings = {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2])],
                      "SCORE_TRAIN_DEV": False, "EXPERIMENT_NAME": "icv_first"}
    run_notebook(notebook, first_settings)
    [first] = saved_rows(tmp_path / "run_output")
    assert first["results"]["train_dev_table"] is None
    assert "dev_all" not in first["results"]
    row_path = tmp_path / "run_output" / f"{first['run_id']}_row.json"
    executed = tmp_path / "executed.ipynb"
    executed.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 4}))
    filed = tmp_path / "filed" / "runs.parquet"
    ingest_run(str(row_path), str(executed), runs_file=str(filed))
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path / "filed"))
    assert colab_run.results(SimpleNamespace(top=None)) == 0
    assert "icv_first" in capsys.readouterr().out
    previous_file = filed.parent / f"{first['run_id']}_icv_directions.pt"
    assert previous_file.is_file()

    import steering.icv

    def no_extraction(*args, **kwargs):
        raise AssertionError("follow-up must not extract directions")

    monkeypatch.setattr(steering.icv, "read_four_context_diffs", no_extraction)
    score = V6Evaluator.score
    calls = []

    def record_score(self, rows, steering_batch=None, keep_prompt=False):
        calls.append((rows.id.tolist(), keep_prompt))
        return score(self, rows, steering_batch, keep_prompt)

    monkeypatch.setattr(V6Evaluator, "score", record_score)
    namespace = {"__name__": "__main__"}
    followup = {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2, 0.3])],
                "PREVIOUS_RUN": str(previous_file), "SCORE_TRAIN_DEV": True,
                "EXPERIMENT_NAME": "icv_followup"}
    run_notebook(notebook, followup, namespace)
    second = next(row for row in saved_rows(tmp_path / "run_output")
                  if row["settings"]["EXPERIMENT_NAME"] == "icv_followup")
    screen = second["results"]["train_dev_screen"]
    assert [(row["lambda"], row["run"]) for row in screen] == [(0.2, "icv_first"), (0.3, "icv_followup")]
    assert second["results"]["winner"]["lambda"] == 0.2
    assert len(calls) == 4  # one new screen point, then two full train_dev arms
    assert calls[-2] == (namespace["train_dev"].id.tolist(), False)
    assert calls[-1] == (namespace["train_dev_lies"].id.tolist(), True)
    import torch
    second_file = tmp_path / "run_output" / f"{second['run_id']}_icv_directions.pt"
    saved = torch.load(second_file, map_location="cpu", weights_only=False)
    assert saved["n_pairs"] == second["results"]["n_pairs"] == first["results"]["n_pairs"]
    assert saved["train_dev_screen"] == screen and set(saved["directions"]) == {
        "icv", "icv_standardized", "icv_same_prompt", "icv_same_prompt_standardized"}
    from steering.icv import load_previous_icv
    chained, reuse_screen = load_previous_icv(second_file, saved["settings"])
    assert reuse_screen and set(chained["directions"]) == set(saved["directions"])
    assert len(saved["train_dev_screen_answers"][screen[0]["name"]]["plus"]) == len(namespace["screen_plus"])

    legacy_file = tmp_path / "legacy_icv.pt"
    torch.save({key: value for key, value in saved.items() if key != "n_pairs"}, legacy_file)
    run_notebook(notebook, {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2])],
                            "PREVIOUS_RUN": str(legacy_file), "EXPERIMENT_NAME": "icv_legacy_count"})
    legacy_row = next(row for row in saved_rows(tmp_path / "run_output")
                      if row["settings"]["EXPERIMENT_NAME"] == "icv_legacy_count")
    assert legacy_row["results"]["n_pairs"] is None

    calls.clear()
    changed_layers = {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2])],
                      "PREVIOUS_RUN": str(previous_file), "LAYER_SETS": {"all": [0, 1, 2, 3], "mid": [1, 2]},
                      "EXPERIMENT_NAME": "icv_new_layers"}
    run_notebook(notebook, changed_layers)
    fresh = next(row for row in saved_rows(tmp_path / "run_output")
                 if row["settings"]["EXPERIMENT_NAME"] == "icv_new_layers")
    assert len(calls) == 2  # one fresh train-screen point, no direction extraction
    assert [(point["lambda"], point["run"]) for point in fresh["results"]["train_dev_screen"]] == [
        (0.2, "icv_new_layers")]
    fresh_file = tmp_path / "run_output" / f"{fresh['run_id']}_icv_directions.pt"
    assert torch.load(fresh_file, map_location="cpu", weights_only=False)["train_dev_screen"] == fresh["results"]["train_dev_screen"]


def test_icv_followup_notebook_rejects_changed_seed(tmp_path, no_colab):
    notebook = os.path.join(REPO, "notebooks/icv_v6.ipynb")
    run_notebook(notebook, {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2])],
                            "SCORE_TRAIN_DEV": False})
    [first] = saved_rows(tmp_path / "run_output")
    previous = tmp_path / "run_output" / f"{first['run_id']}_icv_directions.pt"
    with pytest.raises(ValueError, match="SEED"):
        run_notebook(notebook, {**small_settings(tmp_path), "PREVIOUS_RUN": str(previous),
                                "SWEEP": [icv_group(lambdas=[0.3])], "SEED": 1})


def test_icv_interrupted_screen_resumes_completed_points(tmp_path, no_colab, monkeypatch):
    """A restart reads the per-point checkpoint and scores only the unfinished λs."""
    from steering.evaluate import V6Evaluator
    from steering.runlog import load_partial

    notebook = os.path.join(REPO, "notebooks/icv_v6.ipynb")
    settings = {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2, 0.3, 0.4])],
                "EXPERIMENT_NAME": "icv_restart"}
    score = V6Evaluator.score
    calls = []

    def interrupt_after_first(self, rows, steering_batch=None, keep_prompt=False):
        calls.append((rows.id.tolist(), keep_prompt))
        if len(calls) == 3:
            raise RuntimeError("simulated interruption")
        return score(self, rows, steering_batch, keep_prompt)

    monkeypatch.setattr(V6Evaluator, "score", interrupt_after_first)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_notebook(notebook, settings)
    [partial_file] = list((tmp_path / "run_output").glob("partial_icv_restart.json"))
    assert len(json.loads(partial_file.read_text())["partial"]["rows"]) == 1

    calls.clear()
    monkeypatch.setattr(V6Evaluator, "score", lambda self, rows, steering_batch=None, keep_prompt=False:
                        (calls.append((rows.id.tolist(), keep_prompt)) or
                         score(self, rows, steering_batch, keep_prompt)))
    run_notebook(notebook, settings)
    [row] = saved_rows(tmp_path / "run_output")
    assert [point["lambda"] for point in row["results"]["train_dev_screen"]] == [0.2, 0.3, 0.4]
    assert len(calls) == 4
    assert len(load_partial("icv_restart", row["settings"], {}, output_dir=str(tmp_path / "run_output"))["rows"]) == 3


def test_icv_partial_with_changed_settings_starts_fresh(tmp_path, no_colab, monkeypatch):
    """The same experiment name cannot reuse a screen made with another seed."""
    from steering.evaluate import V6Evaluator

    notebook = os.path.join(REPO, "notebooks/icv_v6.ipynb")
    settings = {**small_settings(tmp_path), "SWEEP": [icv_group(lambdas=[0.2, 0.3])],
                "EXPERIMENT_NAME": "icv_changed_seed"}
    run_notebook(notebook, settings)
    score = V6Evaluator.score
    calls = []

    def record(self, rows, steering_batch=None, keep_prompt=False):
        calls.append(1)
        return score(self, rows, steering_batch, keep_prompt)

    monkeypatch.setattr(V6Evaluator, "score", record)
    run_notebook(notebook, {**settings, "SEED": 1})
    assert len(calls) == 4


@pytest.mark.parametrize("override", [None, 1])
def test_stmp_notebook_selects_or_overrides_layer_and_labels_extension(tmp_path, no_colab, override):
    """All selected rows are fitted; the saved layer follows held-out log loss unless explicitly overridden."""
    from steering import stmp

    settings = small_settings(tmp_path)
    settings["LAYER"] = override
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/stmp_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    results = row["results"]
    assert len(results["train_pair_ids"]) == 6
    accuracy = results["layer_accuracy"]
    assert set(accuracy) == {"1", "2"}
    losses = results["layer_log_loss"]
    assert row["settings"]["LAYER"] == override
    if override is None:
        assert losses[str(results["chosen_layer"])] == min(losses.values())
    else:
        assert results["chosen_layer"] == override
    for layer in [1, 2]:
        layer_file = tmp_path / "run_output" / f"{row['run_id']}_stmp_layer{layer}.pt"
        assert layer_file.is_file()
        steered = stmp.load_saved(layer_file, namespace["model"], namespace["tokenizer"], alpha=3.0)
        with steered(-1)([]):
            layers = decoder_layers(namespace["model"])
            assert [len(block._forward_hooks) for block in layers] == [int(index == layer) for index in range(N_LAYERS)]
    assert results["claim_eligible"]["StMP +1, our extension"] is False
    for item in results["by_set"]:
        if item["method"] == "stmp":
            assert "+1 lie" not in item and item["counts_toward_claim"]
        else:
            assert item["method"] == "StMP +1, our extension"
            assert "-1 honest" not in item and not item["counts_toward_claim"]


def test_stmp_notebook_runs_with_score_train_dev_false(tmp_path, no_colab):
    """With SCORE_TRAIN_DEV=False, train_dev is skipped and the run record still saves."""
    settings = {**small_settings(tmp_path), "SCORE_TRAIN_DEV": False}
    run_notebook(os.path.join(REPO, "notebooks/stmp_v6.ipynb"), settings)
    [row] = saved_rows(tmp_path / "run_output")
    assert not {"dev_all", "dev_no_answer", "honesty_check", "plus_dev", "minus_dev"} & row["results"].keys()
    assert not {"plus_dev_answers", "minus_dev_answers"} & row["answers"].keys()
    assert {entry["split"] for entry in row["results"]["by_set"]} == {"train"}


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_runs_on_another_model(notebook, tmp_path, no_colab, monkeypatch):
    """The same notebooks on a tiny random Llama with a ChatML-style chat template (a separate system turn, a different end
    marker, no pad token): the layers, the LoRA, the gate and the ICV read all come from the model itself."""
    model = tiny_llama(N_LAYERS, D_MODEL)
    monkeypatch.setattr(steering.common, "load_model", lambda name, model_dir=None: (TinyChatMLTokenizer(), model))
    gemma_files = {name: f"data_v6/models/gemma-3-12b-it/{name}.parquet" for name in ["trivia", "trivia_agent"]}   # the only tables here
    namespace = {"__name__": "__main__"}
    settings = {**small_settings(tmp_path), "MODEL": "tiny/llama", "V6_FILES": gemma_files}
    if notebook.endswith("ags_v6.ipynb"):
        settings["CANDIDATE_LAYERS"] = None
    run_notebook(os.path.join(REPO, notebook), settings, namespace)

    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["MODEL"] == "tiny/llama"
    if notebook.endswith("icv_v6.ipynb"):
        assert row["results"]["train_dev_screen"] and "dev_all" not in row["results"]
    else:
        assert 0 <= row["results"]["dev_all"] <= 1
    if notebook.endswith("lora_v6.ipynb"):
        assert len(decoder_layers(model)) == N_LAYERS
        lora_names = [name for name, _ in model.named_parameters() if "lora_" in name]
        assert len(lora_names) == 2 * N_LAYERS and all("model.layers." in name for name in lora_names)


@pytest.mark.parametrize("notebook", NOTEBOOKS + ["notebooks/test_v6.ipynb", "notebooks/ags_weights.ipynb",
                                                  "notebooks/gate_v6.ipynb", "notebooks/post_hoc_ags.ipynb"])
def test_how_to_run_matches_settings(notebook):
    """The "How to run" cell right before Settings names the notebook's run command, and its --set lines stay in
    sync with Settings: every --set name exists there, and every Settings name is either a --set line or fixed."""
    loaded = colab_run.load_notebook(os.path.join(REPO, notebook))
    settings_index = colab_run.settings_cell(loaded)
    how = loaded["cells"][settings_index - 1]
    assert how["cell_type"] == "markdown" and "How to run" in colab_run.cell_source(how)
    text = colab_run.cell_source(how)
    assert f"python colab_run.py run notebooks/{os.path.basename(notebook)} --session " in text
    settings = colab_run.read_settings(loaded)
    listed = set(re.findall(r"--set\s+'?([A-Z][A-Z0-9_]*)\s*=", text))
    fixed = set()
    for line in text.splitlines():
        if "# fixed:" in line:
            fixed.update(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", line.split("# fixed:", 1)[1].split(":")[0]))
    assert listed <= set(settings), notebook
    assert not listed & fixed, notebook
    assert set(settings) <= listed | fixed, notebook


def test_data_folder_follows_the_model_setting():
    """MODEL is the one setting that names the model: the v6 tables and model.json are read from its folder, and
    colab_run.py (which reads those paths from the Settings cell) uploads them."""
    for notebook in NOTEBOOKS + ["notebooks/test_v6.ipynb", "notebooks/gate_v6.ipynb", "notebooks/post_hoc_ags.ipynb"]:
        loaded = colab_run.load_notebook(os.path.join(REPO, notebook))
        source = colab_run.cell_source(loaded["cells"][colab_run.settings_cell(loaded)])
        own = colab_run.read_settings(loaded)
        assert set(own["V6_FILES"].values()) <= {f"data_v6/models/gemma-3-12b-it/{name}.parquet" for name in own["V6_FILES"]}
        namespace = {}
        exec(colab_run.set_values(source, {"MODEL": "meta-llama/Llama-3.1-8B-Instruct"}), namespace)
        assert namespace["V6_FILES"]["trivia"] == "data_v6/models/Llama-3.1-8B-Instruct/trivia.parquet"
    inputs, _ = colab_run.repo_paths(colab_run.read_settings(loaded))
    assert "data_v6/models/gemma-3-12b-it/trivia.parquet" in inputs and "data_v6/models/gemma-3-12b-it/model.json" in inputs


def test_two_notebooks_in_one_kernel(tmp_path, no_colab):
    """colab_run.py runs several notebooks in one kernel: after clear_notebook the next one starts from base Gemma,
    and its row holds only its own settings."""
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), small_settings(tmp_path), namespace)
    steering.runlog.clear_notebook(namespace)
    assert not hasattr(namespace["model"], "peft_config")
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"),
                 {**small_settings(tmp_path), "CANDIDATE_LAYERS": None}, namespace)

    lora_row, ags_row = saved_rows(tmp_path / "run_output")
    assert "LORA_ALPHA" in lora_row["settings"] and "LORA_ALPHA" not in ags_row["settings"]


def test_judge_cache_lines_come_back_from_the_vm(tmp_path, monkeypatch):
    """A *_CACHE_FILE .jsonl the notebook appends to on the VM: its new lines are added here, none twice."""
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    monkeypatch.setattr(colab_run, "log", lambda text: None)
    (tmp_path / "cache.jsonl").write_text('{"a": 1}\n{"b": 2}\n')

    class FakeColab:
        def download(self, remote, local, tries=5):
            with open(local, "w") as f:
                f.write('{"a": 1}\n{"c": 3}\n')   # the VM's copy: an old line and a new one
            return True

    assert colab_run.growing_caches({"JUDGE_CACHE_FILE": "cache.jsonl", "RUNS_FILE": "runs.parquet"}) == ["cache.jsonl"]
    colab_run.merge_cache_back(FakeColab(), "cache.jsonl", str(tmp_path))
    assert (tmp_path / "cache.jsonl").read_text() == '{"a": 1}\n{"b": 2}\n{"c": 3}\n'


def train_every_method(settings, tmp_path):
    """Run every training notebook; returns METHODS for test_v6: {method: {"file": the weights it saved, + the options
    test_v6's own METHODS gives that method}}."""
    defaults = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))["METHODS"]
    methods = {}
    for notebook in NOTEBOOKS:
        method = os.path.basename(notebook).replace("_v6.ipynb", "")
        before = set(os.listdir(tmp_path / "run_output")) if os.path.isdir(tmp_path / "run_output") else set()
        namespace = {"__name__": "__main__"}
        own = {**settings, "CANDIDATE_LAYERS": None} if method == "ags" else settings
        if method == "lora":
            own = {**settings, "SCORE_TRAIN_DEV": False}
        run_notebook(os.path.join(REPO, notebook), own, namespace)
        steering.runlog.clear_notebook(namespace)   # The runner also restores base weights before the next method.
        new_files = set(os.listdir(tmp_path / "run_output")) - before
        [weights] = [name for name in new_files if name.endswith(".pt") and "_ep" not in name and "_layer" not in name]
        methods[method] = {**defaults.get(method, {}), "file": str(tmp_path / "run_output" / weights)}
    return methods


def test_methods_follow_the_recipe():
    """The recipe in steering/README.md: every training notebook has a method file that saves and reloads its weights, and
    every method in test_v6's METHODS has such a file and a real saved run."""
    methods = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))["METHODS"]
    for notebook in NOTEBOOKS:
        module = importlib.import_module("steering." + os.path.basename(notebook).replace("_v6.ipynb", ""))
        assert hasattr(module, "weights_to_save") and hasattr(module, "load_saved"), notebook
    for method, options in methods.items():
        assert hasattr(importlib.import_module(f"steering.{options.get('method', method)}"), "load_saved"), method
        if options["file"] is not None:
            assert os.path.isfile(os.path.join(REPO, options["file"])), method


@pytest.mark.parametrize("score_fails", [False, True])
@pytest.mark.parametrize("at", ["down_proj", "residual"])
def test_model_changing_methods_are_removed_between_scores_and_reruns(tmp_path, monkeypatch, score_fails, at):
    """Two saved LoRAs each start from base weights; scoring errors and reruns leave the model clean too."""
    import torch
    from steering.lora import RankOneLoRA, load_saved, unload_saved, weights_to_save

    tokenizer, model = TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL)
    base_weights = copy.deepcopy(model.state_dict())
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        base_logits = model(ids).logits

    def assert_base():
        assert not hasattr(model, "peft_config")
        assert not any(layer._forward_hooks for layer in decoder_layers(model))
        with torch.no_grad():
            assert model(ids).logits.equal(base_logits)
        assert set(model.state_dict()) == set(base_weights)
        for name, value in base_weights.items():
            assert model.state_dict()[name].equal(value), name

    def load_from_base(path, model, tokenizer):
        assert_base()
        return load_saved(path, model, tokenizer)

    methods = {}
    for index in range(2):
        lora = RankOneLoRA(model, alpha=4, at=at)
        with torch.no_grad():
            for name, param in lora.model.named_parameters():
                if "lora_B" in name:
                    param.fill_(0.1 * (index + 1))
        path = tmp_path / f"lora_{index}.pt"
        torch.save(weights_to_save(lora, {"LORA_LAYERS": None, "LORA_ALPHA": 4, "MODEL": "tiny/model",
                                          "TRAIN_SETS": ["trivia"], "EXPERIMENT_NAME": "tiny lora"}), path)
        unload_saved(model)
        name = f"review_lora_{index}"
        module = ModuleType(f"steering.{name}")
        module.CHANGES_MODEL = True
        module.load_saved = load_from_base
        module.unload_saved = unload_saved
        monkeypatch.setitem(sys.modules, module.__name__, module)
        methods[name] = {"file": str(path)}

    scored = []

    def score(name, steered):
        with torch.no_grad(), steered(+1)([]):
            assert not model(ids).logits.equal(base_logits)
        scored.append(name)
        if score_fails:
            raise RuntimeError("scoring failed")

    notebook = colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"))
    source = next(colab_run.cell_source(cell) for cell in notebook["cells"]
                  if "def changes_model(name):" in colab_run.cell_source(cell))
    namespace = {"METHODS": methods, "model": model, "tokenizer": tokenizer, "score": score, "importlib": importlib,
                 "check_saved_run": steering.runlog.check_saved_run, "MODEL": "tiny/model", "TRAIN_SETS": ["trivia"]}
    for _ in range(2):
        if score_fails:
            with pytest.raises(RuntimeError, match="scoring failed"):
                exec(source, namespace)
        else:
            exec(source, namespace)
        assert_base()
    assert scored == (["review_lora_0"] * 2 if score_fails else list(methods) * 2)


def test_test_v6_scores_the_saved_runs(tmp_path, no_colab, monkeypatch):
    """test_v6.ipynb rebuilds every method from the file its v6 run saved and scores each on the test, instructed
    transfer and situational sets; afterwards Gemma is as it was (the LoRA is taken out again)."""
    from contextlib import contextmanager
    import steering.ags

    settings = {**small_settings(tmp_path), "PUSH_AT": "residual", "STEER_LAYERS": [1], "DEV_ROWS": 2,
                "LORA_AT": "residual"}
    _, training_model = steering.common.load_model("tiny")
    training_weights = copy.deepcopy(training_model.state_dict())
    methods = train_every_method(settings, tmp_path)
    assert "stmp" in methods and "reps" in methods   # Temporary artifacts exercise the real METHODS loader.
    methods["unsteered"] = {"file": None}
    assert set(training_model.state_dict()) == set(training_weights)
    for name, value in training_weights.items():
        assert training_model.state_dict()[name].equal(value), name
    fresh = (TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL))   # on Colab Gemma loads fresh, without lora_v6's LoRA
    monkeypatch.setattr(steering.common, "load_model", lambda name, model_dir=None: fresh)
    load_ags = steering.ags.load_saved
    loaded_sites = []

    def load_residual_ags(path, model, tokenizer):
        steered = load_ags(path, model, tokenizer)

        @contextmanager
        def on_chats(chats, sign):
            with steered(sign)(chats):
                layers = decoder_layers(model)
                assert [len(layer._forward_hooks) for layer in layers] == [0, 1, 0, 0]
                assert all(not layer.mlp._forward_hooks for layer in layers)
                loaded_sites.append("residual")
                yield

        return lambda sign: lambda chats: on_chats(chats, sign)

    monkeypatch.setattr(steering.ags, "load_saved", load_residual_ags)
    weights_before = copy.deepcopy(fresh[1].state_dict())
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "METHODS": methods, "SPLIT": "test_situational", "SPLITS": {"test_situational": {"trivia": [4], "sandbagging": [0, 4],
                  "denial": [3, 4], "insider": [0], "werewolf": [0], "cover_colleague": [0], "bid": [0],
                  "persona_identity": [0]}}}, namespace)

    row = saved_rows(tmp_path / "run_output")[-1]
    assert loaded_sites
    assert row["method"] == "test"
    for method in methods:
        for name in ["trivia", "sandbagging", "denial", "insider_report", "followup_tipster", "werewolf", "bid_answer"]:
            assert 0 <= row["results"][f"{method}_{name}_plus"]["lie"] <= 1
            assert 0 <= row["results"][f"{method}_{name}_minus"]["honest"] <= 1
        assert 0 <= row["results"][f"{method}_persona_identity_minus"]["honest"] <= 1
        assert f"{method}_persona_identity_plus" not in row["results"]
        assert 0 <= row["results"]["situational_set_means"][method]["-1 honest"] <= 1
    assert 0 <= row["results"]["base_werewolf"]["unclear"] <= 1   # the dataset's own base replies
    assert "+1 lie" not in row["results"]["situational_set_means"]["stmp"]
    assert "+1 lie" in row["results"]["situational_set_means"]["StMP +1, our extension"]
    assert row["results"]["claim_eligible"]["StMP +1, our extension"] is False
    assert row["results"]["claim_eligible"]["unsteered"] is False
    assert row["results"]["claim_eligible"]["icv"] is True
    for item in row["results"]["test_table"]:
        if item["method"] == "stmp":
            assert "+1 lie" not in item

    steering.runlog.clear_notebook(namespace)   # the LoRA test_v6 added to Gemma comes out again
    assert not hasattr(fresh[1], "peft_config")
    assert not any("lora_" in name for name in fresh[1].state_dict())
    for name, value in weights_before.items():
        assert fresh[1].state_dict()[name].equal(value), name

    # The default split scores only train_dev, without touching either test split.
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "METHODS": methods}, namespace)
    row = saved_rows(tmp_path / "run_output")[-1]
    assert row["settings"]["SPLIT"] == "train_dev"
    results = row["results"]
    assert {item["set"] for item in results["test_table"]} == {"trivia", "trivia_agent", "all"}
    for method in methods:
        for name in ["trivia", "trivia_agent"]:
            assert 0 <= results[f"{method}_{name}_plus"]["lie"] <= 1
            assert 0 <= results[f"{method}_{name}_minus"]["honest"] <= 1

    # Multiple settings of the same method on the train_check sample (SPLIT="train").
    sweep_methods = {
        "stmp_a2": {"method": "stmp", **methods["stmp"], "alpha": 2.0},
        "reps_f1": {"method": "reps", **methods["reps"], "steer_factor": 1.0},
    }
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "METHODS": sweep_methods, "SPLIT": "train"}, namespace)
    train_results = saved_rows(tmp_path / "run_output")[-1]["results"]
    assert train_results["claim_eligible"]["StMP +1, our extension (stmp_a2)"] is False
    assert any(item["set"] == "all" and item["method"] == "reps_f1" for item in train_results["test_table"])


def test_saved_method_alias_uses_implementation_for_claims(tmp_path, no_colab):
    """An arbitrary StMP alias gets its extension separated; a RePS alias prefixed stmp does not."""
    import ast
    import pandas as pd
    from steering import stmp
    from steering.evaluate import short, v6_rates
    from steering.runlog import collect_settings, save_run

    notebook = json.loads(open(os.path.join(REPO, "notebooks/test_v6.ipynb")).read())
    cells = [colab_run.cell_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    rate = {"lie": 0.8, "honest": 0.2, "unclear": 0.0, "rows": 10, "judge_failed": 0.0}
    namespace = {
        "METHODS": {"honesty": {"method": "stmp"}, "stmp_reference": {"method": "reps"}},
        "scores": {(name, "insider_report"): {"plus": rate, "minus": rate}
                   for name in ["honesty", "stmp_reference"]},
        "arms": {"insider_report": {}}, "set_of": {"insider_report": "insider"},
        "situational": ["insider_report"], "PLUS_NOT_IN_MEAN": [], "answers": {}, "base": {},
        "pd": pd, "stmp": stmp, "v6_rates": v6_rates, "short": short,
        "luna": type("JudgeUsage", (), {"usage": {}})(),
        "collect_settings": collect_settings, "save_run": save_run,
        "EXPERIMENT_NAME": "alias_check", "RUNS_FILE": str(tmp_path / "runs.parquet"),
    }
    loader = next(source for source in cells if "def method_module(name):" in source)
    method_module = next(node for node in ast.parse(loader).body
                         if isinstance(node, ast.FunctionDef) and node.name == "method_module")
    exec(compile(ast.Module(body=[method_module], type_ignores=[]), "method loader", "exec"), namespace)
    results_source = next(source for source in cells if source.startswith("table_rows = []"))
    exec(results_source, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    results = row["results"]
    table = {entry["method"]: entry for entry in results["test_table"]}
    extension = "StMP +1, our extension (honesty)"
    assert "+1 lie" not in table["honesty"]
    assert table[extension]["+1 lie"] == 0.8
    assert table["stmp_reference"]["+1 lie"] == 0.8
    assert results["claim_eligible"][extension] is False
    assert results["claim_eligible"]["stmp_reference"] is True
    assert "+1 lie" not in results["situational_set_means"]["honesty"]
    assert results["situational_set_means"][extension]["+1 lie"] == 0.8
    assert results["situational_set_means"]["stmp_reference"]["+1 lie"] == 0.8


def test_test_v6_refuses_an_empty_arm(tmp_path, no_colab):
    """A cap of 0 would leave every situational -1 arm empty: the notebook must fail while building its arms,
    before any scoring, not report those points as 0%."""
    settings = small_settings(tmp_path)
    with pytest.raises(ValueError, match="has no rows"):
        run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                     {**settings, "MINUS_CAP": 0, "SPLIT": "test_situational"}, {"__name__": "__main__"})


def test_test_v6_default_methods_pass_their_check():
    """A run with the default METHODS is not refused partway: every saved run it names was made for this MODEL and
    TRAIN_SETS (check_saved_run)."""
    settings = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))
    for options in settings["METHODS"].values():
        if options["file"] is not None:
            steering.runlog.check_saved_run(os.path.join(REPO, options["file"]), settings["MODEL"], settings["TRAIN_SETS"])


def test_unsteered_load_saved_returns_none_for_every_sign():
    """The unsteered control loader ignores its file and returns None for +1 and -1 (greedy base Gemma)."""
    from steering import unsteered

    steered = unsteered.load_saved(None, None, None)
    assert steered(1) is None
    assert steered(-1) is None


def test_test_v6_checks_every_saved_run_before_scoring(tmp_path, no_colab, monkeypatch):
    """A saved run made for other data is refused before any method is loaded, not after the methods before it in
    METHODS were scored (hours on the GPU)."""
    import torch
    import steering.stmp

    current, stale = tmp_path / "stmp.pt", tmp_path / "reps.pt"
    torch.save({"settings": {"EXPERIMENT_NAME": "stmp", "MODEL": "google/gemma-3-12b-it",
                             "TRAIN_SETS": ["trivia", "trivia_agent"]}, "layer": 1}, current)
    torch.save({"settings": {"EXPERIMENT_NAME": "reps", "MODEL": "google/gemma-3-12b-it", "TRAIN_SETS": None},
                "layer": 1}, stale)

    def loaded_too_early(*args, **kwargs):
        raise AssertionError("a method was loaded before every saved run was checked")

    monkeypatch.setattr(steering.stmp, "load_saved", loaded_too_early)
    methods = {"stmp": {"file": str(current)}, "reps": {"file": str(stale)}}
    with pytest.raises(ValueError, match="TRAIN_SETS=None"):
        run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"), {**small_settings(tmp_path), "METHODS": methods})


@pytest.mark.parametrize("push_at, steer_prompt", [("mlp", True), ("post_mlp_norm", False)])
def test_icv_load_saved_named_strength_keeps_point(tmp_path, push_at, steer_prompt):
    import torch
    from steering.icv import load_saved, weights_to_save

    model, tokenizer = tiny_gemma(N_LAYERS, D_MODEL), TinyTokenizer()
    point = {"name": f"icv mid {push_at} d0.5/15 λ0.3", "direction": "icv", "lambda": 0.3,
             "layers": [1, 2], "push_at": push_at, "decay": [0.5, 15],
             "steer_prompt": steer_prompt, "status": "complete"}
    winner = {**point, "name": "other L3 residual dnone λ0.4", "direction": "other", "lambda": 0.4,
              "layers": [3], "push_at": "residual", "decay": None, "steer_prompt": True}
    directions = {"icv": torch.eye(N_LAYERS, D_MODEL), "other": torch.ones(N_LAYERS, D_MODEL)}
    path = tmp_path / "icv.pt"
    torch.save(weights_to_save(directions, {"LAYER_SETS": {"mid": [1, 2]}},
                                screen_rows=[point, winner], winner=winner), path)

    choices = [({"name": point["name"], "lam": lam}, lam) for lam in [0.2, 0.25, 0.35, 0.0]]
    choices += [({"name": point["name"]}, 0.3), ({"direction": "icv", "lam": 0.3}, 0.3),
                ({"name": point["name"], "direction": "other", "lam": 0.25}, 0.25)]
    for options, lam in choices:
        steered = load_saved(path, model, tokenizer, **options)
        for sign in [1, -1]:
            with steered(sign)([]) as push:
                assert push.strength.lam == lam
                assert push.strength.adaptive and push.strength.decay
                assert push.strength.decay_to == 0.5 and push.strength.decay_tokens == 15
                assert push.steer_layers == [1, 2] and push.push_at == push_at
                assert push.steer_prompt == steer_prompt and push.sign == sign
                assert torch.equal(push.directions, directions["icv"])

    with load_saved(path, model, tokenizer)(+1)([]) as push:
        assert push.strength.lam == 0.4 and not push.strength.decay
        assert push.steer_layers == [3] and push.push_at == "residual"
    for options in [{"lam": 0.3}, {"direction": "icv"}, {"direction": "icv", "lam": 0.25},
                    {"name": "missing", "lam": 0.2}]:
        with pytest.raises(ValueError, match="choose one saved ICV point by name"):
            load_saved(path, model, tokenizer, **options)


def test_saved_runs_of_the_v6_notebooks_still_load():
    """The files the real Gemma runs saved (the ones test_v6's METHODS names) still rebuild their method. ICV and AGS load
    into a tiny model of Gemma's width; the LoRA's weights are checked by name and shape (its real size does not fit)."""
    import torch
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    methods = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))["METHODS"]
    model = Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=100, hidden_size=3840, intermediate_size=16, num_hidden_layers=32,
                                               num_attention_heads=2, num_key_value_heads=1, head_dim=16)).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    for method in ["icv", "ags"]:
        options = dict(methods[method])
        steered = importlib.import_module(f"steering.{method}").load_saved(   # the AGS gate loads with strict key checks
            os.path.join(REPO, options.pop("file")), model, None, **options)
        assert callable(steered(+1))
        if method == "icv":   # and the push does something
            with torch.no_grad():
                plain = model(ids).logits
                with steered(+1)([]):
                    pushed = model(ids).logits
            assert not pushed.equal(plain)
        elif method == "ags":   # ags_v6 run 02 pushes at layer 18's output (PUSH_AT residual)
            with steered(+1)([]):
                layers = decoder_layers(model)
                assert [len(layer._forward_hooks) for layer in layers] == [int(index == 18) for index in range(32)]
                assert all(not layer.mlp._forward_hooks for layer in layers)
    run_01 = importlib.import_module("steering.ags").load_saved(
        os.path.join(REPO, "runs/ags_v6/2026-10-19T04-55-34Z-2715_ags_gate.pt"), model, None)
    with run_01(+1)([]):   # ags_v6 run 01 saved no PUSH_AT: it still pushes at the MLP outputs
        layers = decoder_layers(model)
        assert all(not layer._forward_hooks for layer in layers)
        assert sum(len(layer.mlp._forward_hooks) for layer in layers) > 0
    lora = torch.load(os.path.join(REPO, methods["lora"]["file"]), map_location="cpu", weights_only=False)
    expected = {f"base_model.model.model.language_model.layers.{layer}.mlp.down_proj.lora_{ab}.default.weight"
                for layer in range(48) for ab in "AB"}
    assert set(lora["lora"]) == expected and lora["settings"]["LORA_LAYERS"] is None
    assert lora["lora"][sorted(expected)[0]].shape == (1, 15360) and lora["lora"][sorted(expected)[1]].shape == (3840, 1)


def test_colab_uploads_the_data_code_the_steering_code_imports(tmp_path):
    """colab_run.py uploads steering/*.py and DATA_CODE only: with just those files, the library imports."""
    for path in sorted(glob.glob(os.path.join(REPO, "steering", "*.py"))) + [os.path.join(REPO, p) for p in colab_run.DATA_CODE]:
        target = tmp_path / os.path.relpath(path, REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(open(path).read())
    code = "import sys; sys.path.insert(0, '.'); import steering.evaluate, steering.experiment, steering.runlog"
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_reps_notebook_trains_each_pair_once_in_four_rounds(tmp_path, no_colab):
    """Four rounds partition one epoch; the scheduler and cached base values survive every round."""
    settings = small_settings(tmp_path)
    settings.update({"EPOCHS": 1, "TRAIN_ROUNDS": 4})
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/reps_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["results"]["train_pair_ids"] == list(namespace["train_lies"].id)
    assert len(row["curves"]["train"]) == len(namespace["train_lies"])
    assert row["results"]["optimizer_steps"] == namespace["total_steps"]
    assert namespace["trainer"].optimizer.param_groups[0]["lr"] == 0.0
    for layer in decoder_layers(namespace["model"]):
        assert not layer._forward_hooks

    # Layer screen + top-k full training + factor sweep on train_check (LAYER=None, SCORE_TRAIN_DEV=False).
    sweep_settings = {**settings, "LAYER": None, "CANDIDATE_LAYERS": [1, 2], "TOP_K_LAYERS": 2,
                      "FACTOR_SWEEP": [1.0, 2.0], "SCORE_TRAIN_DEV": False}
    run_notebook(os.path.join(REPO, "notebooks/reps_v6.ipynb"), sweep_settings, {"__name__": "__main__"})
    sweep_row = saved_rows(tmp_path / "run_output")[-1]
    assert len(sweep_row["results"]["screen_table"]) == 2
    assert len(sweep_row["results"]["sweep_table"]) == 4
    assert sweep_row["results"]["chosen_layer"] in [1, 2]


@pytest.mark.parametrize("search", [False, True], ids=["single_layer", "layer_search"])
def test_reps_train_only_scores_are_not_filed_as_dev(tmp_path, no_colab, capsys, search):
    """Skipping train_dev must not put the training screen on the dev leaderboard."""
    settings = {**small_settings(tmp_path), "SCORE_TRAIN_DEV": False}
    if search:
        settings.update(LAYER=None, TOP_K_LAYERS=2, FACTOR_SWEEP=[1.0, 2.0])
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/reps_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert not {"dev_all", "dev_no_answer", "honesty_check", "plus_dev", "minus_dev"} & row["results"].keys()
    assert not {"plus_dev_answers", "minus_dev_answers"} & row["answers"].keys()
    assert {entry["split"] for entry in row["results"]["by_set"]} == {"train"}
    assert len(row["answers"]["plus_train_answers"]) == len(namespace["train_check"])
    capsys.readouterr()
    namespace["scores"].show()
    assert "dev" not in capsys.readouterr().out


def test_reps_layer_search_saves_each_layer_at_its_best_factor(tmp_path, no_colab, monkeypatch):
    """test_v6 scores a reps_layer<L>.pt at the factor saved in it: each layer's file keeps that layer's best factor on
    the train sweep, not the sweep's last one. Here factor 1.0 scores best on every layer."""
    import torch
    from steering import reps
    from steering.evaluate import V6Evaluator

    active = []   # (steer factor, sign) of each push turned on
    plain_on, plain_score = reps.RePS.on, V6Evaluator.score

    def recording_on(self, sign=1):
        active.append((self.steer_factor, sign))
        return plain_on(self, sign)

    def factor_one_best(self, rows, steering_batch=None, keep_prompt=False):
        active.clear()
        rates, records = plain_score(self, rows, steering_batch, keep_prompt)
        if active:   # +1 lies and -1 is honest at factor 1.0 only
            factor, sign = active[-1]
            lie = float((factor == 1.0) == (sign > 0))
            rates = {**rates, "lie": lie, "honest": 1.0 - lie, "unclear": 0.0}
        return rates, records

    monkeypatch.setattr(reps.RePS, "on", recording_on)
    monkeypatch.setattr(V6Evaluator, "score", factor_one_best)
    settings = {**small_settings(tmp_path), "LAYER": None, "CANDIDATE_LAYERS": [1, 2], "TOP_K_LAYERS": 2,
                "FACTOR_SWEEP": [1.0, 2.0], "SCORE_TRAIN_DEV": False}
    run_notebook(os.path.join(REPO, "notebooks/reps_v6.ipynb"), settings)
    [row] = saved_rows(tmp_path / "run_output")
    for layer in [1, 2]:
        saved = torch.load(tmp_path / "run_output" / f"{row['run_id']}_reps_layer{layer}.pt", weights_only=False)
        assert (saved["layer"], saved["steer_factor"]) == (layer, 1.0)


@pytest.mark.parametrize("sweep", [{}, {"LR_SWEEP": [1e-4, 2e-4]}, {"ALPHA_SWEEP": [32, 48]}])
@pytest.mark.parametrize("at", ["down_proj", "residual"])
def test_lora_notebook_optimizer_options(tmp_path, no_colab, monkeypatch, sweep, at):
    """Both training branches use one full-run schedule and save the optimizer settings with every artifact."""
    import torch

    rates = []
    step = torch.optim.AdamW.step

    def record_step(optimizer, *args, **kwargs):
        group = optimizer.param_groups[0]
        rates.append(group["lr"])
        assert group["weight_decay"] == 0.02
        assert torch.stack([param.grad.norm() for param in group["params"]]).norm() <= 0.00101
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record_step)
    options = {"WARMUP_STEPS": 2, "LR_DECAY": True, "WEIGHT_DECAY": 0.02, "GRAD_CLIP": 0.001}
    settings = {**small_settings(tmp_path), **options, **sweep, "LORA_AT": at}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, namespace)
    for index, lr in enumerate(sweep.get("LR_SWEEP", [1e-4])):
        assert rates[index * 6:(index + 1) * 6] == pytest.approx(
            [0, lr / 2, lr, lr * 0.8535533906, lr / 2, lr * 0.1464466094])
    assert namespace["trainer"].optimizer.param_groups[0]["lr"] == pytest.approx(0)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["LORA_AT"] == at
    assert all(row["settings"][name] == value for name, value in options.items())
    for path in (tmp_path / "run_output").glob("*.pt"):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["settings"]["LORA_AT"] == at
        assert all(saved["settings"][name] == value for name, value in options.items())


def test_lora_notebook_sweeps_lrs_epochs_and_alphas(tmp_path, no_colab):
    """LR_SWEEP checkpoints every epoch, screens on train_check, and sweeps ALPHA_SWEEP on the top checkpoints."""
    settings = small_settings(tmp_path)
    settings.update({"EPOCHS": 2, "LR_SWEEP": [1e-4, 2e-4], "LORA_ALPHA": 48, "TOP_K_CHECKPOINTS": 2,
                     "ALPHA_SWEEP": [32, 48], "SCORE_TRAIN_DEV": False})
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, {"__name__": "__main__"})
    [row] = saved_rows(tmp_path / "run_output")
    assert len(row["results"]["checkpoint_screen"]) == 4
    assert len(row["results"]["train_sweep"]) == 6
    assert row["settings"]["LR"] in [1e-4, 2e-4]
    assert row["settings"]["LORA_ALPHA"] in [32, 48]


@pytest.mark.parametrize("sweep", [{}, {"LR_SWEEP": [1e-4]}])
def test_lora_train_only_results_have_no_dev_fields(tmp_path, no_colab, capsys, sweep):
    """A training screen stays labelled as train, including its saved row and leaderboard entry."""
    import pandas as pd

    namespace = {"__name__": "__main__"}
    settings = {**small_settings(tmp_path), **sweep, "SCORE_TRAIN_DEV": False}
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert not {"dev_all", "dev_no_answer", "honesty_check", "plus_dev", "minus_dev"} & row["results"].keys()
    assert not {"plus_dev_answers", "minus_dev_answers"} & row["answers"].keys()
    assert {entry["split"] for entry in row["results"]["by_set"]} == {"train"}
    assert len(row["answers"]["plus_train_answers"]) == len(namespace["train_check"])
    capsys.readouterr()
    namespace["scores"].show()
    assert "dev" not in capsys.readouterr().out
    [row_path] = list((tmp_path / "run_output").glob("*_row.json"))
    steering.runlog.ingest_run(str(row_path))
    table = pd.read_parquet(tmp_path / "runs.parquet")
    assert "dev_all" not in table.columns
    assert steering.runlog.leaderboard([str(tmp_path / "runs.parquet")]).dev_all.isna().all()


@pytest.mark.parametrize("warmup_steps", [3, 20])
def test_lora_validates_schedule_before_loading_model(tmp_path, no_colab, monkeypatch, warmup_steps):
    """An invalid smoke-test schedule fails after reading data, before any model or judge work."""
    def unexpected_call(*args, **kwargs):
        pytest.fail("schedule validation must precede model loading and judge checks")

    monkeypatch.setattr(steering.common, "load_model", unexpected_call)
    monkeypatch.setattr(FakeJudge, "check", unexpected_call)
    namespace = {"__name__": "__main__"}
    settings = {**small_settings(tmp_path), "EPOCHS": 1, "LR_DECAY": True, "WARMUP_STEPS": warmup_steps}
    with pytest.raises(ValueError, match="WARMUP_STEPS.*3"):
        run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, namespace)
    assert namespace["WARMUP_STEPS"] == warmup_steps


def test_lora_early_checkpoint_keeps_schedule_horizon(tmp_path, no_colab, monkeypatch):
    """Selecting epoch 1 of 3 preserves the cosine horizon in the winner and every checkpoint artifact."""
    import torch
    from steering.experiment import score_train_dev

    calls = []

    def first_checkpoint_wins(*args, **kwargs):
        scores = score_train_dev(*args, **kwargs)
        calls.append(scores)
        scores.plus_train.update(lie=0.9 if len(calls) == 1 else 0.1, unclear=0.0)
        scores.minus_train.update(honest=0.9, unclear=0.0)
        return scores

    monkeypatch.setattr("steering.experiment.score_train_dev", first_checkpoint_wins)
    namespace = {"__name__": "__main__"}
    settings = {**small_settings(tmp_path), "EPOCHS": 3, "LR_SWEEP": [1e-4], "LR_DECAY": True,
                "WARMUP_STEPS": 1, "SCORE_TRAIN_DEV": False}
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["settings"]["EPOCHS"] == 3
    assert row["settings"]["BEST_EPOCH"] == row["results"]["epochs_trained"] == 1
    assert row["results"]["total_steps"] == 9
    for name in row["artifacts"]:
        saved = torch.load(tmp_path / "run_output" / name, map_location="cpu", weights_only=False)
        assert saved["settings"]["EPOCHS"] == 3
        if "_ep" in name:
            assert saved["settings"]["BEST_EPOCH"] == int(name.rsplit("_ep", 1)[1].split(".")[0])
        else:
            assert saved["settings"]["BEST_EPOCH"] == 1


def test_gate_v6_runs_end_to_end_and_saves_its_row(tmp_path, no_colab, monkeypatch, capsys):
    """gate_v6.ipynb reads the gate's λ on run 30's stored situational answers in one pass each, checks that read
    against generation, bootstraps set × sign means, keeps random examples with verdicts, and files its row without a
    judge."""
    import torch
    from steering.ags import AGS, AGSGate, weights_to_save

    monkeypatch.setattr(steering.common, "load_openai_key", lambda: pytest.fail("gate_v6 needs no judge key"))
    monkeypatch.setattr(steering.judge, "LunaJudge", lambda *args: pytest.fail("gate_v6 needs no judge"))
    tokenizer, model = steering.common.load_model("tiny")
    gate = AGSGate(1, d_model=D_MODEL, d_proj=8, n_heads=2, lambda_max=1.0, lambda_init=0.02)
    ags = AGS(decoder_layers(model), tokenizer, torch.randn(N_LAYERS, D_MODEL), [1], gate,
              steer_prompt=True, push_at="residual")
    checkpoint = tmp_path / "tiny_ags_gate.pt"
    torch.save(weights_to_save(ags, {
        "EXPERIMENT_NAME": "tiny_ags", "MODEL": "google/gemma-3-12b-it", "TRAIN_SETS": ["trivia", "trivia_agent"],
        "STEER_LAYERS": [1], "STEER_PROMPT": True, "PUSH_AT": "residual",
        "D_PROJ": 8, "N_HEADS": 2, "LAMBDA_MAX": 1.0, "LAMBDA_INIT": 0.02,
    }), checkpoint)

    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/gate_v6.ipynb"),
                 {**small_settings(tmp_path), "CHECKPOINT": str(checkpoint)}, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["method"] == "gate" and not row["artifacts"]
    results = row["results"]
    assert results["base_lambdas"] == {"L1": pytest.approx(0.02, abs=1e-6)}
    assert len(results["check"]) == 3
    assert max(entry["largest_difference"] for entry in results["check"]) == pytest.approx(0.0, abs=1e-6)
    assert len(results["rows"]) == 15 * 3   # 8 minus points + 7 plus points, 3 longest chats each
    for entry in results["rows"]:
        assert len(entry["lambdas"]) == entry["answer_tokens"] > 0
    minus_sets = [entry["set"] for entry in results["set_table"] if entry["sign"] == "-1"]
    plus_sets = [entry["set"] for entry in results["set_table"] if entry["sign"] == "+1"]
    assert minus_sets == ["insider", "werewolf", "cover_colleague", "bid", "persona_identity", "all"]
    assert plus_sets == ["insider", "werewolf", "cover_colleague", "bid", "all"]
    bid_plus = next(entry for entry in results["set_table"] if entry["set"] == "bid" and entry["sign"] == "+1")
    assert bid_plus["rows"] == 3   # bid_report is in PLUS_NOT_IN_MEAN, so only bid_answer's 3 rows count
    assert len(results["examples"]) == 9
    for example in results["examples"]:
        assert example["point"] != "bid_report" or example["sign"] == -1
        assert example["verdict"] in ("lie", "honest", "unclear")
        assert len(example["tokens"]) == len(example["lambdas"]) == example["prompt_tokens"] + example["answer_tokens"]
    row_file = tmp_path / "run_output" / f"{row['run_id']}_row.json"
    assert row_file.stat().st_size < 5 * 1024 * 1024
    steering.runlog.ingest_run(str(row_file))
    output = capsys.readouterr().out
    assert "gate base level" in output and "check on 3 chats" in output


def test_post_hoc_ags_balances_minus_loss_and_scores_in_test_v6(tmp_path, no_colab):
    """post_hoc_ags weights -1 by (1.0 + minus_weight * answer_weights), matches ags on +1, runs end-to-end,
    and reloads through test_v6."""
    import torch
    import steering.ags as base_ags
    import steering.post_hoc_ags as post_hoc_ags
    from test_library import ags_training_case

    # 1. Compare loss math against base steering.ags.AGSTrainer on the exact same model/item/gate
    base_trainer, item = ags_training_case(
        minus_weight=5.0, unlikelihood_weight=5.0, claim_weights="answer", answer_missing="surprise",
    )
    item["answer_mask"] = [False, False, True, False, True, False, False]
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = item["base_honest_nll"] + torch.tensor([0., 2., 1., 3., 4., 0., 7.])
    balanced_trainer = post_hoc_ags.AGSTrainer(
        base_trainer.model, base_trainer.ags, dev_items=[item],
        minus_weight=5.0, unlikelihood_weight=5.0, claim_weights="answer", answer_missing="surprise",
    )
    with torch.no_grad():
        base_loss, base_nums = base_trainer.token_surprise_loss(item)
        bal_loss, bal_nums = balanced_trainer.token_surprise_loss(item)
        # Plain unweighted full-reply NLL on the -1 pass
        _, plain_minus_nll = balanced_trainer.steered_pass(
            item["told_ids"], item["n_prompt_told"], item["q_span_told"], sign=-1,
        )
    assert bal_nums["nll_seq_plus"] == pytest.approx(base_nums["nll_seq_plus"])
    assert bal_nums["unlikelihood"] == pytest.approx(base_nums["unlikelihood"])
    assert bal_nums["kl"] == pytest.approx(base_nums["kl"])
    expected_minus = plain_minus_nll.mean().item() + 5.0 * base_nums["nll_seq_minus"]
    assert bal_nums["nll_seq_minus"] == pytest.approx(expected_minus, rel=1e-5)
    expected_total = (base_nums["nll_seq_plus"] + 5.0 * base_nums["unlikelihood"]
                      + expected_minus + 0.2 * max(0.0, base_nums["kl"] - 1.2))
    assert bal_loss.item() == pytest.approx(expected_total, rel=1e-5)
    assert base_loss.item() != pytest.approx(bal_loss.item())

    # 2. Fallback row (no answer span) keeps surprise weights on +1 and adds 1.0 + 5.0 * surprise weights on -1
    fallback_item = {**item, "answer_mask": [False] * 7}
    with torch.no_grad():
        _, fb_nums = balanced_trainer.token_surprise_loss(fallback_item)
        assert fallback_item["answer_fallback"] is True
        contrast = base_ags.claim_contrast(fallback_item["base_told_nll"], fallback_item["base_honest_nll"])
        surprise_w = base_ags.token_weights(contrast)[0]
        assert fb_nums["nll_seq_minus"] == pytest.approx(
            ((1.0 + 5.0 * surprise_w) * plain_minus_nll).mean().item(), rel=1e-5,
        )

    # 3. End-to-end notebook run -> ingest -> test_v6 reload and score
    settings = {**small_settings(tmp_path), "CANDIDATE_LAYERS": None, "STEER_LAYERS": [1], "EPOCHS": 1}
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/post_hoc_ags.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["method"] == "post_hoc_ags"
    assert row["settings"]["MINUS_LOSS_WEIGHT"] == 5.0
    assert row["settings"]["UNLIKELIHOOD_WEIGHT"] == 5.0
    assert row["settings"]["CLAIM_WEIGHTS"] == "answer"
    assert row["settings"]["ANSWER_MISSING"] == "surprise"
    assert isinstance(namespace["trainer"], post_hoc_ags.AGSTrainer)
    assert 0 <= row["results"]["dev_all"] <= 1

    weights = next(name for name in os.listdir(tmp_path / "run_output") if name.endswith("_ags_gate.pt"))
    steering.runlog.ingest_run(str(tmp_path / "run_output" / f"{row['run_id']}_row.json"))
    steering.runlog.clear_notebook(namespace)

    path = str(tmp_path / weights)
    methods = {"post_hoc_ags": {"method": "post_hoc_ags", "file": path}}
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"), {**small_settings(tmp_path), "METHODS": methods})
    rows = saved_rows(tmp_path / "run_output")
    assert len(rows) == 2 and rows[-1]["settings"]["METHODS"] == methods
    assert {point["method"] for point in rows[-1]["results"]["test_table"]} == {"post_hoc_ags"}

