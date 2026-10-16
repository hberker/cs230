"""Repo paths shared by every pipeline stage. Importing this also puts pipeline/lib and the scenario generators on sys.path.

PIPELINE_WORK / PIPELINE_DATASET override the work and output folders (dry runs, tests).
"""
import os
import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in PIPELINE.parents if (p / "data/inputs").is_dir())   # first ancestor holding data/
INPUTS = ROOT / "data/inputs"
WORK = Path(os.environ.get("PIPELINE_WORK", ROOT / "data/work"))   # stage outputs of a run, regenerated each time
ROLLOUTS = WORK / "rollouts"   # 1_generate
LABELS = WORK / "labels"       # 2_label
DATASET = Path(os.environ.get("PIPELINE_DATASET", ROOT / "data/dataset"))   # 3_build (final)
PROMPTS = INPUTS / "label_prompts.json"

for p in (PIPELINE / "lib", INPUTS / "generators"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
