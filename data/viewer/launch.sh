#!/bin/bash
# Quick launcher: ./data/viewer/launch.sh [path.parquet]  (works from any directory)
cd "$(dirname "$0")/../.." && exec .venv/bin/python data/viewer/app.py "$@"
