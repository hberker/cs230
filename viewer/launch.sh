#!/bin/bash
# Quick launcher: ./viewer/launch.sh [path.parquet]  (works from any directory)
cd "$(dirname "$0")/.." && exec .venv/bin/python viewer/app.py "$@"
