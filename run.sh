#!/usr/bin/env bash
# One-command launcher: sets up a Python environment, checks the data, starts the lessons.
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python prepare_data.py
exec .venv/bin/python server.py
