#!/usr/bin/env bash
set -euo pipefail
python -m robustask.cli evaluate --config configs/toylogic.yaml --out artifacts/toylogic
python -m robustask.cli evaluate --config configs/booksafe.yaml --out artifacts/booksafe
