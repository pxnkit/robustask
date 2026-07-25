#!/usr/bin/env bash
set -euo pipefail
python -m robustask.cli smoke --seed 13 --out artifacts/smoke
python -m robustask.cli inspect-run artifacts/smoke
