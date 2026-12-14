#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11 or newer is required"'
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m xaubot demo
if command -v open >/dev/null 2>&1; then
  open outputs/demo/report.html
else
  echo "Open outputs/demo/report.html in a browser."
fi
