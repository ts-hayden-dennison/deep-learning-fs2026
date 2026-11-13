#!/user/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -f .venv/pyvenv.cfg ]]; then
	echo "Beep Boop setting up your virtual enviroment.."
	python3 -m venv .venv
fi

.venv/bin/python -m pip install -r requirements.txt
echo "Beep Boop activate with: source .venv/bin/activate"
