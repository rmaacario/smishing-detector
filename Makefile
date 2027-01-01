PY = PYTHONPATH=. .venv/bin/python -W ignore

setup:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -r requirements.txt

data:
	$(PY) scripts/download.py

train:
	uv pip install --python .venv/bin/python -r requirements-train.txt
	$(PY) scripts/xlmr.py
	$(PY) scripts/xlmr.py --spanish 600

results:
	$(PY) scripts/audit.py
	$(PY) scripts/baseline.py
	$(PY) scripts/evaluate.py
	$(PY) scripts/broaden.py
	$(PY) scripts/report.py
	$(PY) scripts/chart.py

test:
	.venv/bin/python -m pytest -q

.PHONY: setup data train results test
