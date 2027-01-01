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

service:
	uv pip install --python .venv/bin/python -r requirements-service.txt
	$(PY) scripts/train_service.py
	docker compose up -d --build

load:
	$(PY) scripts/load_test.py --ports 8100

stop:
	docker compose down

test:
	.venv/bin/python -m pytest -q

.PHONY: setup data train results service load stop test
