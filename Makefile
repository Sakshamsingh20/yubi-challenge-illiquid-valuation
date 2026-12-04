.PHONY: run test bench docker-build docker-run api

PYTHON ?= python
PYTHONPATH ?= src

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_valuation.cli run --seed 42 --n-bonds 2500

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest tests/ -v

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_valuation.cli bench --seed 42 --n-bonds 5000

api:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn yubi_valuation.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-valuation:latest .

docker-run:
	docker run --rm yubi-valuation:latest
