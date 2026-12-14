export PYTHONPATH := src

prepare:
	python -m retail_demand_forecasting.cli prepare
validate:
	python -m retail_demand_forecasting.cli validate
experiments:
	python -m retail_demand_forecasting.cli experiments
report:
	python -m retail_demand_forecasting.cli report
test:
	python -m compileall -q src app.py
	pytest -q
lint:
	ruff check src tests app.py
