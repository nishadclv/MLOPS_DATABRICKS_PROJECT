PYTHON := python

.PHONY: test lint clean

## Run unit tests
test:
	$(PYTHON) -m pytest -q mlops_databricks_project/tests

## Install dependencies
install:
	$(PYTHON) -m pip install --upgrade pip && pip install -r mlops_databricks_project/requirements.txt

## Remove compiled files
clean:
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete