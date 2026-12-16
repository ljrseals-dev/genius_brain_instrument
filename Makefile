PY ?= python3
.PHONY: install test lint typecheck demo
install:
	$(PY) -m pip install -e ".[dev]"
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check src tests
typecheck:
	$(PY) -m mypy src
demo:
	PYTHONPATH=src $(PY) -m genius_brain demo --out out
