.PHONY: test check-release test-pipeline test-training lint format format-check demo

PYTHON ?= python
RUFF_PATHS := pipeline/src training/src retargeting/scripts demo/tools tests demo/serve.py

test: check-release test-pipeline test-training

check-release:
	$(PYTHON) tests/check_release_hygiene.py

test-pipeline:
	PYTHONPATH=pipeline/src $(PYTHON) -m pytest -p no:cacheprovider tests/pipeline -v

test-training:
	CUDA_VISIBLE_DEVICES= PYTHONPATH=training/src $(PYTHON) -m pytest -p no:cacheprovider tests/training -v

lint:
	ruff check $(RUFF_PATHS)

format:
	ruff format $(RUFF_PATHS)

format-check:
	ruff format --check $(RUFF_PATHS)

demo:
	$(PYTHON) demo/serve.py --port 8765
