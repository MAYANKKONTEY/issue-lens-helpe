# IssueLens developer shortcuts. Run `make help` to list targets.
PYTHON ?= python
IMAGE  ?= issuelens
PORT   ?= 8501

.PHONY: help install dev test lint format run docker-build docker-run

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | sed -e 's/:.*## /\t/'

install:  ## Install runtime dependencies
	$(PYTHON) -m pip install -r requirements.txt

dev:  ## Install runtime + dev dependencies (pytest, ruff, fpdf2)
	$(PYTHON) -m pip install -r requirements-dev.txt

test:  ## Run the test suite
	$(PYTHON) -m pytest -q

lint:  ## Lint with ruff
	ruff check .

format:  ## Auto-fix safe lint issues
	ruff check . --fix

run:  ## Run the app locally on $(PORT)
	streamlit run app.py --server.port=$(PORT)

docker-build:  ## Build the Docker image
	docker build -t $(IMAGE) .

docker-run:  ## Run the image (uses .env for secrets if present)
	docker run --rm -p $(PORT):8501 $(if $(wildcard .env),--env-file .env,) $(IMAGE)
