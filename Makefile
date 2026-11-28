# Makefile for Energy Forecasting System
# Usage: make <target>

.PHONY: help install install-dev test test-cov lint format type-check clean \
        download-data fetch-weather train evaluate serve retrain backtest \
        docker-build docker-up docker-down docker-logs \
        ci-check pre-commit docs

# Default target
help:
	@echo "Energy Forecasting System - Available Commands"
	@echo ""
	@echo "Setup:"
	@echo "  install        Install core dependencies"
	@echo "  install-dev    Install development dependencies"
	@echo ""
	@echo "Data:"
	@echo "  download-data  Download UCI Household Power Consumption dataset"
	@echo "  fetch-weather  Fetch weather data from Open-Meteo"
	@echo ""
	@echo "Training & Evaluation:"
	@echo "  train          Train all models"
	@echo "  evaluate       Evaluate models on test set"
	@echo "  backtest       Run walk-forward backtesting"
	@echo "  retrain        Retrain models with latest data"
	@echo ""
	@echo "Serving:"
	@echo "  serve          Start FastAPI server"
	@echo ""
	@echo "Testing & Quality:"
	@echo "  test           Run tests"
	@echo "  test-cov       Run tests with coverage"
	@echo "  lint           Run linting (ruff)"
	@echo "  format         Format code (black + isort)"
	@echo "  type-check     Run type checking (mypy)"
	@echo "  ci-check       Run all CI checks locally"
	@echo "  pre-commit     Install and run pre-commit hooks"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   Build all Docker images"
	@echo "  docker-up      Start all services with docker-compose"
	@echo "  docker-down    Stop all services"
	@echo "  docker-logs    View logs from all services"
	@echo ""
	@echo "Documentation:"
	@echo "  docs           Build documentation"
	@echo "  docs-serve     Serve documentation locally"
	@echo ""
	@echo "Maintenance:"
	@echo "  clean          Clean build artifacts and cache"

# Installation
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt -r requirements-dev.txt
	pre-commit install

# Data
download-data:
	python scripts/download_data.py --output-dir data/raw

fetch-weather:
	python scripts/fetch_weather.py --data-path data/raw/household_power_consumption.txt --output-dir data/external

# Training
train:
	python scripts/train.py --config configs/base.yaml --output-dir models/registry

train-ensemble:
	python scripts/train.py --config configs/base.yaml --output-dir models/registry --ensemble --backtest

# Evaluation
evaluate:
	python scripts/evaluate.py --model-dir models/registry --output-dir reports/evaluation --plots

evaluate-intervals:
	python scripts/evaluate.py --model-dir models/registry --output-dir reports/evaluation --intervals --plots

backtest:
	python scripts/backtest.py --model-dir models/registry --output-dir reports/backtest --plots

# Retraining
retrain:
	python scripts/retrain.py --force

retrain-check:
	python scripts/retrain.py --check-only

retrain-models:
	python scripts/retrain.py --force --models $(MODELS)

# Serving
serve:
	python scripts/serve.py --model-dir models/registry --host 0.0.0.0 --port 8000

serve-reload:
	python scripts/serve.py --model-dir models/registry --host 0.0.0.0 --port 8000 --reload

# Testing
test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=energy_forecasting --cov-report=html --cov-report=term-missing

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

# Code Quality
lint:
	ruff check src/ scripts/

format:
	ruff check --fix src/ scripts/
	black src/ scripts/
	isort src/ scripts/

type-check:
	mypy src/

pre-commit:
	pre-commit run --all-files

ci-check: lint type-check test

# Documentation
docs:
	mkdocs build

docs-serve:
	mkdocs serve

# Docker
docker-build:
	docker build -f docker/Dockerfile.serve -t energy-forecasting-api .
	docker build -f docker/Dockerfile.train -t energy-forecasting-trainer .

docker-build-all:
	docker build -f docker/Dockerfile.serve -t energy-forecasting-api .
	docker build -f docker/Dockerfile.train -t energy-forecasting-trainer .
	docker build -f docker/Dockerfile -t energy-forecasting-base .

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-up-monitoring:
	docker-compose -f docker/docker-compose.yml -f docker/docker-compose.monitoring.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-down-monitoring:
	docker-compose -f docker/docker-compose.yml -f docker/docker-compose.monitoring.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f

docker-logs-api:
	docker-compose -f docker/docker-compose.yml logs -f api

docker-ps:
	docker-compose -f docker/docker-compose.yml ps

# Cleanup
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type f -name ".coverage" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "dist" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "build" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage coverage.xml

clean-data:
	rm -rf data/processed/* data/external/weather_cache/*

clean-models:
	rm -rf models/registry/* models/checkpoints/*

clean-reports:
	rm -rf reports/*

clean-docker:
	docker-compose -f docker/docker-compose.yml down -v --remove-orphans
	docker system prune -f

clean-all: clean clean-data clean-models clean-reports

# Quick start
quickstart: install-dev download-data fetch-weather train evaluate

# All-in-one
all: clean install-dev download-data fetch-weather train evaluate backtest