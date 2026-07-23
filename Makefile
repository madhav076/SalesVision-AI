# SalesVision AI Platform Makefile

.PHONY: help install train run-api run-app test lint format docker-build docker-run clean

help:
	@echo "Available commands:"
	@echo "  make install       Install dependencies"
	@echo "  make train         Run end-to-end ML pipeline (train.py)"
	@echo "  make run-api       Run FastAPI REST microservice"
	@echo "  make run-app       Run Streamlit web dashboard"
	@echo "  make test          Run pytest suite"
	@echo "  make lint          Run flake8 and mypy code quality checks"
	@echo "  make format        Run black and isort formatters"
	@echo "  make docker-build  Build Docker containers"
	@echo "  make docker-run    Launch Docker containers with docker-compose"
	@echo "  make clean         Remove build artifacts and temporary files"

install:
	pip install -r requirements.txt

train:
	python train.py

run-api:
	uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

run-app:
	streamlit run app/Home.py

test:
	python -m pytest tests/ -v

lint:
	flake8 src/ api/ app/ tests/ --max-line-length=120 || true
	mypy src/ api/ || true

format:
	black src/ api/ app/ tests/ || true
	isort src/ api/ app/ tests/ || true

docker-build:
	docker-compose -f deployment/docker-compose.yml build

docker-run:
	docker-compose -f deployment/docker-compose.yml up -d

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
