.PHONY: install dev test lint migrate seed docker-up docker-down ingest

install:
	pip install -r requirements.txt

dev:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8001

migrate:
	alembic -c migrations/alembic.ini upgrade head

migrate-new:
	alembic -c migrations/alembic.ini revision --autogenerate -m "$(MSG)"

seed:
	python scripts/seed_sample_data.py

ingest:
	python scripts/ingest_policies.py --dir ./sample_data/pdfs

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=app --cov-report=term-missing

lint:
	ruff check app/ tests/ scripts/
	mypy app/ --ignore-missing-imports

docker-up:
	docker-compose -f docker/docker-compose.yml up --build -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f api

setup: install migrate seed
	@echo "✓ Healthcare Payer RAG ready. Run: make dev"
