# ────────────────────────────────────────────────────────────────────────────
#  TradeME  –  Developer Makefile
#  Usage: make <target>
# ────────────────────────────────────────────────────────────────────────────

.PHONY: help init up down logs build collect export train executor pipeline shell \
        reset-db clean lint

DOCKER = docker compose

help:
	@echo ""
	@echo "  TradeME — Common Commands"
	@echo "  ─────────────────────────────────────────────────"
	@echo "  make init        Create data directories & set permissions"
	@echo "  make up          Start all services (detached)"
	@echo "  make down        Stop all services"
	@echo "  make build       Rebuild Docker images"
	@echo "  make logs        Tail executor + pipeline logs"
	@echo "  make collect     Run data collection (one-shot)"
	@echo "  make export      Export DB features to CSV"
	@echo "  make train       Train LightGBM models"
	@echo "  make executor    Start executor in foreground"
	@echo "  make pipeline    Run full pipeline (collect+export+train)"
	@echo "  make shell       Shell into executor container"
	@echo "  make reset-db    Drop and recreate database schema"
	@echo "  make clean       Remove volumes and containers"
	@echo ""

init:
	@echo "  Creating data directories and setting permissions ..."
	mkdir -p logs exports models broker_data reports
	chmod -R 777 logs exports models broker_data reports
	@echo "  ✅ Directories ready."

up: init
	$(DOCKER) up -d

down:
	$(DOCKER) down

build:
	$(DOCKER) build

logs:
	$(DOCKER) logs -f executor pipeline

collect:
	$(DOCKER) run --rm executor python main.py collect

export:
	$(DOCKER) run --rm executor python main.py export

train:
	$(DOCKER) run --rm executor python main.py train

executor:
	$(DOCKER) run --rm -p 8080:8080 executor python main.py executor

pipeline:
	$(DOCKER) run --rm executor python main.py pipeline

shell:
	$(DOCKER) exec executor /bin/bash

reset-db:
	$(DOCKER) run --rm executor python scripts/reset_db.py --confirm

lint:
	python -m py_compile config.py main.py \
	    adapters/mq.py adapters/database.py adapters/broker.py \
	    model/engine.py model/training.py \
	    services/executor.py services/pipeline.py services/health.py \
	    data/collector.py data/export.py && echo "  ✅  No syntax errors"

clean:
	$(DOCKER) down -v --remove-orphans
	rm -rf __pycache__ */__pycache__ logs/ cache/ exports/ broker_data/
