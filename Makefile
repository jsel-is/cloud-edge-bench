.PHONY: install lint test api gui gui-dev gui-build agent deploy-agent deploy-local deploy-monitoring deploy-workloads experiment clean port-forward bootstrap cleanup format

PYTHON ?= python3.11
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -e ".[dev]"

lint:
	$(VENV)/bin/ruff check common graph_builder encoder api telemetry experiments storage chaos tests
	$(VENV)/bin/ruff format --check common graph_builder encoder api telemetry experiments storage chaos tests

format:
	$(VENV)/bin/ruff check --fix common graph_builder encoder api telemetry experiments storage chaos tests
	$(VENV)/bin/ruff format common graph_builder encoder api telemetry experiments storage chaos tests

test:
	$(VENV)/bin/pytest tests/ -v

api:
	CEB_API_PORT=$${CEB_API_PORT:-8081} $(PY) -m api.main

gui:
	$(PY) -m api.gui.app

gui-dev:
	cd frontend && npm run dev

gui-build:
	cd frontend && npm install && npm run build

agent:
	CEB_AGENT_PORT=$${CEB_AGENT_PORT:-9002} $(PY) -m external_agents.dqn.main

deploy-agent:
	bash scripts/deploy_agent.sh

bootstrap:
	bash scripts/bootstrap_cluster.sh

deploy-local:
	bash scripts/deploy-local.sh

deploy-monitoring:
	bash scripts/deploy_monitoring.sh

deploy-workloads:
	bash scripts/deploy_workloads.sh

port-forward:
	bash scripts/port-forward.sh

experiment:
	$(PY) scripts/run_experiment.py --list

cleanup:
	bash scripts/cleanup.sh

clean:
	rm -rf .venv __pycache__ .pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
