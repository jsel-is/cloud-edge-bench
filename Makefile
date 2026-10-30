.PHONY: install lint test api gui gui-dev gui-build agent agent-reset agent-day agent-day-bg agent-12h agent-12h-bg train-mind-offline deploy-agent deploy-local deploy-monitoring deploy-workloads experiment clean port-forward bootstrap cleanup format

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

memoir:
	CEB_MEMOIR_PORT=$${CEB_MEMOIR_PORT:-9005} $(PY) -m papers.memoir.main

memoir-eval:
	$(PY) -m papers.memoir.eval_runner --episodes $${EPISODES:-200} --steps $${STEPS:-40} --llm-every $${LLM_EVERY:-10}

agent-reset:
	bash scripts/reset_agent.sh

agent-day:
	bash scripts/run_agent_day.sh

agent-day-bg:
	bash scripts/run_agent_day.sh --detach

agent-12h:
	bash scripts/run_agent_12h.sh

agent-12h-bg:
	bash scripts/run_agent_12h.sh --detach

train-mind-offline:
	bash scripts/train_mind_offline.sh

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
