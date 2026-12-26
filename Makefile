# mel-harness setup: Python deps, browser deps, and computer-use (Cua Driver) deps.
PY    := .venv/bin/python
PIP   := .venv/bin/pip
VENV  := .venv

.PHONY: venv install browser cua doctor setup test test-serial env webui web

venv:            ## Create the virtualenv (Python 3.10+)
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

install: venv    ## Install Python dependencies
	$(PIP) install -r requirements.txt

browser:         ## Install the browser engines (web_fetch + browser_explore)
	$(PY) -m playwright install chromium
	npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing

cua:             ## Install the Cua Driver for computer_use
	/bin/bash -c "$$(curl -fsSL https://cua.ai/driver/install.sh)"
	cua-driver permissions grant

doctor:          ## Verify the desktop the computer agent will drive
	cua-driver doctor
	cua-driver call list_apps

env:             ## Create .env from the example when missing
	@test -f .env || cp .env.example .env
	@echo "env ready (.env)"

webui:           ## Install and build the React SPA into webui/dist
	npm --prefix webui install
	npm --prefix webui run build

web: env         ## Run the web UI + API (builds the SPA if missing)
	@test -d webui/dist || $(MAKE) webui
	$(PY) -m web.app

setup: install browser cua webui env   ## Install everything in one go

test:            ## Run the full unit suite in parallel batches (no network)
	$(PY) scripts/run_tests.py

test-serial:     ## Run the full unit suite serially (plain unittest discover)
	$(PY) -m unittest discover -s tests -v