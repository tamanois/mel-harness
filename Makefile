# mel-harness setup: Python deps, browser deps, and computer-use (Cua Driver) deps.
PY    := .venv/bin/python
PIP   := .venv/bin/pip
VENV  := .venv

.PHONY: venv install browser cua doctor setup test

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

setup: install browser cua   ## Install everything in one go

test:            ## Run the full unit suite (no network)
	$(PY) -m unittest discover -s tests -v