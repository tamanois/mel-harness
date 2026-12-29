# mel-harness setup: Python deps, browser deps, and computer-use (Cua Driver) deps.
#
# Works on Linux, macOS and native Windows (GNU make, e.g. `winget install ezwinports.make`
# or Chocolatey's make). Every action that needs a shell lives in cli/setup.py, so the recipes
# below are single commands without shell syntax. Without make, call it directly:
#   py -3 cli/setup.py [--browsers] [--cua] [--webui] [--step NAME]
ifeq ($(OS),Windows_NT)
# cmd.exe, so the backslash interpreter path below is never mangled by an sh found on PATH.
SHELL    := cmd.exe
.SHELLFLAGS := /c
PY       := .venv\Scripts\python.exe
SYSPY    := py -3
else
PY       := .venv/bin/python
SYSPY    := python3
endif
SETUP    := $(SYSPY) cli/setup.py

.PHONY: venv install browser cua doctor setup test test-serial env webui web

venv:            ## Create the virtualenv (Python 3.10+)
	$(SETUP) --step venv

install:         ## Install Python dependencies (creates the virtualenv first)
	$(SETUP) --step venv --step install

browser:         ## Install the browser engines (web_fetch + browser_explore)
	$(SETUP) --step browsers

cua:             ## Install the Cua Driver for computer_use
	$(SETUP) --step cua

doctor:          ## Verify the desktop the computer agent will drive
	$(SETUP) --step doctor

env:             ## Create .env from the example when missing
	$(SETUP) --step env

webui:           ## Install and build the React SPA into webui/dist
	$(SETUP) --step webui

web: env         ## Run the web UI + API (builds the SPA if missing)
	$(SETUP) --step webui-if-missing
	$(PY) -m web.app

setup:           ## Install everything in one go
	$(SETUP) --browsers --cua --webui

test:            ## Run the full unit suite in parallel batches (no network)
	$(PY) scripts/run_tests.py

test-serial:     ## Run the full unit suite serially (plain unittest discover)
	$(PY) -m unittest discover -s tests -v
