.ONESHELL:
.PHONY: test run_coverage report_coverage uninstall install link-cli start stop status logs wait-ready validate doctor

VENV_DIR := .venv
VENV_PY := $(VENV_DIR)/bin/python
PYTHON := $(shell if [ -x "$(VENV_PY)" ]; then echo "$(VENV_PY)"; else command -v python3; fi)

CONFIG ?= conf_okx_multi.yml
READY_TIMEOUT ?= 120

test:
	$(PYTHON) -m coverage run -m pytest test/banot/ test/strategy_unit/

run_coverage: test
	$(PYTHON) -m coverage report
	$(PYTHON) -m coverage html

report_coverage:
	$(PYTHON) -m coverage report
	$(PYTHON) -m coverage html

uninstall:
	rm -rf $(VENV_DIR) build

install:
	@mkdir -p logs
	@if command -v uv >/dev/null 2>&1; then \
		uv venv $(VENV_DIR) --python 3.12; \
		uv pip install --python $(VENV_PY) -r setup/requirements.txt; \
	else \
		python3 -m venv $(VENV_DIR); \
		$(VENV_PY) -m pip install --upgrade pip; \
		$(VENV_PY) -m pip install -r setup/requirements.txt; \
	fi
	@echo "Done (pure Python, 0 Cython). Run: $(VENV_PY) -m banot.cli.main --help  (or make link-cli && banot --help)"

install-prod:
	@mkdir -p logs
	@if command -v uv >/dev/null 2>&1; then \
		uv venv $(VENV_DIR) --python 3.12 || uv venv $(VENV_DIR); \
		uv pip install --python $(VENV_PY) --no-cache -r setup/requirements-prod.txt; \
	else \
		python3 -m venv $(VENV_DIR); \
		$(VENV_PY) -m pip install --no-cache-dir --upgrade pip; \
		$(VENV_PY) -m pip install --no-cache-dir -r setup/requirements-prod.txt; \
	fi
	@echo "Done (minimal runtime dependencies only)."

link-cli:
	@src="$(CURDIR)/bin/hbot-host"; dir="$${HBOT_BIN:-}"; \
	if [ -z "$$dir" ]; then \
		for d in /usr/local/bin "$$HOME/.local/bin"; do \
			if [ -w "$$d" ] || { [ ! -e "$$d" ] && mkdir -p "$$d" 2>/dev/null; }; then dir="$$d"; break; fi; \
		done; \
	fi; \
	if [ -z "$$dir" ]; then \
		echo "No writable bin dir found (tried /usr/local/bin, ~/.local/bin)."; \
		echo "Set HBOT_BIN to a writable dir on your PATH and retry, e.g.  make link-cli HBOT_BIN=\$$HOME/.local/bin"; \
		exit 1; \
	fi; \
	mkdir -p "$$dir"; ln -sf "$$src" "$$dir/banot"; ln -sf "$$src" "$$dir/hbot"; \
	echo "Linked $$dir/banot and $$dir/hbot -> bin/hbot-host"; \
	case ":$$PATH:" in *":$$dir:"*) ;; *) echo "NOTE: add $$dir to your PATH to run 'banot'." ;; esac

validate:
	$(PYTHON) -m scripts.validate_mean_reversion --config "$(CONFIG)"

doctor:
	$(PYTHON) -m banot.cli.main doctor --config "$(CONFIG)"

start:
	@set -eu; \
	if [ "$${SKIP_SETUP:-}" != 1 ]; then \
		$(PYTHON) scripts/ensure_setup.py; \
		eval "$$($(PYTHON) scripts/ensure_setup.py --shell-exports)"; \
	fi; \
	$(PYTHON) -m scripts.validate_mean_reversion --config "$(CONFIG)"; \
	$(PYTHON) -m banot.cli.main start "$(CONFIG)" --replace; \
	$(MAKE) wait-ready CONFIG="$(CONFIG)" READY_TIMEOUT="$(READY_TIMEOUT)"

wait-ready:
	@$(PYTHON) -m scripts.wait_for_bot_ready --config "$(CONFIG)" --timeout "$(READY_TIMEOUT)"

stop:
	@sh scripts/hbot_control.sh stop

status:
	@sh scripts/hbot_control.sh status

logs:
	$(PYTHON) -m banot.cli.main logs -f
