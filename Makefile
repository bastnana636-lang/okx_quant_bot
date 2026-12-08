.ONESHELL:
.PHONY: test run run_coverage report_coverage development-diff-cover uninstall build-ext install link-cli start stop status logs wait-ready

VENV_DIR := .venv
VENV_PY := $(VENV_DIR)/bin/python
PYTHON := $(shell if [ -x "$(VENV_PY)" ]; then echo "$(VENV_PY)"; else command -v python3; fi)

CONFIG ?= conf_okx_multi.yml
READY_TIMEOUT ?= 120

test:
	$(PYTHON) -m coverage run -m pytest \
		test/strategy_unit/ \
		test/hummingbot/connector/derivative/okx_perpetual/ \
		test/hummingbot/data_feed/candles_feed/okx_perpetual_candles/ \
		test/hummingbot/data_feed/candles_feed/test_candles_base.py \
		test/hummingbot/data_feed/candles_feed/test_candles_factory.py \
		test/hummingbot/strategy/test_strategy_v2_base.py \
		test/hummingbot/strategy_v2/executors/position_executor/ \
		test/hummingbot/strategy_v2/executors/test_executor_base.py \
		test/hummingbot/strategy_v2/executors/test_executor_orchestrator.py \
		test/hummingbot/strategy_v2/controllers/ \
		test/hummingbot/cli/

run_coverage: test
	$(PYTHON) -m coverage report
	$(PYTHON) -m coverage html

report_coverage:
	$(PYTHON) -m coverage report
	$(PYTHON) -m coverage html

development-diff-cover:
	$(PYTHON) -m coverage xml
	diff-cover --compare-branch=origin/development coverage.xml

uninstall:
	rm -rf $(VENV_DIR) build

build-ext:
	$(PYTHON) setup.py build_ext --inplace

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
	@$(VENV_PY) setup.py build_ext --inplace
	@echo "Done. Run: $(VENV_PY) -m hummingbot.cli.main --help  (or make link-cli && banot --help)"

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

run:
	$(PYTHON) ./bin/hummingbot_quickstart.py $(ARGS)

start:
	@set -eu; \
	if [ "$${SKIP_SETUP:-}" != 1 ]; then \
		$(PYTHON) scripts/ensure_setup.py; \
		eval "$$($(PYTHON) scripts/ensure_setup.py --shell-exports)"; \
	fi; \
	$(PYTHON) -m scripts.validate_mean_reversion --config "$(CONFIG)"; \
	$(PYTHON) -m hummingbot.cli.main start "$(CONFIG)" --v2-script --replace; \
	$(MAKE) wait-ready CONFIG="$(CONFIG)" READY_TIMEOUT="$(READY_TIMEOUT)"

wait-ready:
	@$(PYTHON) -m scripts.wait_for_bot_ready --config "$(CONFIG)" --timeout "$(READY_TIMEOUT)"

stop:
	@sh scripts/hbot_control.sh stop

status:
	@sh scripts/hbot_control.sh status

logs:
	$(PYTHON) -m hummingbot.cli.main logs -f
