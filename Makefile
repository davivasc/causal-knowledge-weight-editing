.PHONY: env test lint baselines figures mock pilot llm

RUN = PYTHONPATH=src uv run

# Credentials: copy .env.example to .env (git-ignored) and put the key there. make passes
# it to the paid targets through the environment; it is never written anywhere else.
-include .env
export ANTHROPIC_API_KEY

env:
	uv sync

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

# No network, no cost: scenarios, trained targets, baselines B0-B8, sanity checks.
baselines:
	$(RUN) python scripts/run_baselines.py
	$(RUN) python scripts/report_baselines.py

figures:
	$(RUN) python scripts/make_figures.py

# Whole LLM pipeline with the free MockEditor: no network, no cost.
mock:
	rm -rf logs/mock
	$(RUN) python scripts/run_llm.py --block pilot --mock sign_flip
	$(RUN) python scripts/run_llm.py --block main --mock sign_flip
	$(RUN) python scripts/run_llm.py --block other_condition --mock sign_flip
	$(RUN) python scripts/run_llm.py --block manipulation --mock sign_flip
	$(RUN) python scripts/run_llm.py --block controls --mock sign_flip
	$(RUN) python scripts/run_llm.py --block s1 --mock sign_flip
	$(RUN) python scripts/run_llm.py --block s3 --mock sign_flip
	$(RUN) python scripts/run_llm.py --block ladder --mock sign_flip
	$(RUN) python scripts/analyze_llm.py --mock
	$(RUN) python scripts/make_figures.py --mock

# The only targets that spend money. They refuse to run unless the call and dollar
# ceilings in config.yaml are set (approved budget), and stop at the ceilings.
# They call the Anthropic API through LLMEditor, so they also refuse while editor.model
# is not a Claude model. The logged runs (editor.model: gemini-4-argon) were NOT made
# with these targets but through scripts/harness_step.py; see README.
pilot:
	$(RUN) python scripts/run_llm.py --block pilot
	$(RUN) python scripts/analyze_llm.py

# make llm BLOCK=main | other_condition | manipulation | s1 | controls | s3 | ladder
llm:
	$(RUN) python scripts/run_llm.py --block $(BLOCK)
	$(RUN) python scripts/analyze_llm.py
