.PHONY: all pre-commit ty docs-api docs-build unit-test unit-test-junit unit-test-cov-html unit-test-cov-xml unit-test-cov-combine diff-cover unit-test-diff-cover

CMD:=uv run -m
PYMODULE:=pyrit
TESTS:=tests
UNIT_TESTS:=tests/unit
# Number of pytest-xdist workers for the unit tests. Override from the environment, for example
# PYTEST_WORKERS=2 on machines with little memory.
PYTEST_WORKERS?=4
# unit-test-junit, which CI runs, prints a test's name and every thread's stack after it runs for 10 minutes, long
# before CI stops the job. The test keeps running: when a worker is ended, xdist's loadfile runs the hung test again
# on a new one.
REPORT_HUNG_TESTS:=-o faulthandler_timeout=600
# Extra pytest options for unit-test-junit.
PYTEST_ARGS?=
INTEGRATION_TESTS:=tests/integration
PARTNER_INTEGRATION_TESTS:=tests/partner_integration
END_TO_END_TESTS:=tests/end_to_end
JUNIT_XML?=junit/test-results.xml
DIFF_COVER_BASE?=origin/main

all: pre-commit

pre-commit:
	$(CMD) isort --multi-line 3 --recursive $(PYMODULE) $(TESTS)
	pre-commit run --all-files

ty:
	uv run --frozen --extra all --link-mode=copy -m ty check $(PYMODULE) $(UNIT_TESTS)

# Build strict HTML with link checks and the RSS feed after API generation.
docs-build: docs-api
	cd doc && uv run jupyter-book build --html --strict --check-links
	uv run python -m build_scripts.generate_rss

# Regenerate only the API reference pages (without building the full site)
docs-api:
	uv run python -m build_scripts.pydoc2json pyrit --submodules -o doc/_api/pyrit_all.json
	uv run python -m build_scripts.gen_api_md

# Because of import time, "auto" seemed to actually go slower than just using 4 processes
unit-test:
	$(CMD) pytest -n $(PYTEST_WORKERS) --dist=loadfile $(UNIT_TESTS)

unit-test-junit:
	$(CMD) pytest -n $(PYTEST_WORKERS) --dist=loadfile $(UNIT_TESTS) --junitxml=$(JUNIT_XML) --durations=25 $(REPORT_HUNG_TESTS) $(PYTEST_ARGS)

unit-test-cov-html:
	$(CMD) pytest -n $(PYTEST_WORKERS) --dist=loadfile --cov=$(PYMODULE) --cov-fail-under=78 $(UNIT_TESTS) --cov-report html

unit-test-cov-xml:
	$(CMD) pytest -n $(PYTEST_WORKERS) --dist=loadfile --cov=$(PYMODULE) --cov-fail-under=78 $(UNIT_TESTS) --cov-report xml --cov-report term --junitxml=$(JUNIT_XML) --durations=25

# Combine the .coverage.* files of several runs into coverage.xml.
unit-test-cov-combine:
	$(CMD) coverage combine
	$(CMD) coverage xml
	$(CMD) coverage report --fail-under=78

diff-cover:
	$(CMD) pytest -n $(PYTEST_WORKERS) --dist=loadfile --cov=$(PYMODULE) --cov-fail-under=78 $(UNIT_TESTS) --cov-report xml
	uv run python -m diff_cover.diff_cover_tool coverage.xml --compare-branch="$(DIFF_COVER_BASE)" --diff-range-notation=.. --fail-under=90

unit-test-diff-cover:
	uv run python -m diff_cover.diff_cover_tool coverage.xml --compare-branch="$(DIFF_COVER_BASE)" --diff-range-notation=.. --fail-under=90

integration-test:
	$(CMD) pytest $(INTEGRATION_TESTS) --cov=$(PYMODULE) --cov-report xml --junitxml=$(JUNIT_XML) --doctest-modules

end-to-end-test:
	$(CMD) pytest $(END_TO_END_TESTS) -v --junitxml=$(JUNIT_XML)

partner-integration-test: JUNIT_XML=junit/test-results-partner.xml
partner-integration-test:
	$(CMD) pytest $(PARTNER_INTEGRATION_TESTS) -v --junitxml=$(JUNIT_XML)

#clean:
#	git clean -Xdf # Delete all files in .gitignore
