PY   := ./venv/bin/python
PORT    ?= 8000
CONSOLE_PORT ?= 5173
HOST    ?= 127.0.0.1

.PHONY: help serve engine agent ui test bench migrate image lint security

help:
	@echo "make serve      THE service: api + workers     [PORT=8000]"
	@echo "make engine     extraction engine over http    [ENGINE_PORT=8600]"
	@echo "make agent      pull work from a host, drive the local engine"
	@echo "make ui         the management console [CONSOLE_PORT=5173]"
	@echo "make migrate    bring the schema to head        [A=up|status]"
	@echo "make image      build+push one image to ghcr   [IMG=promythium-slim]"
	@echo "make test       unit + invariant + store conformance"
	@echo "make security   the scans ci runs: sast, deps, secrets"
	@echo "make bench      retrieval quality, needs a workspace and a GPU"
	@echo ""
	@echo "Work is requested through the API, never from here:"
	@echo "  POST /api/{workspace}/requests   {capabilities: [...], content_ids: [...]}"
	@echo "Review happens through the admin UI/API, not a terminal."

serve:
	@HOST=$(HOST) PORT=$(PORT) $(PY) -m src.service

ENGINE_PORT ?= 8600

engine:
	@PORT=$(ENGINE_PORT) $(PY) -m promythium_engine.server

agent:
	@$(PY) -m src.agent

# Vite dev server, talks to the service directly.
ui:
	@cd console && VITE_PROMYTHIUM_API=http://$(HOST):$(PORT) npm run dev -- --port $(CONSOLE_PORT)

A ?= up

migrate:
	@$(PY) -m src.migrations $(A)

# Build and push one image from this working tree, tagged sha-<short> of HEAD,
# which is what `deploy` pins.
#
#     make image IMG=promythium
#     make image IMG=promythium-slim TAG=sha-abc1234
#
# Needs a token with write:packages (GHCR_TOKEN overrides); without it ghcr
# accepts the login and refuses the push with 403. IMG, not NAME: some hosts
# export NAME, and make takes the environment over an unset variable.
IMAGE_REPO ?= ghcr.io/fuscoantonio
TAG        ?= sha-$(shell git rev-parse --short=7 HEAD)
DOCKERFILE  = Dockerfile
BUILD_ARGS  = $(if $(filter promythium-slim,$(IMG)),--build-arg ENCODER=0,)
image:
	@test -n "$(IMG)" || { \
	  echo 'usage: make image IMG=<promythium|promythium-slim> [TAG=...]' >&2; \
	  exit 2; }
	@test -f "$(DOCKERFILE)" || { \
	  echo "no dockerfile at $(DOCKERFILE)" >&2; exit 2; }
	@tok="$(GHCR_TOKEN)"; \
	 if [ -z "$$tok" ]; then \
	   tok=$$(sed -n 's|^https://[^:]*:\([^@]*\)@github\.com.*|\1|p' \
	          ~/.git-credentials | head -1); \
	 fi; \
	 test -n "$$tok" || { echo "no token: pass GHCR_TOKEN=..." >&2; exit 1; }; \
	 printf '%s' "$$tok" | docker login ghcr.io -u fuscoantonio --password-stdin
	docker build --file $(DOCKERFILE) $(BUILD_ARGS) \
	  --tag $(IMAGE_REPO)/$(IMG):$(TAG) .
	docker push $(IMAGE_REPO)/$(IMG):$(TAG)
	@echo "pushed $(IMAGE_REPO)/$(IMG):$(TAG): deploy pins this tag"

test:
	@$(PY) tests/test_units.py
	@$(PY) tests/test_engine_integration.py
	@$(PY) tests/test_invariants.py
	@$(PY) tests/test_service.py
	@$(PY) tests/test_private_workspace.py
	@$(PY) tests/test_moment_traits.py
	@$(PY) tests/test_documents.py
	@$(PY) tests/test_serving.py
	@$(PY) tests/test_migrations.py
	@$(PY) tests/test_store_conformance.py

# The scans ci.yml runs, with the same pins (tests/test_invariants.py checks
# they match). Installed into .tools/, not the project venv. Every scan runs
# even if an earlier one fails.
#
# gitleaks scans history and the index (--staged), not the working tree: this
# checkout holds the live `.env` and `cookies.txt` by design, so a tree scan is
# always red.
PYFLAKES_VERSION  ?= 3.4.0
SEMGREP_VERSION   ?= 1.174.0
PIP_AUDIT_VERSION ?= 2.10.1
GITLEAKS_VERSION  ?= 8.30.1
GITLEAKS_SHA256   ?= 551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
TOOLS := .tools

# Ignored, neither can be reached from here: CVE-2026-137940 is in Pillow's
# ImageMath, CVE-2026-145808 in the server of `transformers serve`.
AUDIT_IGNORE := --ignore-vuln CVE-2026-137940 --ignore-vuln CVE-2026-145808


# Gated on undefined names alone: they import fine and fail only when the code
# runs. The tool is asserted present first, because a missing module on stderr
# would otherwise pass through the grep as a clean result.
lint: $(TOOLS)/bin/pyflakes
	@$(TOOLS)/bin/python -c "import pyflakes" \
	  || { echo "pyflakes did not install" >&2; exit 1; }
	@bad=$$($(TOOLS)/bin/python -m pyflakes src/ tests/ 2>&1 \
	          | grep "undefined name" || true); \
	 if [ -n "$$bad" ]; then printf '%s\n' "$$bad"; exit 1; fi; \
	 echo "  no undefined names"

security: $(TOOLS)/bin/semgrep $(TOOLS)/gitleaks
	@fail=0; \
	echo "== semgrep"; \
	$(TOOLS)/bin/semgrep scan --error --metrics=off --quiet \
	  --config p/python --config p/security-audit \
	  --config p/typescript --config p/react . || fail=1; \
	echo "== pip-audit"; \
	for layer in core postgres ingest storage encode imaging; do \
	  $(TOOLS)/bin/pip-audit -s osv --no-deps --disable-pip $(AUDIT_IGNORE) \
	    -r requirements/$$layer.txt || fail=1; \
	done; \
	$(TOOLS)/bin/pip-audit -s osv -r requirements/web.txt || fail=1; \
	echo "== npm audit"; \
	(cd console && npm audit --audit-level=high) || fail=1; \
	echo "== gitleaks"; \
	$(TOOLS)/gitleaks git . --redact --exit-code 1 || fail=1; \
	$(TOOLS)/gitleaks git . --staged --redact --exit-code 1 || fail=1; \
	test $$fail -eq 0 && echo "  clean" || { echo "  findings above"; exit 1; }

$(TOOLS)/bin/semgrep:
	@python3 -m venv $(TOOLS)
	@$(TOOLS)/bin/python -m pip -q install --upgrade pip
	@$(TOOLS)/bin/python -m pip -q install \
	  semgrep==$(SEMGREP_VERSION) pip-audit==$(PIP_AUDIT_VERSION) \
	  pyflakes==$(PYFLAKES_VERSION)

$(TOOLS)/bin/pyflakes: | $(TOOLS)/bin/semgrep
	@$(TOOLS)/bin/python -m pip -q install pyflakes==$(PYFLAKES_VERSION)

# Pinned by version and checksum: a release download can change under a tag.
$(TOOLS)/gitleaks:
	@mkdir -p $(TOOLS)
	@curl -fsSL -o $(TOOLS)/gitleaks.tar.gz \
	  "https://github.com/gitleaks/gitleaks/releases/download/v$(GITLEAKS_VERSION)/gitleaks_$(GITLEAKS_VERSION)_linux_x64.tar.gz"
	@echo "$(GITLEAKS_SHA256)  $(TOOLS)/gitleaks.tar.gz" | sha256sum -c -
	@tar -xzf $(TOOLS)/gitleaks.tar.gz -C $(TOOLS) gitleaks

bench:
	@$(PY) tests/bench_semantic.py
