# promythium: the service, its operator console and its migrations, in one image.
# No GPU; the only model is the CPU query encoder, because a `similar` query must
# be encoded by the model that wrote the stored vectors. ffmpeg and yt-dlp are
# here because the service fetches media.

# The operator console, built once; the service serves it at /console.
FROM node:24-alpine AS console
WORKDIR /src
COPY console/package.json console/package-lock.json* ./
RUN npm ci --ignore-scripts
COPY console/ ./
RUN npm run build

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# yt-dlp needs a JavaScript runtime for YouTube's player challenge, or
# members-only and recent videos fail with `The page needs to be reloaded`.
# deno because yt-dlp enables it by default when it is on PATH.
ARG DENO_VERSION=2.9.6
RUN DENO_VERSION="$DENO_VERSION" python -c "\
import io, os, stat, urllib.request, zipfile; \
v = os.environ['DENO_VERSION']; \
u = 'https://github.com/denoland/deno/releases/download/v%s/deno-x86_64-unknown-linux-gnu.zip' % v; \
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u, timeout=300).read())); \
z.extract('deno', '/usr/local/bin'); \
os.chmod('/usr/local/bin/deno', 0o755)" \
 && deno --version

# goose applies the migrations; the service runs it when it starts.
ARG GOOSE_VERSION=v3.28.0
ADD --chmod=0755 https://github.com/pressly/goose/releases/download/${GOOSE_VERSION}/goose_linux_x86_64 \
    /usr/local/bin/goose

# ENCODER=0 leaves the CPU torch layer out, for a host whose queries are
# encoded by a remote engine.
ARG ENCODER=1

COPY requirements/core.txt requirements/postgres.txt requirements/web.txt \
     requirements/ingest.txt requirements/storage.txt requirements/encode.txt \
     ./requirements/
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir \
      -r requirements/core.txt \
      -r requirements/postgres.txt \
      -r requirements/web.txt \
      -r requirements/ingest.txt \
      -r requirements/storage.txt \
 && if [ "$ENCODER" = "1" ]; then \
      python -m pip install --no-cache-dir -r requirements/encode.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu; \
    fi

COPY requirements/engine-package.txt ./requirements/
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && python -m pip install --no-cache-dir -r requirements/engine-package.txt \
 && apt-get purge -y git && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

COPY src/ ./src/
# `schema.SCHEMA` reads db/migrations at import, and goose applies them.
COPY db/ ./db/
COPY config.yaml ./
COPY --from=console /src/dist/ ./console/dist/

# A new named volume takes the owner of the directory it is mounted on; a host
# directory mounted here must be writable by uid 10001.
RUN useradd --system --uid 10001 --no-create-home app \
 && mkdir -p data scratch && chown app data scratch
USER app

EXPOSE 8000
ENV HOST=0.0.0.0 PORT=8000
CMD ["python", "-m", "src.service"]
