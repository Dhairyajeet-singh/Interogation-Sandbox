# ---------------------------------------------------------------
# Interogation-Sandbox — Dockerfile
#
# Multi-stage build:
#   1. frontend — builds the Vite + React UI (npm)
#   2. backend  — runs the FastAPI app (Api.py) on port 8000
#
# Build:
#   docker build -t interrogation-sandbox .
#
# Run:
#   docker run -p 8000:8000 interrogation-sandbox
#
# Then open http://localhost:8000
#
# The DeepSeek API key is optional. Pass it at run time if you want
# the generator / judge to use the model; otherwise the app falls back
# to a deterministic offline path:
#
#   docker run -e DEEPSEEK_API_KEY=sk-... -p 8000:8000 interrogation-sandbox
#
# Notes:
#   * One process, one worker, no reload (see README "Running").
#   * Binds to 0.0.0.0 so the container is reachable from outside
#     (Api.py's __main__ hard-codes 127.0.0.1, so we override it here).
# ---------------------------------------------------------------

# ================= Stage 1: frontend build =================
FROM node:22-alpine AS frontend

WORKDIR /app/frontend

# Copy the frontend source
COPY frontend/ ./

# Normalize file names that are case-sensitive on Linux (npm / Vite
# conventions). On Windows these are: Package.json, Index.html,
# Vite.config — rename them so the build works the same everywhere.
RUN if [ -f Package.json ] && [ ! -f package.json ]; then mv Package.json package.json; fi
RUN if [ -f Index.html ] && [ ! -f index.html ]; then mv Index.html index.html; fi
RUN if [ -f Vite.config ] && [ ! -f vite.config.js ]; then mv Vite.config vite.config.js; fi

# Install dependencies first for better layer caching
RUN npm ci

# Build the UI
RUN npm run build

# ================= Stage 2: python backend =================
FROM python:3.11-slim AS backend

WORKDIR /app

# System packages needed to compile some Python wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .

# CPU-only PyTorch keeps the image much smaller. To use a GPU, remove
# the --index-url flag (and install a CUDA-enabled torch instead).
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Application code
COPY . .

# Frontend build output produced in stage 1
COPY --from=frontend /app/frontend/dist ./frontend/dist

# Port the FastAPI backend listens on
EXPOSE 8000

# DeepSeek API key — optional; offline mode when unset/empty
ENV DEEPSEEK_API_KEY=""

# One process, one worker, no reload; bind to all interfaces
CMD ["uvicorn", "Api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "info"]
