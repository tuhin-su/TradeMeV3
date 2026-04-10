# ────────────────────────────────────────────────────────────────────────────
#  TradeME  –  Multi-stage Production Dockerfile
#
#  Stage 1 (builder) : install Python deps into a virtual-env
#  Stage 2 (runtime) : copy only the venv + app code → minimal final image
# ────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libpq-dev git curl libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

# Create isolated venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python deps first (layer cache friendly)
COPY requirements.txt .
RUN pip install --upgrade pip wheel && \
    pip install --no-cache-dir -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Security: run as non-root
RUN groupadd -r trader && useradd -r -g trader -d /app -s /sbin/nologin trader

# Runtime system deps only
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 curl libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

# Copy venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Copy application code
COPY --chown=trader:trader . .

# Create required runtime directories
RUN mkdir -p logs exports models broker_data cache \
    && chmod 777 logs exports models broker_data cache \
    && chown -R trader:trader /app

USER trader

# Health check: hits our HTTP health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Default: start the executor in replay mode
# Override CMD in docker-compose per service
CMD ["python", "main.py", "executor"]
