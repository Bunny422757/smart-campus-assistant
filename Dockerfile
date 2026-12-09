# syntax=docker/dockerfile:1
FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm --mount=type=secret,id=local_ca \
    if [ -f /run/secrets/local_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/local_ca; fi; npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS dependencies
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN python -m venv /opt/venv
COPY requirements-production.lock /tmp/requirements-production.lock
RUN --mount=type=cache,target=/root/.cache/pip --mount=type=secret,id=local_ca \
    if [ -f /run/secrets/local_ca ]; then \
      cat /etc/ssl/certs/ca-certificates.crt /run/secrets/local_ca > /tmp/sca-trust.pem; \
      export PIP_CERT=/tmp/sca-trust.pem; \
    fi; \
    python -m pip install --upgrade --require-hashes --only-binary=:all: -r /tmp/requirements-production.lock \
    && pip check && rm -f /tmp/sca-trust.pem

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS runtime
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    SCA_ENVIRONMENT=production SCA_AUTH_MODE=required SCA_DATA_FIRST=1 SCA_INDEX_MODE=legacy \
    SCA_FRONTEND_DIR=/opt/sca/frontend SCA_DATA_DIR=/opt/sca/corpus/data \
    SCA_PUBLIC_CORPUS_MANIFEST=/opt/sca/corpus/approval.json SCA_CAMPUS_INDEX=/var/lib/sca/campus.db \
    HF_HOME=/opt/sca/models SCA_BIND_HOST=0.0.0.0 PORT=7860 \
    SCA_MAX_REQUEST_BODY_BYTES=262144 SCA_PDF_MAX_TOTAL_CHARS=120000 \
    OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 CORS_ORIGINS=""
RUN /usr/local/bin/python -m pip --disable-pip-version-check uninstall -y packaging setuptools wheel pip \
    && groupadd --gid 10001 campus && useradd --uid 10001 --gid 10001 --no-create-home campus \
    && mkdir -p /opt/sca/models /var/lib/sca /opt/sca/corpus/data \
    && chown -R campus:campus /opt/sca/models /var/lib/sca /opt/sca/corpus
WORKDIR /opt/sca
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=frontend /build/dist /opt/sca/frontend
COPY backend backend
COPY utils utils
USER 10001:10001
RUN --mount=type=secret,id=local_ca,uid=10001 \
    if [ -f /run/secrets/local_ca ]; then \
      cat /etc/ssl/certs/ca-certificates.crt /run/secrets/local_ca > /tmp/sca-trust.pem; \
      export SSL_CERT_FILE=/tmp/sca-trust.pem REQUESTS_CA_BUNDLE=/tmp/sca-trust.pem; \
    fi; \
    HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download; from backend.campus.index import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION, allow_patterns=['*.json','*.txt','model.safetensors'])" \
    && rm -f /tmp/sca-trust.pem
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/api/ready',timeout=4).close()"
CMD ["python", "-m", "backend.serve"]

FROM runtime AS release
COPY --chown=10001:10001 deploy/corpus/ /opt/sca/corpus/
RUN SCA_BUILD_PUBLIC_INDEX=1 python -m backend.public_corpus
