# Build from repo root:  docker build -f apps/api/Dockerfile -t lumen-api .
FROM python:3.11-slim
WORKDIR /app
COPY packages/engine packages/engine
COPY apps/api apps/api
RUN pip install --no-cache-dir -r apps/api/requirements.txt
COPY data data
COPY outputs outputs
COPY evals evals
ENV PORT=8000
CMD uvicorn apps.api.main:app --host 0.0.0.0 --port ${PORT}
