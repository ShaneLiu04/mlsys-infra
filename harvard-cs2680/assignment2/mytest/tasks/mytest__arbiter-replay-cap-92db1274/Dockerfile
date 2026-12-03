FROM python:3.11-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -q numpy pydantic pyyaml jsonschema fastapi httpx pytest
ENV PYTHONDONTWRITEBYTECODE=1
COPY src.tar.gz /tmp/src.tar.gz
RUN mkdir -p /app && tar -xzf /tmp/src.tar.gz -C /app && rm /tmp/src.tar.gz && cd /app \
    && git init -q && git add -A && git -c user.email=task@local -c user.name=task commit -qm "base 819157c5"
WORKDIR /app
