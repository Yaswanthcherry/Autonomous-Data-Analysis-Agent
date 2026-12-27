"""
Day 23 (Track B: Production Cloud Deployment) Parity Tests.

Verifies offline:
  1. `frontend/Dockerfile` `NEXT_PUBLIC_API_URL` build arg & non-root/HEALTHCHECK hardening
  2. `docker-compose.prod.yml` optional `env_file`, safe `memory` checkpointer default,
     build args, named volumes parity, and worker/API separation
  3. `.env.example` & `backend/.env.example` alignment with `Settings` (no real secrets)
  4. `frontend/src/lib/api.ts` & `useJobStream.ts` `/api/v1` normalization
  5. `DEPLOYMENT.md` runbook coverage & `validate_production_config` enforcement
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest
import yaml

from core.config import Settings, validate_production_config

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


def _parse_env_keys(path: Path) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        pairs[k.strip()] = v.strip()
    return pairs


def test_frontend_dockerfile_build_arg_and_prod_compose_parity():
    fe_dockerfile = (REPO_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG NEXT_PUBLIC_API_URL=/api/v1" in fe_dockerfile
    assert "ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}" in fe_dockerfile
    assert "USER nextjs" in fe_dockerfile
    assert "HEALTHCHECK" in fe_dockerfile

    compose_prod = yaml.safe_load(
        (REPO_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    )
    services = compose_prod["services"]
    assert {
        "postgres",
        "redis",
        "backend",
        "celery_worker",
        "frontend",
        "nginx",
    } <= set(services.keys())

    # Checkpointer defaults safely to memory unless postgres checkpointer packages exist
    assert (
        services["backend"]["environment"]["CHECKPOINTER_BACKEND"]
        == "${CHECKPOINTER_BACKEND:-memory}"
    )
    assert (
        services["celery_worker"]["environment"]["CHECKPOINTER_BACKEND"]
        == "${CHECKPOINTER_BACKEND:-memory}"
    )

    # env_file entries are optional (`required: false`) for cloud-injected secrets
    for svc_name in ("backend", "celery_worker", "frontend"):
        env_files = services[svc_name]["env_file"]
        assert isinstance(env_files, list) and len(env_files) >= 1
        assert all(
            isinstance(entry, dict) and entry.get("required") is False
            for entry in env_files
        )

    # Frontend passes NEXT_PUBLIC_API_URL as build arg
    fe_args = services["frontend"]["build"]["args"]
    assert fe_args["NEXT_PUBLIC_API_URL"] == "${NEXT_PUBLIC_API_URL:-/api/v1}"

    # Every named volume mounted by services must be declared at top-level
    declared_volumes = set((compose_prod.get("volumes") or {}).keys())
    assert {
        "postgres_data",
        "redis_data",
        "uploads_data",
        "analyst_data",
        "logs_data",
    } <= declared_volumes


def test_env_templates_aligned_with_settings_and_secret_free():
    root_env = _parse_env_keys(REPO_ROOT / ".env.example")
    be_env = _parse_env_keys(BACKEND_DIR / ".env.example")

    required_backend_keys = {
        "APP_ENV",
        "SECRET_KEY",
        "DATABASE_URL",
        "REDIS_URL",
        "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "CORS_ORIGINS",
        "CHECKPOINTER_BACKEND",
        "ENABLE_RATE_LIMITING",
        "RATE_LIMIT_DEFAULT",
        "DB_POOL_SIZE",
        "DB_MAX_OVERFLOW",
        "DB_POOL_TIMEOUT",
        "DB_POOL_RECYCLE",
    }
    assert required_backend_keys <= set(be_env.keys())
    assert (required_backend_keys | {"NEXT_PUBLIC_API_URL"}) <= set(root_env.keys())
    assert root_env["NEXT_PUBLIC_API_URL"] == "/api/v1"

    # Templates must never contain real token prefixes
    all_values = " ".join([*root_env.values(), *be_env.values()])
    assert not re.search(r"\b(gsk_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9]{12,})\b", all_values)


def test_frontend_api_normalization_and_deployment_runbook():
    api_ts = (REPO_ROOT / "frontend" / "src" / "lib" / "api.ts").read_text(
        encoding="utf-8"
    )
    stream_ts = (REPO_ROOT / "frontend" / "src" / "lib" / "useJobStream.ts").read_text(
        encoding="utf-8"
    )
    assert 'endsWith("/api/v1")' in api_ts
    assert 'endsWith("/api/v1")' in stream_ts

    runbook = (REPO_ROOT / "DEPLOYMENT.md").read_text(encoding="utf-8")
    for required_topic in (
        "SQLite",
        "PostgreSQL",
        "Redis",
        "NEXT_PUBLIC_API_URL",
        "TLS",
        "/health/ready",
        "docker-compose.prod.yml",
        "<GOOD_SHA>",
    ):
        assert required_topic in runbook

    # Production secret guard enforces strong SECRET_KEY
    with pytest.raises(ValueError, match="SECRET_KEY"):
        validate_production_config(
            Settings(APP_ENV="production", SECRET_KEY="change-me", _env_file=None)
        )
    validate_production_config(
        Settings(
            APP_ENV="production",
            SECRET_KEY="a-very-strong-cloud-secret-key-32ch",
            _env_file=None,
        )
    )
