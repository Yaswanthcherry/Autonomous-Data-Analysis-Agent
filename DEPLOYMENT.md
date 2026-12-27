# Production Cloud Deployment Runbook (Day 23)

Repeatable container, database, secret-management, TLS, health-probe, and rollback guide for **Autonomous Data Analysis Agent**.

---

## 1. Service & Container Separation

The production stack ([docker-compose.prod.yml](docker-compose.prod.yml)) isolates six runtime services behind Nginx:

| Service | Image / Dockerfile | Role & Ports | Persistence |
| :--- | :--- | :--- | :--- |
| **`nginx`** | `nginx:alpine` + [nginx/nginx.conf](nginx/nginx.conf) | Reverse proxy (`80 -> frontend:3000`, `/api/ -> backend:8000`, `110M` upload cap) | Config bind mount |
| **`frontend`** | [frontend/Dockerfile](frontend/Dockerfile) | Next.js 14 standalone SSR app (`nextjs` non-root user, port `3000`) | Stateless (build-time `NEXT_PUBLIC_API_URL`) |
| **`backend`** | [backend/Dockerfile](backend/Dockerfile) | FastAPI API (`appuser` non-root user, `--workers 2`, port `8000`, `/docs` disabled in `production`) | `uploads_data`, `analyst_data`, `logs_data` |
| **`celery_worker`** | Reuses `backend` image | Async analysis worker (`--concurrency=2`, `acks_late`, `600s/660s` limits) | Shared `uploads_data`, `analyst_data`, `logs_data` |
| **`postgres`** | `postgres:15-alpine` | Primary async SQLAlchemy store (`pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`) | `postgres_data` |
| **`redis`** | `redis:7-alpine` | Cache (`RedisCache`), SSE pub/sub, and Celery broker/result backend | `redis_data` |

> **Frontend API URL Build Arg**: Next.js inlines `NEXT_PUBLIC_API_URL` during `docker build` (`builder` stage in `frontend/Dockerfile`). Pass `NEXT_PUBLIC_API_URL=/api/v1` when serving behind Nginx/same-origin TLS proxy, or your explicit external HTTPS API origin (`https://api.yourdomain.com`). Both `api.ts` and `useJobStream.ts` normalize trailing `/api/v1` cleanly.

---

## 2. SQLite MVP Fallback vs. PostgreSQL + Redis Profiles

| Deployment Mode | When to Use | Database & Cache Requirements |
| :--- | :--- | :--- |
| **Single-Instance MVP** (`--workers 1`) | Demo / low-traffic single host (`docker-compose.yml` or single Render/Cloud Run service) | SQLite fallback (`sqlite+aiosqlite:////app/data/analyst.db`) works when `/app/data` is a persistent disk. Cache degrades cleanly if `ENABLE_REDIS_CACHE=false`, though async `/analysis/{dataset_id}/start` and `/health/ready` expect Redis. |
| **Production Multi-Worker** (`docker-compose.prod.yml`) | Real user traffic (`--workers 2` API + concurrent `celery_worker`) | **PostgreSQL required** (prevents SQLite file-lock contention across processes). **Redis required** (Celery broker/results, readiness check, SSE pub/sub). |

> **Checkpointer Note**: `CHECKPOINTER_BACKEND` defaults to `memory` cleanly in `docker-compose.prod.yml`. Only set `CHECKPOINTER_BACKEND=postgres` + `CHECKPOINTER_POSTGRES_URI` after installing `langgraph-checkpoint-postgres` and `psycopg[binary]` in your production image.

---

## 3. Secrets & Environment Injection

- Both `.env.example` and `backend/.env.example` list all supported config keys without real secrets.
- `docker-compose.prod.yml` sets `required: false` on `env_file` entries so cloud platforms (ECS, Cloud Run, Kubernetes, Render, or VM host env/Secrets Manager) can inject environment variables directly without shipping `.env` files into images.
- **Production Startup Guard (`validate_production_config`)**: When `APP_ENV=production`, FastAPI refuses to boot if `SECRET_KEY` is missing, `"change-me"`, or `< 16` characters (`kSECRET_KEY` typo in local `backend/.env` must be corrected to `SECRET_KEY` with a strong random value in any deployed `.env`).
- **Required Production Secrets**: `SECRET_KEY` (>= 16 chars), `GROQ_API_KEY`, `DATABASE_URL` / `POSTGRES_PASSWORD`, `REDIS_URL`, `CORS_ORIGINS` (exact production origins, no `*` with credentials), and `NEXTAUTH_SECRET`.

---

## 4. TLS Termination & Reverse Proxy

- [nginx/nginx.conf](nginx/nginx.conf) listens on port `80` and forwards `X-Forwarded-Proto`, `X-Forwarded-For`, `X-Real-IP`, `Host`, and WebSocket `Upgrade` headers while adding `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy`.
- **Recommended Cloud TLS Pattern**: Terminate TLS (`443`) at your cloud Load Balancer / Cloudflare / ingress controller (or mount Certbot certs into Nginx with HTTPS `443 -> 80` redirect), and ensure `CORS_ORIGINS` and `NEXTAUTH_URL` use `https://`.

---

## 5. Pre-Deploy, Health Probes & Rollback

### Pre-Deploy Build & Config Validation
```bash
docker compose -f docker-compose.prod.yml config --quiet
docker compose -f docker-compose.prod.yml build --no-cache
```

### Live Readiness Verification
```bash
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml exec -T backend alembic upgrade head
curl -sf http://localhost/api/v1/observability/metrics >/dev/null
curl -sf http://localhost:8000/health        # {"status":"ok","version":"1.0.0"}
curl -sf http://localhost:8000/health/live   # {"status":"alive",...}
curl -sf http://localhost:8000/health/ready  # {"status":"ready","checks":{"database":"ok","redis":"ok"}} (HTTP 503 if degraded)
```

### Immutable SHA Rollback (from `.github/workflows/deploy.yml`)
Every merge to `main` pushes immutable `:<github.sha>` image tags alongside `:latest`:
```bash
cd /opt/ai-analyst
docker pull <DOCKER_USERNAME>/ai-analyst-backend:<GOOD_SHA>
docker pull <DOCKER_USERNAME>/ai-analyst-frontend:<GOOD_SHA>
docker tag <DOCKER_USERNAME>/ai-analyst-backend:<GOOD_SHA> <DOCKER_USERNAME>/ai-analyst-backend:latest
docker tag <DOCKER_USERNAME>/ai-analyst-frontend:<GOOD_SHA> <DOCKER_USERNAME>/ai-analyst-frontend:latest
docker-compose up -d --no-deps backend celery_worker frontend
# Only if a DB migration must be reverted:
# docker-compose exec -T backend alembic downgrade -1
```
