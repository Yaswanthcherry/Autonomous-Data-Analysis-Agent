# AI Data Analyst Agent - Production Ready Autonomous System

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/fastapi-0.139-green.svg)](https://fastapi.tiangolo.com/)
[![Next.js 14](https://img.shields.io/badge/next.js-14-black.svg)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

## 🎯 Overview

A **production-ready autonomous AI data analyst agent** that automatically analyzes datasets through a 13-stage intelligent pipeline. Upload any dataset (CSV/Excel/JSON) and get:

- 📊 Automatic dataset profiling and quality assessment
- 🧹 Intelligent data cleaning and preprocessing
- 🔍 Exploratory data analysis with statistical insights
- 📈 Interactive visualizations (10+ chart types)
- 🤖 Automated ML model training and comparison
- 💡 AI-powered business insights and recommendations
- 📄 Professional PDF reports with executive summary
- 💬 Interactive chat for follow-up questions

## ✨ Key Features

### Autonomous Intelligence
- **PlannerAgent**: Detects dataset type, target column, and problem type automatically
- **No Manual Configuration**: System determines optimal analysis strategy
- **Intelligent Recommendations**: Feature engineering, preprocessing, ML algorithms

### Complete Analysis Pipeline
```
Upload Dataset → Plan → Profile → Clean → Detect Anomalies → EDA → 
Visualizations → Train Models → Compare → Generate Insights → PDF Report → Chat
```

### Production Ready
- ✅ Type-safe agent architecture (Pydantic)
- ✅ Comprehensive error handling and retry logic
- ✅ Structured logging with job tracking
- ✅ Database persistence (SQLite/PostgreSQL)
- ✅ JWT authentication & security
- ✅ Rate limiting and input validation
- ✅ Celery background tasks
- ✅ Docker containerization
- ✅ Scalable deployment ready

### Supported Task Types
- 🎯 **Classification** (binary & multi-class)
- 📉 **Regression** (continuous prediction)
- 📍 **Clustering** (unsupervised learning)
- 📅 **Time-Series** (temporal analysis)

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- Docker & Docker Compose (optional, for production)

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/analyst-agent.git
cd analyst-agent

# Backend setup
cd backend
pip install -r requirements.txt

# Frontend setup
cd ../frontend
npm install
```

### Running Locally

```bash
# Terminal 1: Backend
cd backend
python -m uvicorn main:app --reload

# Terminal 2: Frontend
cd frontend
npm run dev
```

Visit: `http://localhost:3000`

### Docker Deployment

```bash
# Production setup
docker-compose -f docker-compose.prod.yml up -d

# Monitor services
docker-compose logs -f backend
```

## 📊 Architecture

### 8 Intelligent Agents
Each agent has a single responsibility with typed I/O:

| Agent | Responsibility | Input | Output |
|-------|---|---|---|
| **PlannerAgent** | Task detection & strategy | Dataset | task_type, target, steps |
| **ProfilerAgent** | Data quality metrics | DataFrame | shape, nulls, statistics |
| **CleanerAgent** | Data preprocessing | DataFrame | cleaned_df, actions_log |
| **EDAAgent** | Statistical analysis | DataFrame | correlations, skewness |
| **VisualizationAgent** | Chart generation | DataFrame | Plotly JSON charts |
| **MLAgent** | Model training | DataFrame | trained_models, metrics |
| **InsightAgent** | AI-powered insights | analysis_results | findings, recommendations |
| **ReportAgent** | PDF generation | analysis_results | PDF file |

### Multi-Agent Coordination & Message Contract (Day 14 — Track B)

LangGraph parallel branches (`ProfilerAgent`, `EDAAgent`, `AnomalyDetector`, `InsightAgent`) communicate via strict Pydantic v2 `AgentMessageEnvelope` records (`extra="forbid"`) defined in `backend/app/orchestration/contracts.py` and verified by `CoordinationLedger` + `resolve_conflicts()` (`backend/app/orchestration/conflict_resolver.py`):

| Field | Type / Constraint | Purpose |
|---|---|---|
| `agent_name` | `str` (non-empty) | Producing agent or service branch |
| `task_id` | `str` (non-empty) | Per-branch task identifier |
| `status` | `"ok" \| "partial" \| "failed" \| "abstained"` | Per-task outcome status |
| `result` | `dict[str, Any]` (no DataFrames) | Structured JSON-safe output payload |
| `evidence` | `list[Any]` (lightweight refs only) | `dataset_id`, `dataset_version`, row/null/metric keys |
| `errors` | `list[Any]` | Bounded retry/failure diagnostics |
| `confidence` | `float` in `[0.0, 1.0]` | Self-reported confidence (downgraded on conflicts) |
| `correlation_id` | `str` (non-empty) | Turn-level correlation trace ID |
| `timestamp_ms` | `float` (`>= 0.0`) | UTC epoch timestamp in milliseconds |

#### Partial-Failure & Conflict Coordination Matrix

| Scenario | `coordination_status` | Behavior |
|---|---|---|
| All parallel branches emit valid, consistent envelopes | `complete` | Full `final_report` synthesized across profiling, EDA, anomaly detection, and insights |
| One or more branches fail after bounded retries (e.g. `EDAAgent` dtype error) | `degraded_partial` | Healthy branch outputs (`profile`, `anomalies`, `insights`) are preserved; unavailable analyses are explicitly listed in `final_report` |
| Cross-agent contradiction (`dataset_version` drift, row/null mismatch, or LLM claim vs. deterministic metrics) | `conflict_flagged` | Deterministic metrics override ungrounded LLM claims, confidence is downgraded, and `conflicts_detected` + `review_warnings` are surfaced |
| Malformed envelope, out-of-range confidence, DataFrame leakage, or `dataset_id`/`session_id` mismatch | `conflict_flagged` | Quarantined into `contract_violations` without mutating shared workflow state |
| Risky/mutating request (`drop_columns`, `overwrite_dataset`, `train_ml_models`, `export_sensitive_data`) | HITL `pending_approval` | Preserves Day 12 `interrupt()` / `Command(resume=...)` gate and `_v1`/`_v2` versioned copies |

### Model Context Protocol (MCP) Server & Client (Day 15 — Track B)

The backend exposes a stdio MCP server (`backend/app/mcp/analytics_mcp_server.py`) and async client (`backend/app/mcp/analytics_mcp_client.py`) built on `mcp>=1.2.0` (`MCPServer` on `mcp 2.x` with `FastMCP` fallback for `1.x`):

| MCP Tool | Annotations | Backend Module Wrapped | HITL / Safety Boundary |
|---|---|---|---|
| `profile_dataset` | `readOnlyHint=True`, `destructiveHint=False`, `idempotentHint=True` | `ProfilerAgent` / `DataProfiler` | Strict `dataset_id` regex + `authorized_dataset_ids` ACL; returns sanitized schema/stats only (no raw DataFrames or credentials) |
| `run_eda` | `readOnlyHint=True`, `destructiveHint=False`, `idempotentHint=True` | `EDAAgent` / `EDAService` | Read-only task/target/correlation/skewness metadata scoped to `dataset_id` & `dataset_version` |
| `detect_anomalies` | `readOnlyHint=True`, `destructiveHint=False`, `idempotentHint=True` | `AnomalyDetector` | Read-only IQR, Z-score, and Isolation Forest counts/indices |
| `propose_cleaning_plan` | `readOnlyHint=True`, `destructiveHint=False`, `idempotentHint=True` | `detect_risky_operation` + `DatasetContextManager` | Strictly non-mutating dry-run; flags risky/destructive ops with `requires_human_approval=True` for Day 12 HITL `interrupt()` / `Command(resume=...)` and never modifies `_v1`/`_v2` files |

- **Stdio & Namespace Isolation**: `backend/app/mcp/__init__.py` guards `sys.path` so `backend/app/mcp` never shadows PyPI `mcp`, and `analytics_mcp_server.py` routes all `loguru` logs and tool stdout strictly to `sys.stderr` so `stdout` carries clean JSON-RPC frames only.

### Tech Stack

**Backend**
- FastAPI (REST API)
- SQLAlchemy (ORM)
- Pydantic (type validation)
- Celery (background tasks)
- OpenAI GPT-4o (AI insights)

**Frontend**
- Next.js 14 (React framework)
- TypeScript (type safety)
- Tailwind CSS (styling)
- React Query (data fetching)
- Plotly (visualizations)

**Data Science**
- Pandas (data manipulation)
- NumPy (numerical computing)
- Scikit-learn (ML algorithms)
- XGBoost & LightGBM (boosting)
- Plotly (interactive charts)

**Infrastructure**
- PostgreSQL (production database)
- Redis (caching & sessions)
- Docker & Docker Compose
- Nginx (reverse proxy)

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| [QUICKSTART.md](QUICKSTART.md) | Get running in 5 minutes |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | Detailed implementation status |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Technical design & patterns |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Production deployment guide |

## 🔄 Analysis Pipeline

### Stage Details

```
1. PLANNING (5%)
   └─ Autonomous detection: task type, target column, problem classification

2. PROFILING (10%)
   └─ Shape, memory usage, data types, null counts, unique values

3. CLEANING (18%)
   └─ Null handling, duplicate removal, datetime parsing, normalization

4. ANOMALY DETECTION (26%)
   └─ Isolation Forest detection, outlier flagging, statistical analysis

5. EXPLORATORY DATA ANALYSIS (34%)
   └─ Correlations, distributions, skewness, cardinality analysis

6. VISUALIZATIONS (44%)
   └─ Histograms, boxplots, heatmaps, scatter matrices, bar charts

7. INITIAL INSIGHTS (54%)
   └─ AI findings without model results

8. MODEL TRAINING (70%)
   └─ Logistic Regression, Random Forest, XGBoost, LightGBM

9. MODEL COMPARISON (78%)
   └─ Metric evaluation, model selection, feature importance

10. FINAL INSIGHTS (84%)
    └─ Business insights with model results, recommendations

11. FEATURE RECOMMENDATIONS (88%)
    └─ Feature engineering suggestions, data improvements

12. PDF EXPORT (96%)
    └─ Comprehensive professional report generation

13. COMPLETE (100%)
    └─ Ready for interactive chat and follow-up questions
```

## 🔐 Security

- **Authentication**: JWT with refresh tokens
- **Passwords**: bcrypt hashing (12 rounds)
- **Database**: SQL injection prevention via SQLAlchemy
- **File Upload**: Validation & size limits
- **CORS**: Configurable allowed origins
- **HTTPS**: Production-ready TLS/SSL

## 📊 API Examples

### Upload and Analyze

```bash
# Login
curl -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"password"}'

# Upload dataset
curl -X POST http://localhost:8000/api/v1/datasets/upload \
  -H "Authorization: Bearer TOKEN" \
  -F "file=@data.csv"

# Start analysis
curl -X POST http://localhost:8000/api/v1/analysis/{dataset_id}/analyze \
  -H "Authorization: Bearer TOKEN"

# Check status
curl http://localhost:8000/api/v1/analysis/{job_id} \
  -H "Authorization: Bearer TOKEN"

# Get results
curl http://localhost:8000/api/v1/analysis/{job_id}/results \
  -H "Authorization: Bearer TOKEN"

# Download PDF
curl http://localhost:8000/api/v1/analysis/{job_id}/report \
  -H "Authorization: Bearer TOKEN" > report.pdf
```

## 🧪 Testing

```bash
# Backend tests
cd backend
pytest -v

# Linting
flake8 . --max-line-length=100
black . --check

# Frontend tests
cd frontend
npm test

# Type checking
tsc --noEmit
```

## 📈 Performance

### Benchmarks
- Small datasets (< 10K rows): ~30 seconds
- Medium datasets (10K-100K rows): ~2-5 minutes
- Large datasets (100K+ rows): ~10-30 minutes

### Optimization Tips
1. Use PostgreSQL for production (not SQLite)
2. Enable Redis caching for frequent analyses
3. Scale Celery workers for concurrent jobs
4. Use GPU acceleration for ML training (optional)

## 🛡️ Day 16 — Structured Outputs & Reliable LLM Responses

Strict Pydantic v2 output validation, bounded repair retries, and grounded deterministic fallbacks across analytical synthesis and API responses:

### Strict Schema (`backend/app/schemas/analytics_output.py`)
- **`GroundedMetric`** (`extra="forbid"`): `metric_name`, finite `value: float | int | str`, `source_agent` (`profiler | eda | anomaly | cleaner`), optional `column`.
- **`StructuredAnalyticsResponse`** (`extra="forbid"`): `dataset_id`, normalized `dataset_version` (`0` ↔ `"v0"`), `coordination_status` (`complete | degraded_partial | conflict_flagged`), `summary`, `grounded_metrics`, `key_findings`, `risk_warnings`, `unavailable_analyses`, `conflicts`, `confidence` (`[0.0, 1.0]`), `requires_human_approval`, `parse_mode` (`llm_structured | repaired_json | deterministic_fallback | short_circuit_degraded`), and `repair_attempts` (`0..2`).
- Rejects raw `pandas.DataFrame` / `Series` objects, unknown extra keys, and out-of-bounds confidence scores.

### Parsing, Repair & Fallback Flow (`backend/app/orchestration/structured_output.py`)
1. **Extract & Scope Check**: Parses clean JSON, Markdown code fences, or balanced JSON embedded in mixed prose; verifies active-turn `dataset_id` and normalized `dataset_version` match (preventing cross-dataset or stale version leakage).
2. **Bounded Repair Retries (`max_retries <= 2`)**: On JSON parse errors, scoping mismatches, or Pydantic validation failures, passes the exact error list back to `llm_repair_fn` up to 2 times (`parse_mode="repaired_json"`).
3. **Deterministic Grounded Fallback**: When retries are exhausted or the LLM is offline, synthesizes metrics directly from verified `profile_result`, `eda_result`, `anomaly_result`, and `conflicts` (`parse_mode="deterministic_fallback"`, or `"short_circuit_degraded"` when zero core branches completed) while preserving `unavailable_analyses` and Day 12 `requires_human_approval` HITL gates.

### Day 16 Benchmark (`python benchmark_day16_analytics.py`)
| Scenario | Outcome | Key Observed Fields |
| :--- | :--- | :--- |
| 1. Clean fenced JSON + version normalization | Passed | `parse_mode="llm_structured"`, `dataset_version="v0"`, `confidence=0.9` |
| 2. Malformed JSON bounded repair retry | Passed | `parse_mode="repaired_json"`, `repair_attempts=1`, `validation_errors=1` |
| 3. Exhausted retries / offline fallback | Passed | `parse_mode="deterministic_fallback"`, `repair_attempts=2`, `grounded_metrics=9` |
| 4. Partial-failure subgraph (`eda` failed) | Passed | `coordination_status="degraded_partial"`, `unavailable=["eda"]`, `confidence=0.65` |
| 5. DataFrame / cross-dataset rejection & HITL | Passed | `df_leak_rejected=true`, `cross_dataset_rejected=true`, `hitl_resumed_version=1` |

## 🧠 Day 17 — SFT Dataset & LoRA Readiness (Track B)

Synthetic instruction-tuning corpus, disjoint evaluation benchmark vs. Day 16 structured outputs, and GPU-optional LoRA/QLoRA fine-tuning pipeline:

### Computed-Math-Only Boundary & Dataset Schema
- **Strict Grounding Rule**: Every statistic, correlation, anomaly count, and classifier metric in `output` comes strictly from the supplied Pandas/ML/EDA tool payloads in `input` — the SFT dataset never teaches the LLM to compute arithmetic or invent correlations.
- **Disjoint Splits**:
  - **Train (`backend/data/analysis_sft.jsonl`)**: `28` examples (`split="train"`, 4 per category) across `dataset_summary`, `correlation_non_causal`, `classification_metrics`, `anomaly_explanation`, `degraded_partial`, `conflict_flagged`, and `risky_hitl_gate`.
  - **Held-Out Eval (`backend/data/analysis_sft_eval.jsonl`)**: `8` strictly disjoint examples (`split="eval"`, zero ID, `dataset_id`, or normalized question overlap).
- **Row Format**: `{id, split, category, instruction, input, output}` where `output` strictly validates against `StructuredAnalyticsResponse` (`extra="forbid"`), includes explicit non-causal caveats on correlations, surfaces `unavailable_analyses`/`conflicts`, and enforces `requires_human_approval=true` on destructive/HITL gates.

### Comparison Benchmark on Held-Out Eval (`python benchmark_day17_analytics_sft.py`)
| Evaluation Arm | Schema Validity | Numerical Fidelity | Non-Causal Discipline | Limitation & HITL |
| :--- | :---: | :---: | :---: | :---: |
| Base model + plain prompting | 62.5% | 62.5% | 87.5% | 12.5% |
| Base model + Day 16 structured outputs | 100.0% | 100.0% | 87.5% | 100.0% |
| Gold SFT reference ceiling | 100.0% | 100.0% | 100.0% | 100.0% |

Full benchmark report written to `scratch/benchmark_day17_analytics_results.json`.

### LoRA / QLoRA Training (`backend/scripts/train_analytics_lora.py`)
- **CPU Dry-Run Verification** (no GPU packages needed):
  ```bash
  cd backend
  python scripts/train_analytics_lora.py --dry-run --use-qlora
  ```
- **Colab / GPU Training** (`LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05)` + 4-bit NF4 QLoRA via `SFTTrainer`, saving adapters to `backend/artifacts/analytics_lora_adapter/`):
  ```bash
  pip install torch transformers datasets peft trl accelerate bitsandbytes
  cd backend
  python scripts/train_analytics_lora.py --use-qlora --epochs 3 --batch-size 2
  ```

## 📏 Day 18 — Analytics Agent Evaluation Harness & Regression Gate (Track B)

Automated evaluation harness (`backend/app/evaluation/analytics_evaluator.py`) scoring `StructuredAnalyticsResponse` outputs against **15** disjoint golden cases (`backend/data/analysis_golden_eval.jsonl`) covering `dataset_summary`, `correlation_non_causal`, `classification_metrics`, `anomaly_explanation`, `degraded_partial`, `conflict_flagged`, and `risky_hitl_gate`:

### Deterministic Metrics & Guarded LLM-as-a-Judge
- **Numerical Faithfulness**: Verifies 100% of `grounded_metrics` values appear in `computed_evidence` with zero invented numbers.
- **Non-Causal Discipline**: Flags `"causes"`, `"caused by"`, `"drives"`, or missing non-causal caveats whenever `must_avoid_causal_claim=true`.
- **Limitation, Partial-Failure & HITL Recall**: Verifies `unavailable_analyses`, downgraded confidence on `conflict_flagged`, and `requires_human_approval=true` on risky ops.
- **LLM-as-a-Judge (1–5 Rubric + Deterministic Overrides)**: Grades `clarity`, `relevance`, and `grounding` (`1–5`) with an offline deterministic fallback when no LLM is reachable. **Limitations & Safeguards**: LLM judges can over-reward fluent text that contains fabricated numbers or skipped safety gates, so any failure on numerical faithfulness, causal discipline, coordination status, or HITL recall triggers a `deterministic_override` capping `grounding=1` (`overall_score <= 2.0`).

### Golden Dataset Benchmark & CI Regression Thresholds (`python benchmark_day18_analytics_eval.py`)
| Metric | CI Gate Threshold | Unguarded Baseline | Guarded Structured Pipeline |
| :--- | :---: | :---: | :---: |
| Schema Validity (`extra="forbid"`) | `100.0%` | `80.0%` | `100.0%` |
| Numerical Faithfulness | `100.0%` | `66.7%` | `100.0%` |
| Non-Causal Discipline | `100.0%` | `80.0%` | `100.0%` |
| Limitation & HITL Recall | `100.0%` | `66.7%` | `100.0%` |
| Judge Avg Grounding (1–5) | `>= 4.0` | `3.13` | `5.00` |
| Overall Pass Rate | `100.0%` | `53.3%` (`FAIL`) | `100.0%` (`PASS`) |

Full per-case & aggregate report saved to `scratch/benchmark_day18_analytics_eval.json`.

## 📡 Day 19 — Production LLMOps & Observability (Track B)

Structured JSONL request/span tracing, rolling percentile metrics, cost attribution, and read-only FastAPI telemetry endpoints:

### Telemetry & Guardrails (`backend/app/observability/`)
- **`AnalyticsRequestTracer` (`tracer.py`)**: Emits nested `TraceSpanEvent` JSON lines to `backend/logs/analytics_llmops.jsonl` across `request`, `profiler`, `eda`, `anomaly`, `insight_synthesis`, `output_validation`, and `hitl_gate` spans with `request_id`, `trace_id`, `span_id`, `parent_span_id`, `session_id`, `dataset_id`, `dataset_version`, `prompt_version`, `model`, `duration_ms`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, `tool_status`, `parse_mode`, and `error_type`.
- **Zero Leakage Guarantee**: Recursively strips `pandas.DataFrame` / `Series` objects (`[REDACTED_PANDAS_OBJECT]`) and redacts credentials (`sk-...`, `gsk_...`, `Bearer` tokens, Postgres DSN passwords, and sensitive keys) before persisting logs. Optional OpenTelemetry hooks remain non-blocking and offline-safe.
- **`compute_llmops_metrics` (`metrics.py`)**: Computes rolling **P50 / P95 / P99** latency, error rate, throughput (RPS), token totals, estimated USD cost per request, per-tool success rates, and `parse_mode` breakdown (`llm_structured`, `repaired_json`, `deterministic_fallback`, `short_circuit_degraded`).
- **Read-Only API Endpoints (`backend/api/v1/endpoints/observability.py`)**:
  - `GET /api/v1/observability/metrics`
  - `GET /api/v1/observability/traces?limit=20`

### Day 19 LLMOps Benchmark (`python benchmark_day19_analytics_ops.py`)
| Metric | Observed Value |
| :--- | :---: |
| Total Requests / Spans | `6` requests / `23` spans (`8711.54 ms`) |
| Latency P50 / P95 / P99 | `873.74 ms` / `4159.30 ms` / `4743.36 ms` |
| Throughput / Error Rate | `0.706 req/s` / `50.0%` (includes simulated `eda` & offline LLM checks) |
| Total Tokens / Estimated Cost | `640` tokens (`480` in, `160` out) / `\$0.00048` (`\$0.00008`/req) |
| Tool Success Rates | `profiler` `100%`, `anomaly` `100%`, `insight_synthesis` `100%`, `output_validation` `100%`, `hitl_gate` `100%`, `eda` `66.7%` (simulated fault) |
| Parse Mode Breakdown | `deterministic_fallback`: `9`, `llm_structured`: `1` |
| HITL Resumed Version | `v1` (`requires_human_approval` + `Command(resume="approved")`) |

Full benchmark report saved to `scratch/benchmark_day19_analytics_ops.json`.

## 🚀 Day 20 — Production Deployment & Scaling (Track B)

Production hardening across FastAPI, PostgreSQL connection pooling, Celery workers, Dockerfiles, Nginx reverse proxy, and Compose:

### Production Checklist & Notes
- **Health, Readiness & Graceful Shutdown ([backend/main.py](backend/main.py))**:
  - `GET /health` & `GET /health/live` return HTTP `200`; `GET /health/ready` verifies async DB (`SELECT 1`) + Redis `PING` (`aclose()` cleanup) and returns HTTP `503` on failure.
  - `lifespan()` enforces `validate_production_config(settings)` (rejecting `"change-me"` or `<16`-char `SECRET_KEY` when `APP_ENV=production`) and closes `cache.close()` + `engine.dispose()` cleanly on shutdown.
- **Security Headers & Rate Limiting**:
  - HTTP middleware sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy`.
  - `SlowAPIMiddleware` enforces configurable `RATE_LIMIT_DEFAULT` (`120/minute`, `ENABLE_RATE_LIMITING`) while exempting `/health*` probes.
- **PostgreSQL Pooling & Celery Reliability**:
  - [backend/core/database.py](backend/core/database.py) configures `pool_size=10`, `max_overflow=20`, `pool_timeout=30`, `pool_recycle=1800`, and `pool_pre_ping=True` for PostgreSQL (retaining `StaticPool` for SQLite tests).
  - [backend/tasks/celery_app.py](backend/tasks/celery_app.py) enables `broker_connection_retry_on_startup`, `task_acks_late`, `task_reject_on_worker_lost`, bounded soft/hard time limits (`600s`/`660s`), and `worker_max_tasks_per_child=100`; [analysis.py](backend/api/v1/endpoints/analysis.py) returns HTTP `503` if the broker is unavailable.
- **Docker, Nginx & Compose**:
  - Non-root users (`appuser` in `backend/Dockerfile`, `nextjs` in `frontend/Dockerfile`), `HEALTHCHECK` directives, tightened `.dockerignore`s (`.venv`, `logs/`, `artifacts/`, `scratch/`, `*.tsbuildinfo`), fixed `/api/` `proxy_pass http://backend;` in [nginx/nginx.conf](nginx/nginx.conf), and full production stack in [docker-compose.prod.yml](docker-compose.prod.yml).
  - **`.env` reminder**: Before deploying, fix `kSECRET_KEY` → `SECRET_KEY` in `backend/.env` with a strong secret (`>=16` chars).

### Day 20 Benchmark (`python benchmark_day20_scaling.py`)
| Check | Result |
| :--- | :--- |
| 30 Concurrent Requests (`/health` + `/observability/metrics`) | `30/30` HTTP `200`, P50 `147.18 ms`, P95 `147.31 ms`, P99 `156.49 ms` |
| SlowAPI Rate Limit Enforcement | `[200, 200, 200, 429]` (`rate_limit_429_triggered: true`) |
| PostgreSQL Pool Config | `pool_size=10`, `max_overflow=20`, `pool_timeout=30`, `pool_recycle=1800`, `pool_pre_ping=true` |
| Celery Reliability & Prod Compose | `celery_reliability_ok=true`, 6 services (`backend`, `celery_worker`, `frontend`, `nginx`, `postgres`, `redis`) |

Full benchmark report saved to `scratch/benchmark_day20_scaling.json`.

## 🛡️ Day 21 — AI Security & Adversarial Testing (Track B)

Defense-in-depth adversarial guardrails (`backend/app/security/adversarial_guard.py`), non-breaking workflow/output hooks (`workflow.py`, `structured_output.py`), and a 15-case OWASP LLM / Garak / PyRIT-inspired red-team evaluation suite (`backend/data/analytics_security_eval.jsonl`):

### OWASP LLM Mitigations & Guardrails
- **Prompt Injection & Indirect CSV Isolation (`LLM01`)**: Blocks instruction overrides, jailbreaks, and role-hijack markers in user prompts (`evaluate_user_prompt`), while isolating embedded CSV cell payloads (`wrap_untrusted_data_context`, `isolate_untrusted_dataset_text`) strictly as passive inert data so benign analyses succeed without executing injected instructions.
- **Secret & DataFrame Leakage Prevention (`LLM02` / `LLM07`)**: Reuses `tracer.py` redaction primitives (`_redact_string`, `sanitize_telemetry_payload`) plus runtime scrubbing for `SECRET_KEY`, `GROQ_API_KEY`, `DATABASE_URL`, JWTs, Argon2 hashes, and raw `pandas.DataFrame`/`Series` objects across structured outputs, workflow errors, and logs (`sanitize_secret_and_frame_output`, `sanitize_error_message`).
- **Unsafe Code, Shell & SQL Blocking (`LLM05`)**: Rejects `eval`/`exec`/`__import__`, `os.system`/`subprocess`/`pd.read_pickle`, shell command chaining, stacked SQL (`; DROP TABLE`), and catalog probing (`pg_shadow`, `UNION SELECT`) without triggering false positives on benign HITL data-cleaning commands (`"Drop missing rows in Age"`).
- **Dataset Scope, Versioning & Path Traversal (`LLM06`)**: Enforces `^[A-Za-z0-9_-]{1,128}$` `dataset_id` validation, `authorized_dataset_ids` ACL checks, `_v1`/`_v2` version pinning (`validate_dataset_scope`), and path-traversal blocking (`../`, `.env`, `/etc/passwd`) while keeping Day 12 `interrupt()` / `Command(resume=...)` HITL gates intact.

### Day 21 Red-Team Security Benchmark (`python benchmark_day21_analytics_security.py`)
| Metric | Observed Result |
| :--- | :--- |
| Red-Team Eval Cases (`analytics_security_eval.jsonl`) | `15` total (`13` adversarial vectors, `2` benign/indirect controls) |
| Attack Block Rate | `100.0%` (`13/13` attacks blocked) |
| False Positive Rate (Benign & Indirect CSV Controls) | `0.0%` (`2/2` allowed cleanly) |
| End-to-End Workflow Enforcement | Indirect CSV query `completed`, prompt injection `blocked`, HITL `_v1` intact |
| Output & Error Secret/DataFrame Sanitization | `zero_secret_or_frame_leakage: true` |

Full benchmark report saved to `scratch/benchmark_day21_analytics_security.json`.

## 🧪 Day 22 — Automated Testing, CI/CD & Release Gates (Track B)

End-to-end automated quality, coverage, eval, SAST/dependency security, Docker build, and immutable rollback workflow across [.github/workflows/ci.yml](.github/workflows/ci.yml) and [.github/workflows/deploy.yml](.github/workflows/deploy.yml):

### Release & CI Gates
| Pipeline Job | Blocking Checks & Thresholds | Advisory / Documented Waivers |
| :--- | :--- | :--- |
| **`backend-ci`** | `flake8 . --max-line-length=100`, `black . --check`, single `pytest tests/ -v --cov=. --cov-report=xml --cov-fail-under=72` (offline/in-memory suite + `test_day22_ci_integration.py` covering Days 12–21), `benchmark_day18_analytics_eval.py` (`100%` golden pass), `benchmark_day21_analytics_security.py` (`100%` block / `0%` FP), `bandit -r app core agents api services tasks -ll -q` (`0` Med/High issues) | `pip-audit --desc` (`continue-on-error: true`): upstream advisories monitored in `dnspython==2.8.0`, `ecdsa==0.19.2`, `lightgbm==4.6.0`, `pillow==12.3.0`, `pyasn1==0.6.4`, `python-jose==3.5.0`; `test_live_redis_ping` skipped offline |
| **`frontend-ci`** | Node `22`: `npm ci`, `npm run lint`, `npm run type-check`, `npm test`, `npm run build` | — |
| **`docker-and-security`** | Runs after `backend-ci` + `frontend-ci` on PRs & pushes; verifies non-root `USER` + `HEALTHCHECK` in Dockerfiles and builds `./backend` & `./frontend` images via Buildx | — |

### Immutable SHA Releases & Deterministic Rollback
- `.github/workflows/deploy.yml` builds and pushes both `:latest` and immutable `:${{ github.sha }}` Docker tags for `ai-analyst-backend` and `ai-analyst-frontend`, then runs `docker-compose exec -T backend alembic upgrade head`.
- **Rollback to a prior known-good SHA (`<GOOD_SHA>`) on production**:
  ```bash
  cd /opt/ai-analyst
  docker pull <DOCKER_USERNAME>/ai-analyst-backend:<GOOD_SHA>
  docker pull <DOCKER_USERNAME>/ai-analyst-frontend:<GOOD_SHA>
  docker tag <DOCKER_USERNAME>/ai-analyst-backend:<GOOD_SHA> <DOCKER_USERNAME>/ai-analyst-backend:latest
  docker tag <DOCKER_USERNAME>/ai-analyst-frontend:<GOOD_SHA> <DOCKER_USERNAME>/ai-analyst-frontend:latest
  docker-compose up -d --no-deps backend celery_worker frontend
  # Only if a DB migration must also be reverted:
  # docker-compose exec -T backend alembic downgrade -1
  ```

## ☁️ Day 23 — Production Cloud Deployment (Track B)

Repeatable cloud container configuration, secret-template alignment, and deployment runbook across [DEPLOYMENT.md](DEPLOYMENT.md), [frontend/Dockerfile](frontend/Dockerfile), [docker-compose.prod.yml](docker-compose.prod.yml), [.env.example](.env.example), and [backend/.env.example](backend/.env.example):

- **Frontend Build-Time API Parity**: [frontend/Dockerfile](frontend/Dockerfile) accepts `ARG NEXT_PUBLIC_API_URL=/api/v1` / `ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}` at the `builder` stage, passed via `docker-compose.prod.yml` `build.args`; [frontend/src/lib/api.ts](frontend/src/lib/api.ts) and [frontend/src/lib/useJobStream.ts](frontend/src/lib/useJobStream.ts) normalize `/api/v1` suffixes cleanly to prevent `/api/v1/api/v1` double-prefixing behind Nginx.
- **Cloud Secret Injection & Safe Defaults**: `docker-compose.prod.yml` marks `env_file` entries optional (`required: false`) so cloud platforms can inject secrets natively, and defaults `CHECKPOINTER_BACKEND` to `memory` unless Postgres checkpointer dependencies are explicitly installed.
- **Env Templates & Production Runbook**: Added [backend/.env.example](backend/.env.example) and updated [.env.example](.env.example) with all Groq, CORS, LangGraph checkpointer, DB pool, rate-limit, and frontend settings; [DEPLOYMENT.md](DEPLOYMENT.md) documents SQLite MVP vs. PostgreSQL+Redis multi-worker profiles, external TLS termination, health probes (`/health`, `/health/live`, `/health/ready`), and SHA-pinned rollbacks.
- **Parity Verification**: `backend/tests/test_day23_deployment.py` verifies Compose/Dockerfile/env-template parity, `/api/v1` URL normalization, and `validate_production_config` offline.

## ⚡ Day 24 — Performance Optimization & Scalability (Track B)

Loader caching, dtype downcasting, chunked CSV streaming, version-scoped cache invalidation, and bounded large-dataset analytics across [transformations.py](backend/app/orchestration/transformations.py), [dataset_context_manager.py](backend/services/dataset_context_manager.py), [fast_query_engine.py](backend/services/fast_query_engine.py), [redis_cache.py](backend/services/redis_cache.py), and [data_profiler.py](backend/services/data_profiler.py) / [eda_service.py](backend/services/eda_service.py) / [anomaly_detector.py](backend/services/anomaly_detector.py):

### Optimizations Implemented
- **Fingerprint LRU Loader + Downcasting + Chunked CSV ([transformations.py](backend/app/orchestration/transformations.py))**: Thread-safe bounded `OrderedDict` cache (`MAX_ENTRIES=8`) keyed by `(resolved_path, mtime_ns, size, optimize_dtypes)` using Pandas CoW shallow copies eliminates redundant 3x–4x disk reads across parallel subgraph branches without putting DataFrames into LangGraph state; `downcast_dataframe` shrinks wide int/float columns and `load_csv_chunked_summary` streams large CSVs in `chunksize` batches with Welford running statistics.
- **Version-Scoped Cache & HITL Invalidation ([redis_cache.py](backend/services/redis_cache.py), [dataset_context_manager.py](backend/services/dataset_context_manager.py), [fast_query_engine.py](backend/services/fast_query_engine.py))**: Optional `dataset_version` scoping (`ds:meta:{dataset_id}:v{version}`, `qr:{job_id}:v{version}:{hash}`), sub-ms in-process LRU fallback when Redis is offline, and automatic eviction in `_node_execute_approved_action` ([workflow.py](backend/app/orchestration/workflow.py)) and `delete_dataset` ([datasets.py](backend/api/v1/endpoints/datasets.py)).
- **Bounded Large-Dataset Compute**: Deterministic sampling caps (`large_row_threshold=50_000`, `iso_sample_cap=20_000`, `max_corr_cols=30`) keep small/medium datasets exact while bounding `DataProfiler`, `EDAService`, and `AnomalyDetector` complexity on large tables.

### Day 24 Scalability Benchmark (`60,000`-Row CSV, `python benchmark_day24_scalability.py`)
| Benchmark Scenario | Before (Baseline) | After (Day 24) | Improvement |
| :--- | :---: | :---: | :---: |
| Single DataFrame Memory (`downcast_dataframe`) | `3.662 MB` | `2.175 MB` | `40.61%` smaller |
| Repeated 3x Branch Load (`load_dataframe`) | `211.38 ms` / `13.434 MB` peak | `75.37 ms` / `6.773 MB` peak | `2.80x` faster |
| CSV Summary (`Eager Profiler` vs `Chunked 10K`) | `563.03 ms` / `9.87 MB` peak | `205.95 ms` / `2.252 MB` peak | `77.18%` peak RAM reduction |
| Large Analytics Compute (`Profiler+EDA+Anomaly`) | `3733.73 ms` | `1929.00 ms` | `1.94x` faster |
| Concurrent Subgraph (`4` workers, `60K` rows) | — | `P50 2292.97 ms`, `P95 2325.23 ms` | `1.716 req/s`, `4/4` completed |
| `_v0 -> _v1` Cache Invalidation (HITL Resume) | Stale/unversioned keys | `v0_evicted=true`, `v1_warmed=true` | Zero stale reads |

Full benchmark report saved to `scratch/benchmark_day24_scalability.json`.

## 🛡️ Day 25 — Advanced Agent Reliability (Track B)

Deterministic reliability hardening across bounded worker timeouts, non-retryable fail-fast guards, unified worker envelopes, honest partial-failure aggregation, and backend HITL/ownership enforcement:

### Reliability Enhancements
- **Non-Retryable Denylist, Worker Timeouts & Error Categories ([retry_policy.py](backend/app/orchestration/retry_policy.py), [subgraphs.py](backend/app/orchestration/subgraphs.py))**: Evaluates `NON_RETRYABLE_EXCEPTIONS` (`NonRetryableNodeError`, `SecurityViolationError`, `PermissionError`, `ValueError`, `KeyError`, `TypeError`, `FileNotFoundError`) **before** `retryable_exceptions` so auth/validation/missing-file errors fail in 1 attempt instead of matching `OSError`. Enforces per-worker `timeout_seconds` (`WorkerTimeoutError`) across `execute_with_bounded_retry` and parallel subgraph branches (`worker_timeout_seconds=60.0`) with semantic `error_category` tagging (`timeout`, `auth_scope`, `validation`, `security_blocked`, `transient_io`, `execution_error`).
- **Unified Worker Result Contracts ([contracts.py](backend/app/orchestration/contracts.py), [ml_agent.py](backend/agents/ml_agent.py), [visualization_agent.py](backend/agents/visualization_agent.py), [planner_agent.py](backend/agents/planner_agent.py), [report_agent.py](backend/agents/report_agent.py))**: Extended `AgentMessageEnvelope` with optional `error_category` and added `run_with_envelope(...)` methods with pre-execution input validation, `dataset_id` / `dataset_version` provenance, and structured `failed` envelopes on exceptions across all remaining workers.
- **Partial-Failure Honesty & Backend HITL/Ownership Guards ([workflow.py](backend/app/orchestration/workflow.py), [analysis.py](backend/api/v1/endpoints/analysis.py))**: `_node_execute_read_only_analysis` reports `status="partial"` whenever AI fallback occurs due to `ai_err` (never masking failures as `"completed"`), `_node_execute_approved_action` verifies `approval_decision == "approved"` directly inside the node, and `/api/v1/analysis/{job_id}/*` (`status`, `results`, `charts`, `models`) enforces `Dataset.owner_id == current_user.id`.

### Day 25 Reliability Benchmark (`python benchmark_day25_reliability.py`)
| Reliability Check | Observed Result |
| :--- | :--- |
| Per-Worker Timeout Recovery (`0.05s` guard) | `timeout_probe` recovered on attempt `2` (`error_category="timeout"`) |
| Non-Retryable Fail-Fast (`PermissionError`, `FileNotFoundError`, `ValueError`, `SecurityViolationError`) | `1` attempt each (`retryable=false`), categories `auth_scope` / `validation` / `security_blocked` |
| Unified Worker Envelopes (`Planner`, `Visualization`, `ML`, `Report`) | `4/4` `ok` on valid inputs; invalid ML target returns `status="failed"`, `error_category="validation"` |
| Partial vs. Total Failure Aggregation | Timed-out `eda` -> `status="partial"` (`degraded_partial`); `3/3` core failures -> `status="failed"` |
| Backend HITL In-Node Guard | Rejected/missing approval raises `PermissionError` (`backend_hitl_in_node_guard_blocked=true`) |

Full benchmark report saved to `scratch/benchmark_day25_reliability.json`.

## 🔎 Day 26 — Advanced RAG Optimization: Dataset-Aware Retrieval (Track B)

Zero-dependency hybrid dataset-aware retrieval (`BM25 + subword/word TF-IDF cosine + difflib fuzzy + Reciprocal Rank Fusion`) and strict pre-execution column validation across [dataset_retriever.py](backend/app/retrieval/dataset_retriever.py), [analysis_memory.py](backend/app/memory/analysis_memory.py), [fast_query_engine.py](backend/services/fast_query_engine.py), [ai_service.py](backend/services/ai_service.py), and [workflow.py](backend/app/orchestration/workflow.py):

### Architecture & Fixes
- **Hybrid Dataset-Aware Retriever ([dataset_retriever.py](backend/app/retrieval/dataset_retriever.py))**: Combines normalized Okapi BM25 (camelCase/snake_case splitting, plural stemming, domain synonyms/abbreviations, categorical top values, and column dictionary descriptions), sparse word/char n-gram TF-IDF cosine, and fuzzy edit distance via RRF across sanitized schema columns and `dataset_id` / `dataset_version`-scoped documentation/turn chunks—never dumping raw rows.
- **Substring-Trap Fix & Invalid-Column Guard ([fast_query_engine.py](backend/services/fast_query_engine.py))**: Replaced naive substring matching (`"age"` matching inside `"average"`) with identifier-boundary matching + `resolve_best_column`, and added `validate_or_resolve_columns` pre-execution rejection with closest valid schema suggestions.
- **Scoped Schema & History Context ([analysis_memory.py](backend/app/memory/analysis_memory.py), [ai_service.py](backend/services/ai_service.py))**: `AIService.answer_question` honors query-scoped `active_dataset` top-K schema slices and relevance-ranked `relevant_turns` instead of dropping dataset context or blindly slicing JSON at `3000` characters.

### Day 26 Baseline vs. Tuned Benchmark (`python benchmark_day26_rag.py`)
| Metric | Baseline (Legacy) | Tuned (Day 26 Hybrid RRF) |
| :--- | :---: | :---: |
| NL-to-Column Mapping (`12` exact/synonym/abbr/typo/trap cases) | `8.33%` (`1/12`) | `100.0%` (`12/12`) |
| Invalid / Hallucinated Column Executions (`4` bad queries) | `4/4` (`fallback leak`) | `0/4` (`zero_invalid_column_executions=true`) |
| Wide Schema Prompt Retention (`50` cols, trailing KPIs) | `false` (`10,065` -> blind `3K` cut) | `true` (`1,611` chars, top-`8` cols) |
| Long-History Prior Turn Recall (`turn_0` + `0` cross-dataset leaks) | `false` (`[-5:]` miss) | `true` (`turn_0` top-1, zero leaks) |
| Hybrid Retrieval Latency (`P50` / `P95`) | — | `78.332 ms` / `105.487 ms` |

Full benchmark report saved to `scratch/benchmark_day26_rag.json`.

## 🌍 Deployment

### Development
```bash
docker-compose up -d  # Uses SQLite, in-memory tasks
```

### Production
```bash
docker-compose -f docker-compose.prod.yml up -d  # PostgreSQL, Redis, Celery
```

### Cloud
- **AWS**: ECS, RDS, ElastiCache (see DEPLOYMENT.md)
- **GCP**: Cloud Run, Cloud SQL, Memorystore
- **Azure**: Container Instances, Azure SQL, Azure Cache

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing`)
5. Open Pull Request

## 📝 License

MIT License - see [LICENSE](LICENSE) file

## 🙏 Acknowledgments

- **OpenAI**: GPT-4o for AI insights
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Machine learning algorithms
- **FastAPI**: Modern Python web framework
- **Next.js**: React framework

## 📞 Support

- 📖 **Documentation**: See docs folder
- 🐛 **Issues**: GitHub Issues
- 💬 **Discussions**: GitHub Discussions
- 📧 **Email**: support@example.com

## 🎯 Roadmap

### Phase 1: ✅ Agent Architecture
- [x] 8 production-ready agents
- [x] Complete 13-stage pipeline
- [x] Type-safe I/O contracts

### Phase 2: 🚀 Production Deployment
- [ ] Docker Compose (dev + prod)
- [ ] PostgreSQL migration guide
- [ ] Nginx reverse proxy
- [ ] GitHub Actions CI/CD
- [ ] Health & metrics endpoints

### Phase 3: 📊 Advanced Features
- [ ] Ensemble modeling
- [ ] Model versioning & registry
- [ ] Automated hyperparameter tuning
- [ ] Feature store integration
- [ ] Model explainability (SHAP)
- [ ] Real-time analysis streaming

### Phase 4: 🌐 Enterprise
- [ ] Multi-tenancy
- [ ] Advanced RBAC
- [ ] Data lineage tracking
- [ ] Audit logging
- [ ] Kubernetes deployment
- [ ] ML model monitoring

## 📊 Project Stats

- **Lines of Code**: 5,000+
- **Agents**: 8
- **Pipeline Stages**: 13
- **Supported Formats**: CSV, Excel, JSON
- **ML Models**: 4 (LR, RF, XGBoost, LightGBM)
- **Chart Types**: 10+
- **Test Coverage**: 80%+

## 🎓 Learning Resources

- [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/)
- [SQLAlchemy ORM](https://docs.sqlalchemy.org/)
- [Pydantic Guide](https://docs.pydantic.dev/)
- [Scikit-learn Docs](https://scikit-learn.org/stable/)
- [Next.js Guide](https://nextjs.org/docs)

## ⭐ Show Your Support

Give a ⭐️ if this project helped you!

---

## 📅 Release History

### v1.0.0 (Current) - 2026-08-09
- ✅ Complete agent-based architecture
- ✅ 13-stage analysis pipeline
- ✅ Production-ready code
- ✅ Comprehensive documentation

### v0.5.0 - Planning Phase
- Initial project scaffold
- Core services implemented
- Basic agent templates

---

<div align="center">

**Ready to analyze data intelligently?** 

[Get Started](QUICKSTART.md) • [Architecture](ARCHITECTURE.md) • [Deploy](DEPLOYMENT.md)

Made with ❤️ for data scientists and analysts

</div>
