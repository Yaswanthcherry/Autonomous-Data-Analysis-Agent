"""
Analytics Agent MCP Server (Day 15 — Track B).

Exposes read-only analytical tools (`profile_dataset`, `run_eda`, `detect_anomalies`)
and non-mutating dry-run cleaning proposal (`propose_cleaning_plan`) over `stdio`
transport using `MCPServer` (mcp 2.x) with `FastMCP` (mcp 1.x) fallback.

Security & Protocol Guardrails:
  - `stdout` is reserved exclusively for MCP JSON-RPC frames; all `loguru`
    diagnostics and tool stdout are routed strictly to `sys.stderr`.
  - Strict `dataset_id` regex validation (zero path traversal) and
    `authorized_dataset_ids` ACL checks.
  - Never returns raw `pandas.DataFrame` / `Series`, DB credentials, or raw SQL.
  - `propose_cleaning_plan` is strictly dry-run and flags risky operations for
    Day 12 HITL approval (`requires_human_approval=True`) without mutating files.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

# ── Namespace guard BEFORE importing PyPI `mcp` SDK ────────────────────────────
_THIS_FILE = Path(__file__).resolve()
_MCP_PKG_DIR = str(_THIS_FILE.parent)
_APP_DIR = str(_THIS_FILE.parent.parent)
_BACKEND_DIR = str(_THIS_FILE.parent.parent.parent)

sys.path[:] = [
    entry
    for entry in sys.path
    if (str(Path(entry).resolve()) if entry else "") not in (_APP_DIR, _MCP_PKG_DIR)
]
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

# Force all loguru output strictly to stderr so stdout remains clean for JSON-RPC
logger.remove()
logger.add(
    sys.stderr,
    level=os.getenv("MCP_LOG_LEVEL", "WARNING"),
    format="{time:HH:mm:ss} | {level} | {message}",
)

try:
    from mcp.server.mcpserver import MCPServer  # type: ignore  # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore  # mcp 1.x

from mcp.types import ToolAnnotations  # noqa: E402

from agents.eda_agent import EDAAgent  # noqa: E402
from agents.profiler_agent import ProfilerAgent  # noqa: E402
from agents.schemas import EDAInput, ProfilerInput  # noqa: E402
from app.memory.analysis_memory import (  # noqa: E402
    sanitize_schema_metadata,
    to_python_native,
)
from app.orchestration.transformations import (  # noqa: E402
    detect_risky_operation,
    load_dataframe,
)
from core.config import settings  # noqa: E402
from services.anomaly_detector import AnomalyDetector  # noqa: E402
from services.dataset_context_manager import DatasetContextManager  # noqa: E402

_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_VERSION_RE = re.compile(r"^v?(\d+)$", re.IGNORECASE)
_SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls", ".json")
_FORBIDDEN_CREDENTIAL_KEYS = frozenset(
    {
        "api_key",
        "groq_api_key",
        "openai_api_key",
        "secret_key",
        "password",
        "hashed_password",
        "database_url",
        "redis_url",
        "access_token",
        "refresh_token",
    }
)


def _make_annotations(
    *,
    read_only_hint: bool,
    destructive_hint: bool,
    idempotent_hint: bool,
    open_world_hint: bool = False,
) -> ToolAnnotations:
    """Construct `ToolAnnotations` compatible with both `mcp` 2.x and 1.x."""
    fields = getattr(ToolAnnotations, "model_fields", {})
    if "read_only_hint" in fields:
        return ToolAnnotations(
            read_only_hint=read_only_hint,
            destructive_hint=destructive_hint,
            idempotent_hint=idempotent_hint,
            open_world_hint=open_world_hint,
        )
    return ToolAnnotations(  # pragma: no cover - mcp 1.x fallback
        readOnlyHint=read_only_hint,
        destructiveHint=destructive_hint,
        idempotentHint=idempotent_hint,
        openWorldHint=open_world_hint,
    )


def _error_envelope(
    *,
    tool_name: str,
    error_code: str,
    message: str,
    dataset_id: str = "",
    dataset_version: Optional[str] = None,
) -> dict[str, Any]:
    return to_python_native(
        {
            "status": "error",
            "tool": tool_name,
            "error_code": error_code,
            "message": message,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "read_only": True,
            "mutated": False,
        }
    )


def _sanitize_mcp_output(obj: Any) -> Any:
    """Ensure zero DataFrames, Series, or credential keys leave the MCP boundary."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        raise ValueError("Refusing to serialize raw pandas DataFrame/Series over MCP")
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_CREDENTIAL_KEYS:
                continue
            cleaned[str(k)] = _sanitize_mcp_output(v)
        return to_python_native(cleaned)
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_mcp_output(v) for v in obj]
    return to_python_native(obj)


def _get_datasets_base_dir() -> Path:
    configured = os.getenv("ANALYTICS_MCP_DATASETS_DIR") or settings.UPLOAD_DIR
    p = Path(configured)
    if not p.is_absolute():
        p = Path(_BACKEND_DIR) / p
    return p.resolve()


def _parse_version(
    dataset_version: Optional[str],
) -> tuple[Optional[int], Optional[str]]:
    if dataset_version is None or str(dataset_version).strip() == "":
        return None, None
    match = _VERSION_RE.match(str(dataset_version).strip())
    if not match:
        return (
            None,
            f"Invalid dataset_version '{dataset_version}'. Expected digits or 'v<N>'.",
        )
    return int(match.group(1)), None


def _check_access(
    *,
    tool_name: str,
    dataset_id: str,
    dataset_version: Optional[str],
    authorized_dataset_ids: Optional[list[str]],
) -> Optional[dict[str, Any]]:
    if not isinstance(dataset_id, str) or not _DATASET_ID_RE.match(dataset_id):
        return _error_envelope(
            tool_name=tool_name,
            error_code="invalid_dataset_id",
            message=(
                f"Invalid dataset_id '{dataset_id}'. "
                "Only alphanumeric, '-' and '_' characters are permitted."
            ),
            dataset_id=str(dataset_id),
            dataset_version=dataset_version,
        )

    if "MCP_AUTHORIZED_DATASET_IDS" in os.environ:
        env_acl = {
            item.strip()
            for item in os.environ["MCP_AUTHORIZED_DATASET_IDS"].split(",")
            if item.strip()
        }
        if dataset_id not in env_acl:
            return _error_envelope(
                tool_name=tool_name,
                error_code="access_denied",
                message=f"Dataset '{dataset_id}' is not in server authorized dataset ACL.",
                dataset_id=dataset_id,
                dataset_version=dataset_version,
            )

    if authorized_dataset_ids is not None:
        allowed = {str(item).strip() for item in authorized_dataset_ids}
        if dataset_id not in allowed:
            return _error_envelope(
                tool_name=tool_name,
                error_code="access_denied",
                message=(
                    f"Access denied: dataset_id '{dataset_id}' "
                    "is not authorized for this session."
                ),
                dataset_id=dataset_id,
                dataset_version=dataset_version,
            )

    return None


def _resolve_dataset_file(
    *,
    tool_name: str,
    dataset_id: str,
    dataset_version: Optional[str],
) -> tuple[Optional[Path], int, Optional[dict[str, Any]]]:
    parsed_ver, ver_err = _parse_version(dataset_version)
    if ver_err is not None:
        return (
            None,
            0,
            _error_envelope(
                tool_name=tool_name,
                error_code="invalid_dataset_version",
                message=ver_err,
                dataset_id=dataset_id,
                dataset_version=dataset_version,
            ),
        )

    base_dir = _get_datasets_base_dir()
    if not base_dir.exists():
        return (
            None,
            0,
            _error_envelope(
                tool_name=tool_name,
                error_code="dataset_not_found",
                message=f"Dataset storage directory does not exist for dataset '{dataset_id}'.",
                dataset_id=dataset_id,
                dataset_version=dataset_version,
            ),
        )

    resolved_ver = parsed_ver if parsed_ver is not None else 0
    candidate_paths: list[Path] = []
    if resolved_ver > 0:
        versions_dir = base_dir / "versions"
        for ext in _SUPPORTED_EXTENSIONS:
            candidate_paths.append(versions_dir / f"{dataset_id}_v{resolved_ver}{ext}")
    else:
        for ext in _SUPPORTED_EXTENSIONS:
            candidate_paths.append(base_dir / f"{dataset_id}{ext}")

    for cand in candidate_paths:
        if cand.exists() and cand.is_file():
            resolved = cand.resolve()
            if not resolved.is_relative_to(base_dir):
                return (
                    None,
                    resolved_ver,
                    _error_envelope(
                        tool_name=tool_name,
                        error_code="access_denied",
                        message="Resolved dataset path escapes authorized storage boundary.",
                        dataset_id=dataset_id,
                        dataset_version=dataset_version,
                    ),
                )
            return resolved, resolved_ver, None

    return (
        None,
        resolved_ver,
        _error_envelope(
            tool_name=tool_name,
            error_code="dataset_not_found",
            message=(
                f"Dataset '{dataset_id}' (version v{resolved_ver}) was not found "
                f"in authorized storage."
            ),
            dataset_id=dataset_id,
            dataset_version=f"v{resolved_ver}",
        ),
    )


mcp_server = MCPServer("Analytics-Agent-Tools")


@mcp_server.tool(
    name="profile_dataset",
    description=(
        "Read-only dataset profiling via ProfilerAgent/DataProfiler. "
        "Returns schema, null counts, and aggregate statistics without raw rows."
    ),
    annotations=_make_annotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def profile_dataset(
    dataset_id: str,
    dataset_version: Optional[str] = None,
    authorized_dataset_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Profile an authorized dataset (read-only)."""
    access_err = _check_access(
        tool_name="profile_dataset",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        authorized_dataset_ids=authorized_dataset_ids,
    )
    if access_err is not None:
        return access_err

    file_path, resolved_ver, path_err = _resolve_dataset_file(
        tool_name="profile_dataset",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )
    if path_err is not None or file_path is None:
        return path_err  # type: ignore[return-value]

    try:
        with contextlib.redirect_stdout(sys.stderr):
            df = load_dataframe(str(file_path))
            out = ProfilerAgent().profile(df, ProfilerInput(job_id=f"mcp:{dataset_id}"))
            profile_dict = sanitize_schema_metadata(out.model_dump())
        return _sanitize_mcp_output(
            {
                "status": "ok",
                "tool": "profile_dataset",
                "dataset_id": dataset_id,
                "dataset_version": f"v{resolved_ver}",
                "read_only": True,
                "mutated": False,
                "profile": profile_dict,
            }
        )
    except Exception as exc:
        logger.warning(f"[mcp:profile_dataset] error for {dataset_id}: {exc}")
        return _error_envelope(
            tool_name="profile_dataset",
            error_code="execution_failed",
            message=str(exc),
            dataset_id=dataset_id,
            dataset_version=f"v{resolved_ver}",
        )


@mcp_server.tool(
    name="run_eda",
    description=(
        "Read-only exploratory data analysis via EDAAgent/EDAService. "
        "Returns task type, target candidate, correlations, skewness, and cardinality."
    ),
    annotations=_make_annotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def run_eda(
    dataset_id: str,
    dataset_version: Optional[str] = None,
    authorized_dataset_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Run read-only EDA on an authorized dataset."""
    access_err = _check_access(
        tool_name="run_eda",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        authorized_dataset_ids=authorized_dataset_ids,
    )
    if access_err is not None:
        return access_err

    file_path, resolved_ver, path_err = _resolve_dataset_file(
        tool_name="run_eda",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )
    if path_err is not None or file_path is None:
        return path_err  # type: ignore[return-value]

    try:
        with contextlib.redirect_stdout(sys.stderr):
            df = load_dataframe(str(file_path))
            out = EDAAgent().analyze(df, EDAInput(job_id=f"mcp:{dataset_id}"))
            eda_dict = out.model_dump()
        return _sanitize_mcp_output(
            {
                "status": "ok",
                "tool": "run_eda",
                "dataset_id": dataset_id,
                "dataset_version": f"v{resolved_ver}",
                "read_only": True,
                "mutated": False,
                "eda": eda_dict,
            }
        )
    except Exception as exc:
        logger.warning(f"[mcp:run_eda] error for {dataset_id}: {exc}")
        return _error_envelope(
            tool_name="run_eda",
            error_code="execution_failed",
            message=str(exc),
            dataset_id=dataset_id,
            dataset_version=f"v{resolved_ver}",
        )


@mcp_server.tool(
    name="detect_anomalies",
    description=(
        "Read-only outlier and anomaly detection via AnomalyDetector "
        "(IQR, Z-score, and Isolation Forest)."
    ),
    annotations=_make_annotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def detect_anomalies(
    dataset_id: str,
    dataset_version: Optional[str] = None,
    authorized_dataset_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Run read-only anomaly detection on an authorized dataset."""
    access_err = _check_access(
        tool_name="detect_anomalies",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        authorized_dataset_ids=authorized_dataset_ids,
    )
    if access_err is not None:
        return access_err

    file_path, resolved_ver, path_err = _resolve_dataset_file(
        tool_name="detect_anomalies",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )
    if path_err is not None or file_path is None:
        return path_err  # type: ignore[return-value]

    try:
        with contextlib.redirect_stdout(sys.stderr):
            df = load_dataframe(str(file_path))
            anomalies = AnomalyDetector().detect(df)
        return _sanitize_mcp_output(
            {
                "status": "ok",
                "tool": "detect_anomalies",
                "dataset_id": dataset_id,
                "dataset_version": f"v{resolved_ver}",
                "read_only": True,
                "mutated": False,
                "anomalies": anomalies,
            }
        )
    except Exception as exc:
        logger.warning(f"[mcp:detect_anomalies] error for {dataset_id}: {exc}")
        return _error_envelope(
            tool_name="detect_anomalies",
            error_code="execution_failed",
            message=str(exc),
            dataset_id=dataset_id,
            dataset_version=f"v{resolved_ver}",
        )


@mcp_server.tool(
    name="propose_cleaning_plan",
    description=(
        "Non-mutating dry-run cleaning planner. Evaluates requested operations "
        "through detect_risky_operation and flags destructive/risky actions for "
        "HITL approval without modifying or creating dataset versions."
    ),
    annotations=_make_annotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def propose_cleaning_plan(
    dataset_id: str,
    operations: list[str],
    dataset_version: Optional[str] = None,
    authorized_dataset_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Dry-run proposal tool: NEVER calls apply_versioned_cleaning or save_versioned_dataframe.
    Always returns proposed actions + HITL `requires_human_approval` flag.
    """
    access_err = _check_access(
        tool_name="propose_cleaning_plan",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        authorized_dataset_ids=authorized_dataset_ids,
    )
    if access_err is not None:
        return access_err

    if not isinstance(operations, list) or not operations:
        return _error_envelope(
            tool_name="propose_cleaning_plan",
            error_code="invalid_operations",
            message="operations must be a non-empty list of cleaning operation strings.",
            dataset_id=dataset_id,
            dataset_version=dataset_version,
        )

    file_path, resolved_ver, path_err = _resolve_dataset_file(
        tool_name="propose_cleaning_plan",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )
    if path_err is not None or file_path is None:
        return path_err  # type: ignore[return-value]

    try:
        with contextlib.redirect_stdout(sys.stderr):
            df = load_dataframe(str(file_path))
            meta = sanitize_schema_metadata(
                DatasetContextManager._build(df, str(file_path))
            )
            schema_columns = meta.get("columns", [])
            row_count = int(meta.get("rows", len(df)))

            proposed_actions: list[dict[str, Any]] = []
            risky_operations: list[str] = []
            safe_operations: list[str] = []

            for raw_op in operations:
                op_text = str(raw_op or "").strip()
                if not op_text:
                    continue
                risky = detect_risky_operation(
                    question=op_text,
                    schema_columns=schema_columns,
                    row_count=row_count,
                )
                if risky is not None:
                    risky_operations.append(op_text)
                    proposed_actions.append(
                        {
                            **risky,
                            "requires_human_approval": True,
                            "target_version_if_approved": f"v{resolved_ver + 1}",
                        }
                    )
                else:
                    safe_operations.append(op_text)
                    proposed_actions.append(
                        {
                            "action_type": "non_destructive_inspection",
                            "risk_category": "none",
                            "risk_level": "low",
                            "description": f"Safe read-only/preview operation: {op_text}",
                            "creates_versioned_copy": False,
                            "requires_human_approval": False,
                            "requested_prompt": op_text,
                        }
                    )

        requires_hitl = len(risky_operations) > 0
        return _sanitize_mcp_output(
            {
                "status": "ok",
                "tool": "propose_cleaning_plan",
                "dataset_id": dataset_id,
                "dataset_version": f"v{resolved_ver}",
                "dry_run": True,
                "read_only": True,
                "mutated": False,
                "requires_human_approval": requires_hitl,
                "risky_operations": risky_operations,
                "safe_operations": safe_operations,
                "proposed_actions": proposed_actions,
                "next_step": (
                    "Submit proposed_actions to the LangGraph HITL approval gate "
                    "(interrupt / Command(resume='approved')) before executing."
                    if requires_hitl
                    else "No risky operations detected; safe to inspect."
                ),
            }
        )
    except Exception as exc:
        logger.warning(f"[mcp:propose_cleaning_plan] error for {dataset_id}: {exc}")
        return _error_envelope(
            tool_name="propose_cleaning_plan",
            error_code="execution_failed",
            message=str(exc),
            dataset_id=dataset_id,
            dataset_version=f"v{resolved_ver}",
        )


def main() -> None:
    """Run the Analytics MCP server over stdio transport."""
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
