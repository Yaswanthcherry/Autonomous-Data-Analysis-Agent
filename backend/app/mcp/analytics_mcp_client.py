"""
Analytics Agent MCP Client (Day 15 — Track B).

Connects to `analytics_mcp_server.py` over `stdio_client` + `ClientSession`,
supports both `mcp` 2.x (snake_case) and 1.x (camelCase) tool schemas/annotations,
enforces bounded timeouts, and maintains a structured audit log.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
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

from mcp.client.session import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

_DEFAULT_SERVER_SCRIPT = str(_THIS_FILE.parent / "analytics_mcp_server.py")


def _get_attr(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first matching attribute or dict key across mcp 2.x/1.x schemas."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _normalize_tool_descriptor(tool: Any) -> dict[str, Any]:
    """Normalize `mcp.types.Tool` across mcp 2.x (snake_case) and 1.x (camelCase)."""
    ann = _get_attr(tool, "annotations")
    annotations = None
    if ann is not None:
        annotations = {
            "read_only_hint": bool(
                _get_attr(ann, "read_only_hint", "readOnlyHint", default=False)
            ),
            "destructive_hint": bool(
                _get_attr(ann, "destructive_hint", "destructiveHint", default=False)
            ),
            "idempotent_hint": bool(
                _get_attr(ann, "idempotent_hint", "idempotentHint", default=False)
            ),
            "open_world_hint": bool(
                _get_attr(ann, "open_world_hint", "openWorldHint", default=False)
            ),
        }
    return {
        "name": _get_attr(tool, "name", default=""),
        "description": _get_attr(tool, "description", default=""),
        "input_schema": _get_attr(tool, "input_schema", "inputSchema", default={}),
        "annotations": annotations,
    }


def _extract_call_payload(result: Any) -> dict[str, Any]:
    """Extract JSON payload cleanly from `CallToolResult` (mcp 2.x and 1.x)."""
    is_error = bool(_get_attr(result, "is_error", "isError", default=False))
    structured = _get_attr(result, "structured_content", "structuredContent")
    if isinstance(structured, dict):
        if (
            "result" in structured
            and len(structured) == 1
            and isinstance(structured["result"], dict)
        ):
            payload = dict(structured["result"])
        else:
            payload = dict(structured)
        if is_error and "status" not in payload:
            payload["status"] = "error"
        return payload

    content = _get_attr(result, "content", default=[]) or []
    texts: list[str] = []
    for item in content:
        text = _get_attr(item, "text")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())

    combined = "\n".join(texts)
    if combined:
        try:
            parsed = json.loads(combined)
            if isinstance(parsed, dict):
                if is_error and "status" not in parsed:
                    parsed["status"] = "error"
                return parsed
            return {"status": "error" if is_error else "ok", "value": parsed}
        except json.JSONDecodeError:
            return {
                "status": "error" if is_error else "ok",
                "message": combined,
            }

    return {
        "status": "error" if is_error else "ok",
        "message": "Tool returned empty content.",
    }


class AnalyticsMCPClient:
    """
    Async stdio MCP client for `Analytics-Agent-Tools`.

    Features:
      - Launches `analytics_mcp_server.py` over clean stdio transport
      - Dual `mcp` 2.x / 1.x tool schema & annotation parsing
      - Bounded operation timeouts (`timeout_seconds`)
      - Structured error envelopes + in-memory `audit_log`
    """

    def __init__(
        self,
        *,
        python_executable: Optional[str] = None,
        server_script: Optional[str] = None,
        datasets_dir: Optional[str] = None,
        authorized_dataset_ids: Optional[list[str]] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.server_script = server_script or _DEFAULT_SERVER_SCRIPT
        self.datasets_dir = datasets_dir
        self.authorized_dataset_ids = authorized_dataset_ids
        self.timeout_seconds = float(timeout_seconds)

        self._exit_stack: Optional[AsyncExitStack] = None
        self._session: Optional[ClientSession] = None
        self.audit_log: list[dict[str, Any]] = []

    async def __aenter__(self) -> "AnalyticsMCPClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._session is not None:
            return

        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{_BACKEND_DIR}{os.pathsep}{existing_pp}" if existing_pp else _BACKEND_DIR
        )
        if self.datasets_dir:
            env["ANALYTICS_MCP_DATASETS_DIR"] = str(self.datasets_dir)
        if self.authorized_dataset_ids is not None:
            env["MCP_AUTHORIZED_DATASET_IDS"] = ",".join(self.authorized_dataset_ids)

        params = StdioServerParameters(
            command=self.python_executable,
            args=[self.server_script],
            env=env,
            cwd=_BACKEND_DIR,
        )

        stack = AsyncExitStack()
        try:
            read_stream, write_stream = await asyncio.wait_for(
                stack.enter_async_context(stdio_client(params)),
                timeout=self.timeout_seconds,
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await asyncio.wait_for(session.initialize(), timeout=self.timeout_seconds)
            self._exit_stack = stack
            self._session = session
        except Exception:
            await stack.aclose()
            raise

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self._session = None

    async def list_tools(self) -> list[dict[str, Any]]:
        session = self._require_session()
        started = time.perf_counter()
        res = await asyncio.wait_for(session.list_tools(), timeout=self.timeout_seconds)
        raw_tools = _get_attr(res, "tools", default=[]) or []
        normalized = [_normalize_tool_descriptor(t) for t in raw_tools]
        self.audit_log.append(
            {
                "action": "list_tools",
                "tool_count": len(normalized),
                "tool_names": [t["name"] for t in normalized],
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "status": "ok",
            }
        )
        return normalized

    async def call_tool(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        session = self._require_session()
        args = dict(arguments or {})
        started = time.perf_counter()
        try:
            raw_result = await asyncio.wait_for(
                session.call_tool(name, arguments=args),
                timeout=self.timeout_seconds,
            )
            payload = _extract_call_payload(raw_result)
        except asyncio.TimeoutError:
            payload = {
                "status": "error",
                "tool": name,
                "error_code": "timeout",
                "message": f"MCP tool '{name}' timed out after {self.timeout_seconds}s.",
            }
        except Exception as exc:
            payload = {
                "status": "error",
                "tool": name,
                "error_code": "client_call_error",
                "message": str(exc),
            }

        self.audit_log.append(
            {
                "action": "call_tool",
                "tool": name,
                "dataset_id": args.get("dataset_id"),
                "dataset_version": args.get("dataset_version"),
                "status": payload.get("status", "unknown"),
                "error_code": payload.get("error_code"),
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }
        )
        return payload

    async def profile_dataset(
        self,
        dataset_id: str,
        *,
        dataset_version: Optional[str] = None,
        authorized_dataset_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"dataset_id": dataset_id}
        if dataset_version is not None:
            args["dataset_version"] = dataset_version
        if authorized_dataset_ids is not None:
            args["authorized_dataset_ids"] = authorized_dataset_ids
        return await self.call_tool("profile_dataset", args)

    async def run_eda(
        self,
        dataset_id: str,
        *,
        dataset_version: Optional[str] = None,
        authorized_dataset_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"dataset_id": dataset_id}
        if dataset_version is not None:
            args["dataset_version"] = dataset_version
        if authorized_dataset_ids is not None:
            args["authorized_dataset_ids"] = authorized_dataset_ids
        return await self.call_tool("run_eda", args)

    async def detect_anomalies(
        self,
        dataset_id: str,
        *,
        dataset_version: Optional[str] = None,
        authorized_dataset_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"dataset_id": dataset_id}
        if dataset_version is not None:
            args["dataset_version"] = dataset_version
        if authorized_dataset_ids is not None:
            args["authorized_dataset_ids"] = authorized_dataset_ids
        return await self.call_tool("detect_anomalies", args)

    async def propose_cleaning_plan(
        self,
        dataset_id: str,
        operations: list[str],
        *,
        dataset_version: Optional[str] = None,
        authorized_dataset_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"dataset_id": dataset_id, "operations": operations}
        if dataset_version is not None:
            args["dataset_version"] = dataset_version
        if authorized_dataset_ids is not None:
            args["authorized_dataset_ids"] = authorized_dataset_ids
        return await self.call_tool("propose_cleaning_plan", args)

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError(
                "AnalyticsMCPClient is not connected. Use `async with AnalyticsMCPClient(...)` "
                "or call `await client.connect()` first."
            )
        return self._session
