"""
Namespace-safe MCP integration package (`backend/app/mcp`).

Guards `sys.path` so `backend/app/` never shadows the PyPI `mcp` SDK
when `analytics_mcp_server.py` or `analytics_mcp_client.py` is executed directly.
"""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_pypi_mcp_importable() -> None:
    """
    Ensure `backend/` is on `sys.path` and `backend/app/` is NOT on `sys.path`
    so `import mcp` always resolves to the installed PyPI `mcp` SDK rather than
    `backend/app/mcp/`.
    """
    mcp_pkg_dir = Path(__file__).resolve().parent
    app_dir = str(mcp_pkg_dir.parent)
    mcp_dir_str = str(mcp_pkg_dir)
    backend_dir = str(mcp_pkg_dir.parent.parent)

    cleaned: list[str] = []
    for entry in sys.path:
        try:
            resolved = str(Path(entry).resolve()) if entry else ""
        except Exception:
            resolved = entry
        if resolved in (app_dir, mcp_dir_str):
            continue
        cleaned.append(entry)

    if backend_dir not in cleaned:
        cleaned.insert(0, backend_dir)

    sys.path[:] = cleaned


ensure_pypi_mcp_importable()
