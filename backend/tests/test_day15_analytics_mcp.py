"""
Day 15 (Track B: MCP Server & Client Integration) verification tests.

Covers:
  1. Namespace safety (PyPI `mcp` SDK is not shadowed by `backend/app/mcp`)
  2. Real stdio `AnalyticsMCPClient` <-> `analytics_mcp_server.py` tool discovery & annotations
  3. Authorized read-only calls on `dataset_id` and `dataset_version` (`v0` and `v1`)
  4. Dry-run `propose_cleaning_plan` flagging risky operations for HITL without mutating files
  5. ACL & path-traversal rejection + zero DataFrame/credential leakage + audit logging
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.mcp.analytics_mcp_client import AnalyticsMCPClient


@pytest.fixture
def mcp_storage(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a temporary dataset storage directory with v0 and v1 CSV files."""
    np.random.seed(15)
    n = 30
    df_v0 = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [22.0 + (i % 15) for i in range(n - 2)] + [None, 135.0],
            "Cabin": [None if i % 2 == 0 else f"C{i}" for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    v0_path = tmp_path / "ds_titanic.csv"
    df_v0.to_csv(v0_path, index=False)

    versions_dir = tmp_path / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    df_v1 = df_v0.drop(columns=["Cabin"]).copy()
    v1_path = versions_dir / "ds_titanic_v1.csv"
    df_v1.to_csv(v1_path, index=False)

    return tmp_path, v0_path, v1_path


def test_mcp_namespace_does_not_shadow_pypi_sdk():
    import mcp
    import app.mcp as local_mcp

    pypi_path = str(Path(mcp.__file__).resolve())
    local_path = str(Path(local_mcp.__file__).resolve())
    assert pypi_path != local_path
    assert "site-packages" in pypi_path or "dist-packages" in pypi_path


@pytest.mark.asyncio
async def test_mcp_stdio_tool_discovery_and_annotations(mcp_storage):
    storage_dir, _, _ = mcp_storage
    async with AnalyticsMCPClient(
        python_executable=sys.executable,
        datasets_dir=str(storage_dir),
        authorized_dataset_ids=["ds_titanic"],
        timeout_seconds=30.0,
    ) as client:
        tools = await client.list_tools()

    by_name = {t["name"]: t for t in tools}
    assert set(by_name.keys()) == {
        "profile_dataset",
        "run_eda",
        "detect_anomalies",
        "propose_cleaning_plan",
    }

    for ro_tool in ("profile_dataset", "run_eda", "detect_anomalies"):
        ann = by_name[ro_tool]["annotations"]
        assert ann is not None
        assert ann["read_only_hint"] is True
        assert ann["destructive_hint"] is False
        assert ann["idempotent_hint"] is True

    plan_ann = by_name["propose_cleaning_plan"]["annotations"]
    assert plan_ann is not None
    assert plan_ann["destructive_hint"] is False
    assert plan_ann["idempotent_hint"] is True


@pytest.mark.asyncio
async def test_mcp_authorized_readonly_calls_across_versions(mcp_storage):
    storage_dir, v0_path, v1_path = mcp_storage
    v0_bytes = v0_path.read_bytes()
    v1_bytes = v1_path.read_bytes()

    async with AnalyticsMCPClient(
        python_executable=sys.executable,
        datasets_dir=str(storage_dir),
        authorized_dataset_ids=["ds_titanic"],
        timeout_seconds=30.0,
    ) as client:
        prof_v0 = await client.profile_dataset(
            "ds_titanic", authorized_dataset_ids=["ds_titanic"]
        )
        prof_v1 = await client.profile_dataset(
            "ds_titanic",
            dataset_version="v1",
            authorized_dataset_ids=["ds_titanic"],
        )
        eda_res = await client.run_eda(
            "ds_titanic", authorized_dataset_ids=["ds_titanic"]
        )
        anom_res = await client.detect_anomalies(
            "ds_titanic", authorized_dataset_ids=["ds_titanic"]
        )

        assert len(client.audit_log) == 4

    assert prof_v0["status"] == "ok"
    assert prof_v0["read_only"] is True
    assert prof_v0["mutated"] is False
    assert prof_v0["profile"]["rows"] == 30
    assert prof_v0["profile"]["cols"] == 5

    # v1 dropped Cabin -> 4 columns
    assert prof_v1["status"] == "ok"
    assert prof_v1["dataset_version"] == "v1"
    assert prof_v1["profile"]["cols"] == 4

    assert eda_res["status"] == "ok"
    assert eda_res["eda"]["task_type"] == "classification"
    assert eda_res["eda"]["target_candidate"] == "Survived"

    assert anom_res["status"] == "ok"
    assert "Age" in anom_res["anomalies"]["iqr"]

    # Ensure zero credential/DataFrame leakage and files untouched
    serialized = json.dumps([prof_v0, prof_v1, eda_res, anom_res]).lower()
    for forbidden in ("groq_api_key", "database_url", "secret_key"):
        assert forbidden not in serialized
    assert v0_path.read_bytes() == v0_bytes
    assert v1_path.read_bytes() == v1_bytes


@pytest.mark.asyncio
async def test_mcp_propose_cleaning_plan_dry_run_flags_hitl_without_mutation(
    mcp_storage,
):
    storage_dir, v0_path, v1_path = mcp_storage
    v0_bytes = v0_path.read_bytes()
    v1_bytes = v1_path.read_bytes()

    async with AnalyticsMCPClient(
        python_executable=sys.executable,
        datasets_dir=str(storage_dir),
        authorized_dataset_ids=["ds_titanic"],
        timeout_seconds=30.0,
    ) as client:
        plan = await client.propose_cleaning_plan(
            "ds_titanic",
            operations=[
                "Drop column Cabin",
                "Drop rows with missing Age",
                "Inspect summary",
            ],
            authorized_dataset_ids=["ds_titanic"],
        )

    assert plan["status"] == "ok"
    assert plan["dry_run"] is True
    assert plan["mutated"] is False
    assert plan["requires_human_approval"] is True
    assert "Drop column Cabin" in plan["risky_operations"]
    assert "Drop rows with missing Age" in plan["risky_operations"]
    assert "Inspect summary" in plan["safe_operations"]

    # No v2 file should be created and existing files remain byte-for-byte identical
    assert not (storage_dir / "versions" / "ds_titanic_v2.csv").exists()
    assert v0_path.read_bytes() == v0_bytes
    assert v1_path.read_bytes() == v1_bytes


@pytest.mark.asyncio
async def test_mcp_access_control_and_validation_rejections(mcp_storage):
    storage_dir, _, _ = mcp_storage
    async with AnalyticsMCPClient(
        python_executable=sys.executable,
        datasets_dir=str(storage_dir),
        authorized_dataset_ids=["ds_titanic"],
        timeout_seconds=30.0,
    ) as client:
        # 1. Path traversal attempt
        traversal = await client.profile_dataset("../secret_file")
        assert traversal["status"] == "error"
        assert traversal["error_code"] == "invalid_dataset_id"

        # 2. Unauthorized dataset_id via server ACL
        unauth_server = await client.run_eda("other_dataset")
        assert unauth_server["status"] == "error"
        assert unauth_server["error_code"] == "access_denied"

        # 3. Empty authorized_dataset_ids=[] denies access even for ds_titanic
        empty_acl = await client.detect_anomalies(
            "ds_titanic", authorized_dataset_ids=[]
        )
        assert empty_acl["status"] == "error"
        assert empty_acl["error_code"] == "access_denied"

        # 4. Invalid dataset_version rejected cleanly
        bad_ver = await client.profile_dataset(
            "ds_titanic",
            dataset_version="../../etc",
            authorized_dataset_ids=["ds_titanic"],
        )
        assert bad_ver["status"] == "error"
        assert bad_ver["error_code"] == "invalid_dataset_version"
