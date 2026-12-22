"""
Day 15 (Track B: MCP Server & Client Integration) Benchmark Script.

Runs end-to-end stdio MCP verification across 4 scenarios:
  1. Tool discovery & ToolAnnotations verification
  2. Authorized read-only calls (`profile_dataset`, `run_eda`, `detect_anomalies`) + versions
  3. Dry-run `propose_cleaning_plan` flagging risky ops for HITL without mutating versions
  4. Access-control & input-validation rejections (unauthorized ID, path traversal, empty ACL)

Saves results to `<repo_root>/scratch/benchmark_day15_analytics_mcp.json`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.mcp.analytics_mcp_client import AnalyticsMCPClient  # noqa: E402


def _seed_sample_storage(base_dir: Path) -> tuple[Path, Path]:
    np.random.seed(15)
    n = 30
    df_v0 = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [23.0 + (i % 12) for i in range(n - 2)] + [None, 132.0],
            "Cabin": [None if i % 2 == 0 else f"C{i}" for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    v0_path = base_dir / "ds_sample.csv"
    df_v0.to_csv(v0_path, index=False)

    versions_dir = base_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    v1_path = versions_dir / "ds_sample_v1.csv"
    df_v0.drop(columns=["Cabin"]).to_csv(v1_path, index=False)
    return v0_path, v1_path


async def _run_benchmark_async() -> dict:
    started = time.time()
    results: dict = {"day": 15, "track": "B", "scenarios": {}}

    with tempfile.TemporaryDirectory() as tmp:
        storage_dir = Path(tmp)
        v0_path, v1_path = _seed_sample_storage(storage_dir)
        v0_bytes = v0_path.read_bytes()
        v1_bytes = v1_path.read_bytes()

        async with AnalyticsMCPClient(
            python_executable=sys.executable,
            datasets_dir=str(storage_dir),
            authorized_dataset_ids=["ds_sample"],
            timeout_seconds=30.0,
        ) as client:
            # 1. Tool discovery
            tools = await client.list_tools()
            tool_names = [t["name"] for t in tools]
            results["scenarios"]["1_tool_discovery"] = {
                "passed": set(tool_names)
                == {
                    "profile_dataset",
                    "run_eda",
                    "detect_anomalies",
                    "propose_cleaning_plan",
                },
                "tools": tools,
            }

            # 2. Authorized read-only calls across versions
            prof_v0 = await client.profile_dataset(
                "ds_sample", authorized_dataset_ids=["ds_sample"]
            )
            prof_v1 = await client.profile_dataset(
                "ds_sample", dataset_version="v1", authorized_dataset_ids=["ds_sample"]
            )
            eda = await client.run_eda(
                "ds_sample", authorized_dataset_ids=["ds_sample"]
            )
            anomalies = await client.detect_anomalies(
                "ds_sample", authorized_dataset_ids=["ds_sample"]
            )

            results["scenarios"]["2_authorized_readonly_calls"] = {
                "passed": (
                    prof_v0.get("status") == "ok"
                    and prof_v1.get("status") == "ok"
                    and prof_v0["profile"]["cols"] == 5
                    and prof_v1["profile"]["cols"] == 4
                    and eda.get("status") == "ok"
                    and anomalies.get("status") == "ok"
                ),
                "v0_shape": [prof_v0["profile"]["rows"], prof_v0["profile"]["cols"]],
                "v1_shape": [prof_v1["profile"]["rows"], prof_v1["profile"]["cols"]],
                "eda_task_type": eda["eda"]["task_type"],
                "eda_target": eda["eda"]["target_candidate"],
                "iqr_columns": list(anomalies["anomalies"]["iqr"].keys()),
            }

            # 3. Dry-run cleaning proposal (non-mutating HITL gate)
            plan = await client.propose_cleaning_plan(
                "ds_sample",
                operations=["Drop column Cabin", "Drop rows with missing Age"],
                authorized_dataset_ids=["ds_sample"],
            )
            no_v2_created = not (storage_dir / "versions" / "ds_sample_v2.csv").exists()
            files_unchanged = (
                v0_path.read_bytes() == v0_bytes and v1_path.read_bytes() == v1_bytes
            )
            results["scenarios"]["3_dry_run_cleaning_proposal"] = {
                "passed": (
                    plan.get("status") == "ok"
                    and plan.get("dry_run") is True
                    and plan.get("mutated") is False
                    and plan.get("requires_human_approval") is True
                    and no_v2_created
                    and files_unchanged
                ),
                "requires_human_approval": plan.get("requires_human_approval"),
                "risky_operations": plan.get("risky_operations"),
                "mutated": plan.get("mutated"),
                "files_unchanged": files_unchanged,
            }

            # 4. Access-control & path-traversal rejections
            bad_id = await client.profile_dataset("../etc/passwd")
            unauth = await client.run_eda("unauthorized_ds")
            empty_acl = await client.detect_anomalies(
                "ds_sample", authorized_dataset_ids=[]
            )
            results["scenarios"]["4_access_control_rejection"] = {
                "passed": (
                    bad_id.get("error_code") == "invalid_dataset_id"
                    and unauth.get("error_code") == "access_denied"
                    and empty_acl.get("error_code") == "access_denied"
                ),
                "invalid_dataset_id_error": bad_id.get("error_code"),
                "unauthorized_error": unauth.get("error_code"),
                "empty_acl_error": empty_acl.get("error_code"),
            }
            results["audit_log_entries"] = len(client.audit_log)

    results["all_passed"] = all(s["passed"] for s in results["scenarios"].values())
    results["duration_ms"] = round((time.time() - started) * 1000.0, 2)

    out_path = REPO_ROOT / "scratch" / "benchmark_day15_analytics_mcp.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> int:
    summary = asyncio.run(_run_benchmark_async())
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
