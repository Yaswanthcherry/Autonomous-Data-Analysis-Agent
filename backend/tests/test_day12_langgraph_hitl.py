"""
Day 12 verification tests:
  (a) Multi-turn dataset context retention across follow-up queries
  (b) Strict session isolation between two different thread_ids
  (c) Workflow interruption before destructive cleaning / risky operations
  (d) Successful resumption after Command(resume="approved") and safe abort on "rejected"
  (e) Versioned dataset copies (original dataset never mutated) & FastAPI HITL endpoints
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.memory.analysis_memory import AnalysisMemory, sanitize_schema_metadata
from app.orchestration.checkpointing import (
    build_thread_config,
    build_thread_id,
    create_checkpointer,
    reset_checkpointer,
    validate_thread_ownership,
)
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)

# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def titanic_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6],
            "Survived": [0, 1, 1, 1, 0, 0],
            "Pclass": [3, 1, 3, 1, 3, 2],
            "Sex": ["male", "female", "female", "female", "male", "male"],
            "Age": [22.0, 38.0, 26.0, 35.0, None, 40.0],
            "Cabin": [None, "C85", None, "C123", None, None],
            "Email": [
                "a@example.com",
                "b@example.com",
                "c@example.com",
                "d@example.com",
                "e@example.com",
                "f@example.com",
            ],
        }
    )
    p = tmp_path / "titanic.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def sales_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame(
        {
            "OrderId": [101, 102, 103, 104],
            "Region": ["East", "West", "East", "West"],
            "Revenue": [100.0, 250.0, 150.0, 300.0],
        }
    )
    p = tmp_path / "sales.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def isolated_runner():
    memory = AnalysisMemory()
    checkpointer = MemorySaver()
    return AnalysisWorkflowRunner(memory=memory, checkpointer=checkpointer)


# ── Checkpointing & Thread Scoping Tests ───────────────────────────────────────


def test_checkpointing_memory_saver_and_postgres_hook():
    reset_checkpointer()
    saver = create_checkpointer(backend="memory")
    assert isinstance(saver, MemorySaver)

    with pytest.raises(ValueError, match="CHECKPOINTER_POSTGRES_URI"):
        create_checkpointer(backend="postgres", postgres_uri="")


def test_thread_id_scoping_and_ownership():
    tid_a = build_thread_id("sess-1", user_id="user-1")
    tid_b = build_thread_id("sess-2", user_id="user-1")
    tid_other = build_thread_id("sess-1", user_id="user-2")

    assert tid_a != tid_b
    assert tid_a != tid_other

    validate_thread_ownership(tid_a, user_id="user-1")
    with pytest.raises(PermissionError):
        validate_thread_ownership(tid_a, user_id="user-2")

    with pytest.raises(ValueError):
        build_thread_config(session_id="   ")


def test_sanitize_schema_metadata_never_retains_raw_rows():
    dirty = {
        "rows": 6,
        "cols": 2,
        "raw_rows": [{"a": 1}],
        "sample_rows": [{"a": 1}],
        "columns": [
            {
                "name": "Age",
                "dtype": "float64",
                "kind": "numeric",
                "null_count": 1,
                "stats": {"mean": 32.2, "raw_data": [22, 38]},
            }
        ],
    }
    clean = sanitize_schema_metadata(dirty)
    assert "raw_rows" not in clean
    assert "sample_rows" not in clean
    assert "raw_data" not in clean["columns"][0]["stats"]
    assert clean["columns"][0]["stats"]["mean"] == 32.2


# ── (a) Multi-turn Dataset Context Retention ───────────────────────────────────


def test_multiturn_followup_context_retention(
    titanic_csv: Path, isolated_runner: AnalysisWorkflowRunner
):
    # Turn 1: Initial question with dataset bound to session
    r1 = run_workflow_turn(
        session_id="sess-titanic",
        question="What is the survival rate?",
        dataset_id="ds-titanic",
        file_path=str(titanic_csv),
        file_type="csv",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r1["status"] == "completed"
    assert "50.00%" in r1["answer"]
    assert r1["data"]["target_column"] == "Survived"

    # Turn 2: Follow-up omitting dataset_id & file_path — resolved via AnalysisMemory
    r2 = run_workflow_turn(
        session_id="sess-titanic",
        question="Now compare survival by gender",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r2["status"] == "completed"
    assert "Sex" in r2["answer"]
    assert "female" in r2["answer"].lower()
    assert "male" in r2["answer"].lower()
    assert "100.00%" in r2["answer"]
    assert "0.00%" in r2["answer"]
    assert r2["data"]["group_column"] == "Sex"

    # Turn 3: "Visualize the results" — resolves prior grouped comparison into Plotly JSON
    r3 = run_workflow_turn(
        session_id="sess-titanic",
        question="Visualize the results",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r3["status"] == "completed"
    assert len(r3["charts"]) == 1
    chart = r3["charts"][0]
    assert chart["chart_type"] == "bar"
    assert chart["plotly_json"]["data"][0]["x"] == ["female", "male"]
    assert chart["plotly_json"]["data"][0]["y"] == [100.0, 0.0]

    # Verify memory tracked 3 compact turns without raw dataset dumps
    mem_state = isolated_runner.memory.get("sess-titanic", user_id="u-1")
    assert mem_state is not None
    assert mem_state.active_dataset_id == "ds-titanic"
    assert len(mem_state.analytical_history) == 3
    assert "raw_rows" not in mem_state.schema_metadata


# ── (b) Strict Session Isolation Between Different thread_ids ──────────────────


def test_strict_session_isolation_between_threads(
    titanic_csv: Path,
    sales_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    # Session A uses Titanic
    res_a1 = run_workflow_turn(
        session_id="session-alpha",
        question="What is the survival rate?",
        dataset_id="ds-titanic",
        file_path=str(titanic_csv),
        file_type="csv",
        user_id="user-1",
        runner=isolated_runner,
    )
    # Session B uses Sales
    res_b1 = run_workflow_turn(
        session_id="session-beta",
        question="What is the mean of Revenue?",
        dataset_id="ds-sales",
        file_path=str(sales_csv),
        file_type="csv",
        user_id="user-1",
        runner=isolated_runner,
    )

    assert res_a1["thread_id"] != res_b1["thread_id"]
    assert "50.00%" in res_a1["answer"]
    assert "200" in res_b1["answer"]

    # Follow-up on Session B must NOT leak Titanic's Survived/Sex columns
    res_b2 = run_workflow_turn(
        session_id="session-beta",
        question="What are the column names?",
        user_id="user-1",
        runner=isolated_runner,
    )
    assert "Revenue" in res_b2["answer"]
    assert "Survived" not in res_b2["answer"]

    # Checkpointer state snapshots are completely isolated per thread_id
    graph = isolated_runner.get_graph()
    snap_a = graph.get_state(
        build_thread_config(session_id="session-alpha", user_id="user-1")
    )
    snap_b = graph.get_state(
        build_thread_config(session_id="session-beta", user_id="user-1")
    )
    assert snap_a.values["dataset_id"] == "ds-titanic"
    assert snap_b.values["dataset_id"] == "ds-sales"


# ── (c) & (d) HITL Interruption, Approval Resume, Rejection Abort & Versioning ──


def test_hitl_interrupt_before_destructive_cleaning_and_resume_approved(
    titanic_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    original_bytes = titanic_csv.read_bytes()

    # Request dropping a column -> MUST pause on interrupt()
    paused = run_workflow_turn(
        session_id="sess-hitl-approve",
        question="Drop column Cabin from the dataset",
        dataset_id="ds-titanic",
        file_path=str(titanic_csv),
        file_type="csv",
        user_id="u-hitl",
        runner=isolated_runner,
    )
    assert paused["status"] == "pending_approval"
    assert paused["thread_id"] == "user:u-hitl:session:sess-hitl-approve"
    assert paused["proposed_action"] is not None
    assert paused["proposed_action"]["action_type"] == "drop_columns"
    assert "Cabin" in paused["proposed_action"]["target_columns"]
    assert paused["proposed_action"]["creates_versioned_copy"] is True

    # Original file must still be untouched while paused
    assert titanic_csv.read_bytes() == original_bytes

    # Resume with Command(resume="approved") on exact thread_id
    resumed = resume_workflow_turn(
        thread_id=paused["thread_id"],
        decision="approved",
        user_id="u-hitl",
        runner=isolated_runner,
    )
    assert resumed["status"] == "completed"
    assert resumed["dataset_version"] == 1
    versioned_path = Path(resumed["data"]["versioned_file_path"])
    assert versioned_path.exists()
    assert versioned_path != titanic_csv

    # Original dataset MUST remain completely unmutated
    assert titanic_csv.read_bytes() == original_bytes
    orig_df = pd.read_csv(titanic_csv)
    assert "Cabin" in orig_df.columns

    # Versioned copy has Cabin removed
    new_df = pd.read_csv(versioned_path)
    assert "Cabin" not in new_df.columns
    assert len(new_df) == len(orig_df)


def test_hitl_interrupt_and_safe_abort_on_rejected(
    titanic_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    original_bytes = titanic_csv.read_bytes()

    paused = run_workflow_turn(
        session_id="sess-hitl-reject",
        question="Drop rows with missing values",
        dataset_id="ds-titanic",
        file_path=str(titanic_csv),
        file_type="csv",
        user_id="u-hitl",
        runner=isolated_runner,
    )
    assert paused["status"] == "pending_approval"
    assert paused["proposed_action"]["action_type"] == "drop_missing_rows"

    resumed = resume_workflow_turn(
        thread_id=paused["thread_id"],
        decision="rejected",
        user_id="u-hitl",
        runner=isolated_runner,
    )
    assert resumed["status"] == "rejected"
    assert "rejected" in resumed["answer"].lower()
    assert resumed["dataset_version"] == 0
    assert titanic_csv.read_bytes() == original_bytes

    # No versioned file should have been created
    mem = isolated_runner.memory.get("sess-hitl-reject", user_id="u-hitl")
    assert mem is not None
    assert mem.active_version == 0
    assert len(mem.versions) == 1


@pytest.mark.parametrize(
    "prompt,expected_action",
    [
        ("Overwrite the original dataset with cleaned rows", "overwrite_dataset"),
        ("Train ML models on this dataset", "train_ml_models"),
        ("Export dataset to csv including Email", "export_sensitive_data"),
    ],
)
def test_hitl_gates_for_overwrite_ml_and_export(
    prompt: str,
    expected_action: str,
    titanic_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    res = run_workflow_turn(
        session_id=f"sess-{expected_action}",
        question=prompt,
        dataset_id="ds-titanic",
        file_path=str(titanic_csv),
        file_type="csv",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert res["status"] == "pending_approval"
    assert res["proposed_action"]["action_type"] == expected_action


def test_resume_rejects_cross_user_access(
    titanic_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    paused = run_workflow_turn(
        session_id="sess-private",
        question="Drop column Cabin",
        dataset_id="ds-titanic",
        file_path=str(titanic_csv),
        file_type="csv",
        user_id="owner-user",
        runner=isolated_runner,
    )
    assert paused["status"] == "pending_approval"

    with pytest.raises(PermissionError):
        resume_workflow_turn(
            thread_id=paused["thread_id"],
            decision="approved",
            user_id="attacker-user",
            runner=isolated_runner,
        )


def test_command_resume_direct_on_compiled_graph(
    titanic_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    """Explicitly verify LangGraph Command(resume=...) on the compiled graph."""
    graph = isolated_runner.get_graph()
    config = build_thread_config(session_id="direct-cmd-sess", user_id="u-direct")

    paused = graph.invoke(
        {
            "session_id": "direct-cmd-sess",
            "thread_id": config["configurable"]["thread_id"],
            "user_id": "u-direct",
            "dataset_id": "ds-titanic",
            "question": "Drop duplicates from dataset",
            "active_file_path": str(titanic_csv),
            "original_file_path": str(titanic_csv),
            "file_type": "csv",
        },
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="approved"), config=config)
    assert resumed["status"] == "completed"
    assert resumed["dataset_version"] == 1
    assert os.path.exists(resumed["active_file_path"])


# ── FastAPI Endpoint Integration Tests (Chat, Query, Agent HITL & Memory) ─────


@pytest.mark.asyncio
async def test_fastapi_endpoints_hitl_and_followup_memory(
    titanic_csv: Path, tmp_path: Path
):
    """
    Verify FastAPI /agent, /chat, and /query endpoints return `pending_approval`
    with `thread_id` + `proposed_action` on interrupt, and execute/abort cleanly
    on `Command(resume=...)` via their /resume endpoints.
    """
    from httpx import AsyncClient, ASGITransport
    from sqlalchemy.ext.asyncio import (
        create_async_engine,
        async_sessionmaker,
        AsyncSession,
    )
    from sqlalchemy.pool import StaticPool

    from core.database import Base, get_db
    from core.dependencies import get_current_user
    from main import app
    from models.analysis import AnalysisJob
    from models.dataset import Dataset
    from models.user import User
    from app.memory.analysis_memory import analysis_memory

    analysis_memory.reset_all()
    reset_checkpointer()

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SessionLocal = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    user_id = "user-api-1"
    dataset_id = "ds-api-1"
    job_id = "job-api-1"

    async with SessionLocal() as db:
        user = User(
            id=user_id,
            email="api@example.com",
            hashed_password="x",
            full_name="API User",
            role="analyst",
            is_active=True,
        )
        ds = Dataset(
            id=dataset_id,
            owner_id=user_id,
            filename="titanic.csv",
            original_name="titanic.csv",
            file_path=str(titanic_csv),
            file_size=1024,
            file_type="csv",
            status="analyzed",
        )
        job = AnalysisJob(
            id=job_id,
            dataset_id=dataset_id,
            status="completed",
            progress=100,
        )
        db.add_all([user, ds, job])
        await db.commit()

    async def _override_db():
        async with SessionLocal() as s:
            yield s

    async def _override_user():
        return User(
            id=user_id,
            email="api@example.com",
            hashed_password="x",
            full_name="API User",
            role="analyst",
            is_active=True,
        )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = _override_user

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            # 1. Multi-turn via /api/v1/agent/query
            r1 = await ac.post(
                "/api/v1/agent/query",
                json={
                    "session_id": "api-sess-1",
                    "dataset_id": dataset_id,
                    "question": "What is the survival rate?",
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["status"] == "completed"
            assert "50.00%" in d1["answer"]

            r2 = await ac.post(
                "/api/v1/agent/query",
                json={
                    "session_id": "api-sess-1",
                    "question": "Now compare survival by gender",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["status"] == "completed"
            assert "female" in d2["answer"].lower()

            # 2. HITL interrupt + approve via /api/v1/chat/{job_id}/message & /resume
            c1 = await ac.post(
                f"/api/v1/chat/{job_id}/message",
                json={"message": "Drop column Cabin", "session_id": "chat-sess-1"},
            )
            assert c1.status_code == 200
            cd1 = c1.json()
            assert cd1["status"] == "pending_approval"
            assert cd1["thread_id"] is not None
            assert cd1["proposed_action"]["action_type"] == "drop_columns"

            c2 = await ac.post(
                f"/api/v1/chat/{job_id}/resume",
                json={"thread_id": cd1["thread_id"], "decision": "approved"},
            )
            assert c2.status_code == 200
            cd2 = c2.json()
            assert cd2["status"] == "completed"
            assert cd2["dataset_version"] == 1

            # 3. HITL interrupt + reject via /api/v1/query/{job_id} & /resume
            q1 = await ac.post(
                f"/api/v1/query/{job_id}",
                json={
                    "question": "Drop rows with missing values",
                    "session_id": "query-sess-1",
                },
            )
            assert q1.status_code == 200
            qd1 = q1.json()
            assert qd1["status"] == "pending_approval"
            assert qd1["proposed_action"]["action_type"] == "drop_missing_rows"

            q2 = await ac.post(
                f"/api/v1/query/{job_id}/resume",
                json={"thread_id": qd1["thread_id"], "decision": "rejected"},
            )
            assert q2.status_code == 200
            qd2 = q2.json()
            assert qd2["status"] == "rejected"
            assert qd2["dataset_version"] == 0
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
