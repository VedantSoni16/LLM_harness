"""Phase 1 tests: db helpers, ToolRegistry, shared args, offloading, and error handling."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.tools.db import (
    connect_ro,
    get_db_path,
    get_parquet_dir,
    normalize_symbol,
    set_db_path,
    set_parquet_dir,
)
from src.tools.registry import (
    FORBIDDEN_TOOL_ARGS,
    DateArg,
    RuntimeConfig,
    SideArg,
    StrategyIdArg,
    SymbolArg,
    ToolRegistry,
    default_registry,
    make_envelope,
    register_tool,
)


def assert_simulator_envelope(tool_name: str, envelope: dict) -> None:
    """Helper to verify any simulate_* tool returns historical_replay and limitations."""
    assert tool_name.startswith("simulate_")
    assert envelope.get("method") == "historical_replay"
    assert isinstance(envelope.get("limitations"), str) and len(envelope["limitations"]) > 0


def test_db_connect_ro_blocks_writes_and_path_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "test_ro.db"
    rw = sqlite3.connect(str(db_file))
    rw.execute("CREATE TABLE t (x INTEGER);")
    rw.execute("INSERT INTO t VALUES (1);")
    rw.commit()
    rw.close()

    set_db_path(db_file)
    try:
        assert get_db_path() == db_file
        ro = connect_ro()
        try:
            assert ro.execute("SELECT x FROM t").fetchone()["x"] == 1
            with pytest.raises(sqlite3.OperationalError):
                ro.execute("INSERT INTO t VALUES (2);")
        finally:
            ro.close()
    finally:
        set_db_path(None)

    monkeypatch.setenv("QUANT_JIT_DB_PATH", str(db_file))
    assert get_db_path() == db_file

    pq_dir = tmp_path / "pq"
    set_parquet_dir(pq_dir)
    try:
        assert get_parquet_dir() == pq_dir
    finally:
        set_parquet_dir(None)

    assert normalize_symbol("balamines") == "BALAMINES.NS"
    assert normalize_symbol("SIGACHI.NS") == "SIGACHI.NS"


def test_registration_duplicate_rejection_and_optional_schema_export() -> None:
    reg = ToolRegistry()

    @register_tool(
        domain="oms",
        examples=["Check dummy slippage for a strategy"],
        registry=reg,
    )
    def dummy_slippage_probe(
        strategy_id: StrategyIdArg,
        start_date: DateArg,
        end_date: DateArg,
        symbol: SymbolArg | None = None,
        side: SideArg | None = None,
    ) -> dict:
        """Return dummy slippage summary for a strategy."""
        return make_envelope(
            data={"strategy_id": strategy_id, "symbol": symbol, "side": side, "start_date": start_date, "end_date": end_date},
            n=10,
            ci=(1.0, 3.0),
            method="sqlite_query",
        )

    with pytest.raises(ValueError, match="Duplicate tool registration"):
        reg.register(dummy_slippage_probe, domain="oms")

    schemas = reg.export_schemas()
    assert len(schemas) == 1
    params = schemas[0]["function"]["parameters"]
    assert set(params["required"]) == {"strategy_id", "start_date", "end_date"}
    assert "symbol" in params["properties"] and "symbol" not in params["required"]
    assert "side" in params["properties"] and "side" not in params["required"]
    assert params.get("additionalProperties") is False

    # Forbidden args must never appear in schemas
    for schema in schemas:
        props = set(schema["function"]["parameters"]["properties"].keys())
        assert props.isdisjoint(FORBIDDEN_TOOL_ARGS)

    assert reg.estimate_schema_tokens() > 0

    docs = reg.get_retrieval_docs()
    assert len(docs) == 1
    assert "dummy_slippage_probe" in docs[0]["text"]
    assert "oms" in docs[0]["text"]

    # End-to-end execution
    res = reg.execute(
        "dummy_slippage_probe",
        {
            "strategy_id": "STATARB_MIDCAP_V1",
            "start_date": "2026-12-01",
            "end_date": "2026-12-14",
            "symbol": "balamines",
            "side": "buy",
        },
    )
    assert res["n"] == 10
    assert res["ci"] == (1.0, 3.0)
    assert res["data"]["symbol"] == "BALAMINES.NS"
    assert res["data"]["side"] == "BUY"


def test_make_envelope_default_method_is_none() -> None:
    env = make_envelope({"x": 1}, n=1)
    assert env["method"] is None
    assert env["limitations"] is None


def test_execute_error_types_never_raise() -> None:
    reg = ToolRegistry()

    @register_tool(domain="oms", registry=reg)
    def strict_tool(strategy_id: StrategyIdArg, start_date: DateArg, side: SideArg) -> dict:
        """Raise runtime error when strategy_id == BOOM."""
        if strategy_id == "BOOM":
            raise RuntimeError("simulated failure")
        return make_envelope({"ok": True}, n=1)

    err_unknown = reg.execute("nonexistent_tool", {})
    assert err_unknown["ok"] is False
    assert err_unknown["error"]["type"] == "unknown_tool"

    err_bad_date = reg.execute("strict_tool", {"strategy_id": "S1", "start_date": "2026-02-30", "side": "BUY"})
    assert err_bad_date["ok"] is False
    assert err_bad_date["error"]["type"] == "arg_validation"

    err_extra = reg.execute("strict_tool", {"strategy_id": "S1", "start_date": "2026-12-10", "side": "BUY", "extra": 1})
    assert err_extra["ok"] is False
    assert err_extra["error"]["type"] == "arg_validation"

    err_runtime = reg.execute("strict_tool", {"strategy_id": "BOOM", "start_date": "2026-12-10", "side": "SELL"})
    assert err_runtime["ok"] is False
    assert err_runtime["error"]["type"] == "tool_runtime"
    assert "simulated failure" in err_runtime["error"]["message"]


def test_offload_on_off_and_unique_call_ids(tmp_path: Path) -> None:
    reg = ToolRegistry(
        RuntimeConfig(
            offload_enabled=False,
            offload_threshold=150,
            run_id="test_run_1",
            workspace_dir=tmp_path,
        )
    )

    @register_tool(domain="l2", registry=reg)
    def large_rows_tool(n_rows: int) -> dict:
        """Return n_rows synthetic dicts."""
        rows = [{"idx": i, "val": f"payload_{i}_" + ("x" * 20)} for i in range(n_rows)]
        return make_envelope(rows, n=n_rows, ci=(0.1, 0.2), method="sqlite_query", limitations="synthetic")

    # Offload OFF: raw data returned inline
    inline_res = reg.execute("large_rows_tool", {"n_rows": 10})
    assert isinstance(inline_res["data"], list)
    assert len(inline_res["data"]) == 10

    # Offload ON: top-level n, ci, method, limitations preserved; unique files per call
    reg.set_runtime_config(
        RuntimeConfig(
            offload_enabled=True,
            offload_threshold=150,
            run_id="test_run_1",
            workspace_dir=tmp_path,
        )
    )
    off1 = reg.execute("large_rows_tool", {"n_rows": 10})
    off2 = reg.execute("large_rows_tool", {"n_rows": 12})

    for res in (off1, off2):
        assert res["n"] in (10, 12)
        assert res["ci"] == (0.1, 0.2)
        assert res["method"] == "sqlite_query"
        assert res["limitations"] == "synthetic"
        assert res["data"]["offloaded"] is True
        assert "list[" in res["data"]["shape"]
        assert len(res["data"]["preview"]) <= 300

    p1 = Path(off1["data"]["path"])
    p2 = Path(off2["data"]["path"])
    assert p1.exists() and p2.exists()
    assert p1 != p2
    assert len(json.loads(p1.read_text(encoding="utf-8"))) == 10
    assert len(json.loads(p2.read_text(encoding="utf-8"))) == 12


def test_default_registry_no_forbidden_args_and_simulator_check() -> None:
    for schema in default_registry.export_schemas():
        props = set(schema["function"]["parameters"]["properties"].keys())
        assert props.isdisjoint(FORBIDDEN_TOOL_ARGS)

    sim_tools = [s for s in default_registry.list_tools() if s.name.startswith("simulate_")]
    if not sim_tools:
        pytest.skip("No simulate_* tools registered yet (added in Phase 2a)")
    for spec in sim_tools:
        # Placeholder assertion hook for Phase 2a+
        assert spec.name.startswith("simulate_")
