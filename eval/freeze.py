"""Freeze manifest: fingerprints everything PROTOCOL.md says must not change during one experiment.

The first run of an experiment writes workspace/benchmark/<experiment>/FREEZE.json. Every later run of the
SAME experiment recomputes the manifest and refuses to start if anything differs, so results from two
different versions of the system can never be mixed under one experiment id. A change = a new --experiment id
(or --allow-manifest-change for the throwaway pilot, which logs the change in FREEZE_HISTORY.log).

Hashed: task set and gold sets, grader, system prompt, harness code, retriever, tool implementations, tool
descriptions, seed-data code, and the model settings. NOT hashed: llm.py, tracer.py, report.py, run_benchmark.py
(they do not change what the agent sees or how it is graded) and the database file itself (its bytes change
with every read in WAL mode; the code that generates it is hashed instead).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

FROZEN_FILES = (
    "eval/benchmark_tasks.py", "eval/task_types.py", "eval/grading.py", "eval/run_db.py", "eval/retrieval_queries.py",
    "src/harness/prompts.py", "src/harness/agent_loop.py", "src/harness/toolbox.py", "src/harness/jit_toolbox.py",
    "src/harness/monolith.py", "src/harness/jit_router.py", "src/retrieval/hybrid_router.py",
    "src/data_gen/ground_truth.py", "src/data_gen/seed_desk_data.py", "src/data_gen/schema.py",
)
TOOL_CODE_GLOB = "src/tools/*.py"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()[:12]  # same hash on Windows and Linux checkouts


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes()) if path.exists() else "MISSING"


def build_manifest(
    root: Path | str,
    *,
    registry_docs: list[dict],
    llm_settings: dict,
    max_turns: int,
    retrieval: dict,
) -> dict:
    root = Path(root)
    tool_files = sorted(root.glob(TOOL_CODE_GLOB))
    descriptions = json.dumps(sorted((d["name"], d.get("text", "")) for d in registry_docs)).encode("utf-8")
    return {
        "files": {rel: _sha_file(root / rel) for rel in FROZEN_FILES},
        "tool_code": {p.name: _sha_file(p) for p in tool_files},
        "tool_descriptions": _sha_bytes(descriptions),
        "n_tools": len(registry_docs),
        "llm": llm_settings,
        "max_turns": max_turns,
        "retrieval": retrieval,
    }


def _flatten(obj, prefix: str = "") -> dict[str, object]:
    if isinstance(obj, dict):
        out: dict[str, object] = {}
        for key, value in obj.items():
            out.update(_flatten(value, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): obj}


def diff_manifests(old: dict, new: dict) -> list[str]:
    a, b = _flatten(old), _flatten(new)
    return [f"{key}: {a.get(key, '<absent>')} -> {b.get(key, '<absent>')}" for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)]


def check_or_write(exp_dir: Path | str, manifest: dict, allow_change: bool = False) -> list[str]:
    """First call writes FREEZE.json. Later calls must match it, or exit (unless allow_change)."""
    exp_dir = Path(exp_dir)
    path = exp_dir / "FREEZE.json"
    exp_dir.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return []
    diffs = diff_manifests(json.loads(path.read_text(encoding="utf-8")), manifest)
    if not diffs:
        return []
    if not allow_change:
        raise SystemExit(
            f"FROZEN SETTINGS CHANGED since this experiment started ({len(diffs)} difference(s)):\n  "
            + "\n  ".join(diffs[:15])
            + "\nResults from different versions must not be mixed. Use a NEW --experiment id "
              "(or --allow-manifest-change if this is the throwaway pilot)."
        )
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (exp_dir / "FREEZE_HISTORY.log").open("a", encoding="utf-8") as log:
        log.write(f"{stamp}\n  " + "\n  ".join(diffs) + "\n")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return diffs