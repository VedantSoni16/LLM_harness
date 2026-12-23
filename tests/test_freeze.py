import json

import pytest

from eval.freeze import FROZEN_FILES, build_manifest, check_or_write, diff_manifests

DOCS = [{"name": "a", "text": "tool a"}, {"name": "b", "text": "tool b"}]
KW = dict(registry_docs=DOCS, llm_settings={"model": "m", "temperature": 0.0}, max_turns=25,
          retrieval={"top_k": 4, "active_cap": 12})


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    for rel in FROZEN_FILES:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"# {rel}\n", encoding="utf-8")
    (root / "src/tools").mkdir(parents=True, exist_ok=True)
    (root / "src/tools/oms_tools.py").write_text("x = 1\n", encoding="utf-8")
    return root


def test_identical_manifests_have_no_diff_and_first_call_writes_the_file(project, tmp_path):
    m = build_manifest(project, **KW)
    assert check_or_write(tmp_path / "exp", m) == []
    assert (tmp_path / "exp" / "FREEZE.json").exists()
    assert check_or_write(tmp_path / "exp", build_manifest(project, **KW)) == []


def test_editing_a_frozen_file_is_refused_with_a_clear_message(project, tmp_path):
    check_or_write(tmp_path / "exp", build_manifest(project, **KW))
    (project / "eval/benchmark_tasks.py").write_text("# edited gold set\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        check_or_write(tmp_path / "exp", build_manifest(project, **KW))
    assert "eval/benchmark_tasks.py" in str(exc.value) and "NEW --experiment id" in str(exc.value)


def test_tool_code_descriptions_model_and_settings_are_all_covered(project, tmp_path):
    base = build_manifest(project, **KW)
    (project / "src/tools/oms_tools.py").write_text("x = 2\n", encoding="utf-8")
    assert any("tool_code.oms_tools.py" in d for d in diff_manifests(base, build_manifest(project, **KW)))
    (project / "src/tools/oms_tools.py").write_text("x = 1\n", encoding="utf-8")
    changed_docs = {**KW, "registry_docs": [{"name": "a", "text": "reworded"}, DOCS[1]]}
    assert any("tool_descriptions" in d for d in diff_manifests(base, build_manifest(project, **changed_docs)))
    assert any("llm.model" in d for d in diff_manifests(base, build_manifest(project, **{**KW, "llm_settings": {"model": "other", "temperature": 0.0}})))
    assert any("max_turns" in d for d in diff_manifests(base, build_manifest(project, **{**KW, "max_turns": 30})))
    assert any("retrieval.top_k" in d for d in diff_manifests(base, build_manifest(project, **{**KW, "retrieval": {"top_k": 8, "active_cap": 12}})))


def test_allow_change_rewrites_the_manifest_and_logs_what_changed(project, tmp_path):
    exp = tmp_path / "exp"
    check_or_write(exp, build_manifest(project, **KW))
    (project / "eval/grading.py").write_text("# looser grader\n", encoding="utf-8")
    diffs = check_or_write(exp, build_manifest(project, **KW), allow_change=True)
    assert any("eval/grading.py" in d for d in diffs)
    assert "eval/grading.py" in (exp / "FREEZE_HISTORY.log").read_text(encoding="utf-8")
    assert check_or_write(exp, build_manifest(project, **KW)) == []  # now the new version is the frozen one


def test_line_endings_do_not_change_the_hash(project):
    f = project / "eval/grading.py"
    f.write_bytes(b"# same text\nline two\n")  # exact bytes: write_text would add CRs itself on Windows
    base = build_manifest(project, **KW)
    f.write_bytes(b"# same text\r\nline two\r\n")  # identical text, Windows line endings
    assert diff_manifests(base, build_manifest(project, **KW)) == []
    f.write_bytes(b"# different text\r\nline two\r\n")
    assert any("eval/grading.py" in d for d in diff_manifests(base, build_manifest(project, **KW)))  # real edits still detected


def test_a_missing_frozen_file_is_visible_in_the_manifest(project):
    (project / "src/harness/prompts.py").unlink()
    assert build_manifest(project, **KW)["files"]["src/harness/prompts.py"] == "MISSING"