"""CLI tests for `brain import`: preflight refusal, idempotency, reviewer, TTY gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from helpers import FROZEN, SCHEMA_VERSION, assert_skill_rule, git, git_init, out_json, write

from aibom_brain.cli import main
from aibom_brain.ids import claim_id, import_assessment_id
from aibom_brain.validate import validate


@pytest.fixture(autouse=True)
def freeze_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aibom_brain.verbs.import_.now_utc", lambda: FROZEN)


@pytest.fixture(autouse=True)
def no_env_reviewer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAIN_REVIEWER", raising=False)


def fake_stdin(is_tty: bool) -> object:
    """Minimal stdin stand-in; only isatty matters to the gate."""
    return type("FakeStdin", (), {"isatty": lambda self: is_tty})()


@pytest.fixture()
def no_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", fake_stdin(False))


@pytest.fixture()
def tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", fake_stdin(True))


def row(statement: str = "model X descends from Y", **extra: Any) -> dict[str, Any]:
    """One import manifest row; ``assessment``/``reviewer`` ride via ``extra``."""
    doc: dict[str, Any] = {
        "statement": statement,
        "scope": "weights",
        "evidence": [{"source": "hf", "pin": "abc123"}],
        "schema_version": SCHEMA_VERSION,
    }
    doc.update(extra)
    return doc


def initial_assessment(**extra: Any) -> dict[str, Any]:
    """The optional per-row ``assessment`` object."""
    doc: dict[str, Any] = {"verdict": "supported", "evidence": [{"source": "hf", "pin": "abc123"}]}
    doc.update(extra)
    return doc


def manifest(root: Path, rows: list[dict[str, Any]], name: str = "manifest.ndjson") -> str:
    """Write an NDJSON manifest into the ledger root; returns the ``--file`` value."""
    path = root / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def run_import(root: Path, file: str, *flags: str) -> int:
    return main(["import", "--root", str(root), "--file", file, *flags])


def stored_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_happy_path_with_initial_assessment(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    rows = [row(), row("model B descends from Q", assessment=initial_assessment())]
    f = manifest(root, rows)
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    out = out_json(capsys)
    assert out["count"] == 2
    assert out["created"] == 2
    assert out["skipped"] == 0
    assert [r["index"] for r in out["records"]] == [0, 1]
    rec0, rec1 = out["records"]
    assert rec0["assessment"] is None
    assert rec0["claim"]["created"] is True
    assert rec1["claim"]["created"] is True
    assert rec1["assessment"]["created"] is True

    claim0 = stored_json(root / "claims" / f"{rec0['claim']['id']}.json")
    assert claim0["from_proposal"] is None
    assert validate(claim0, "claim") == []
    cid1 = rec1["claim"]["id"]
    aid1 = rec1["assessment"]["id"]
    assessment = stored_json(root / "assessments" / f"{aid1}.json")
    assert assessment["claim"] == cid1
    assert assessment["verdict"] == "supported"
    assert assessment["supersedes"] is None
    assert assessment["reviewer"] == "alice"
    assert assessment["at"] == FROZEN
    assert assessment["note"] == f"imported with claim {cid1}"
    assert assessment["from_proposal"] is None
    assert validate(assessment, "assessment") == []


def test_happy_path_explicit_note_and_supersedes(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    rows = [
        row(
            "model B descends from Q",
            assessment=initial_assessment(note="sota catalog verdict", supersedes=None),
        ),
        row("model C descends from R", assessment=initial_assessment(supersedes="a-000000000001")),
    ]
    f = manifest(root, rows)
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    out = out_json(capsys)
    path0 = root / "assessments" / f"{out['records'][0]['assessment']['id']}.json"
    path1 = root / "assessments" / f"{out['records'][1]['assessment']['id']}.json"
    assert stored_json(path0)["note"] == "sota catalog verdict"
    assert stored_json(path0)["supersedes"] is None
    assert stored_json(path1)["supersedes"] == "a-000000000001"


def test_claim_only_row_writes_no_assessment(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    f = manifest(root, [row()])
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    out = out_json(capsys)
    assert out["count"] == 1
    assert out["records"][0]["assessment"] is None
    assert not (root / "assessments").exists()


def test_idempotent_reimport_created_false(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    rows = [row(), row("model B descends from Q", assessment=initial_assessment())]
    f = manifest(root, rows)
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    assert out_json(capsys)["created"] == 2
    before = {p: p.read_bytes() for p in sorted(root.rglob("*.json"))}
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    second = out_json(capsys)
    assert second["count"] == 2
    assert second["created"] == 0
    assert second["skipped"] == 2
    assert all(
        not r["claim"]["created"] and (r["assessment"] is None or not r["assessment"]["created"])
        for r in second["records"]
    )
    assert {p: p.read_bytes() for p in sorted(root.rglob("*.json"))} == before


def test_replay_across_time_noop(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        row(assessment=initial_assessment()),
        row("model B descends from Q", assessment=initial_assessment()),
    ]
    f = manifest(root, rows)
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    first = out_json(capsys)
    monkeypatch.setattr("aibom_brain.verbs.import_.now_utc", lambda: "2027-01-01T00:00:00Z")
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    second = out_json(capsys)
    assert second["created"] == 0
    assert second["skipped"] == 2
    # aid is content-addressed excluding `at`, so replay keeps the same ids
    assert [r["assessment"]["id"] for r in second["records"]] == [
        r["assessment"]["id"] for r in first["records"]
    ]
    assert all(r["assessment"]["created"] is False for r in second["records"])


def test_assessment_id_collision_different_body_exit_5(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    row0 = row()
    row1 = row("model B descends from Q", assessment=initial_assessment())
    f = manifest(root, [row0, row1])
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    out_json(capsys)

    cid = claim_id(row1)
    aid = import_assessment_id(
        {
            "claim": cid,
            "verdict": "supported",
            "supersedes": None,
            "evidence": row1["assessment"]["evidence"],
            "note": f"imported with claim {cid}",
            "schema_version": SCHEMA_VERSION,
        }
    )
    diverged = {
        "id": aid,
        "claim": cid,
        "verdict": "contradicted",  # same id, different body
        "supersedes": None,
        "evidence": row1["assessment"]["evidence"],
        "reviewer": "alice",
        "at": FROZEN,
        "note": f"imported with claim {cid}",
        "from_proposal": None,
        "schema_version": SCHEMA_VERSION,
    }
    write(root, "assessments", diverged)
    before = {p: p.read_bytes() for p in sorted(root.rglob("*.json"))}

    rc = run_import(root, f, "--reviewer", "alice", "--yes")
    assert rc == 5
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("brain:")
    assert aid in captured.err
    # abort-whole-import: nothing on disk moved, claims included
    assert {p: p.read_bytes() for p in sorted(root.rglob("*.json"))} == before


def test_lint_clean_after_import(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    rows = [row(), row("model B descends from Q", assessment=initial_assessment())]
    f = manifest(root, rows)
    assert run_import(root, f, "--reviewer", "alice", "--yes") == 0
    out_json(capsys)
    git_init(root)
    assert main(["lint", "--root", str(root)]) == 0
    assert capsys.readouterr().out == '{"ok":true,"count":0,"findings":[]}\n'


def test_bad_row_exit_3_envelope(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    missing_scope = {
        "statement": "model Z descends from W",
        "evidence": [{"source": "hf", "pin": "abc123"}],
        "schema_version": SCHEMA_VERSION,
    }
    bad_verdict = row("model B descends from Q", assessment=initial_assessment(verdict="maybe"))
    f = manifest(root, [row(), missing_scope, bad_verdict])
    rc = run_import(root, f, "--reviewer", "alice", "--yes")
    assert rc == 3
    out = json.loads(assert_skill_rule(rc, capsys))
    assert out["ok"] is False
    assert out["count"] == 2
    assert [x["record_id"] for x in out["findings"]] == ["line 2", "line 3"]
    assert all(x["rule"] == "L-SCHEMA-01" for x in out["findings"])
    assert not any((root / "claims").glob("*.json"))


def test_bad_ndjson_line_exit_3(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    path = root / "manifest.ndjson"
    path.write_text(json.dumps(row()) + "\n{oops\n", encoding="utf-8")
    rc = run_import(root, str(path), "--reviewer", "alice", "--yes")
    assert rc == 3
    out = json.loads(assert_skill_rule(rc, capsys))
    assert out["count"] == 1
    finding = out["findings"][0]
    assert finding["rule"] == "L-JSON-01"
    assert finding["record_id"] == "line 2"
    assert not any((root / "claims").glob("*.json"))


def test_non_object_line_exit_3(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    path = root / "manifest.ndjson"
    path.write_text("[1,2]\n", encoding="utf-8")
    rc = run_import(root, str(path), "--reviewer", "alice", "--yes")
    assert rc == 3
    out = json.loads(assert_skill_rule(rc, capsys))
    assert out["count"] == 1
    finding = out["findings"][0]
    assert finding["rule"] == "L-JSON-01"
    assert finding["record_id"] == "line 1"


def test_duplicate_key_line_exit_3(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    path = root / "manifest.ndjson"
    path.write_text(
        '{"statement":"x","statement":"y","scope":"weights",'
        '"evidence":[{"source":"hf","pin":"abc123"}],"schema_version":"1.0.0"}\n',
        encoding="utf-8",
    )
    rc = run_import(root, str(path), "--reviewer", "alice", "--yes")
    assert rc == 3
    out = json.loads(assert_skill_rule(rc, capsys))
    finding = out["findings"][0]
    assert finding["rule"] == "L-JSON-01"
    assert finding["record_id"] == "line 1"
    assert "duplicate object key" in finding["detail"]


def test_duplicate_claim_in_manifest_exit_3(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    f = manifest(root, [row(), row()])
    rc = run_import(root, f, "--reviewer", "alice", "--yes")
    assert rc == 3
    out = json.loads(assert_skill_rule(rc, capsys))
    assert out["count"] == 1
    finding = out["findings"][0]
    assert finding["rule"] == "L-SCHEMA-01"
    assert finding["record_id"] == "line 2"
    assert "line 1" in finding["detail"]
    assert not any((root / "claims").glob("*.json"))


class TestReviewerResolution:
    def test_flag(self, root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
        f = manifest(root, [row(assessment=initial_assessment())])
        assert run_import(root, f, "--reviewer", "flagrater", "--yes") == 0
        out_json(capsys)
        stored = stored_json(next((root / "assessments").glob("*.json")))
        assert stored["reviewer"] == "flagrater"

    def test_env(
        self,
        root: Path,
        capsys: pytest.CaptureFixture[str],
        no_tty,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("BRAIN_REVIEWER", "env-person")
        f = manifest(root, [row(assessment=initial_assessment())])
        assert run_import(root, f, "--yes") == 0
        out_json(capsys)
        stored = stored_json(next((root / "assessments").glob("*.json")))
        assert stored["reviewer"] == "env-person"

    def test_git_config(self, root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
        git(root, "init", "-q")
        git(root, "config", "github.user", "gituser")
        f = manifest(root, [row(assessment=initial_assessment())])
        assert run_import(root, f, "--yes") == 0
        out_json(capsys)
        stored = stored_json(next((root / "assessments").glob("*.json")))
        assert stored["reviewer"] == "gituser"

    def test_unresolvable_exit_2(
        self,
        root: Path,
        capsys: pytest.CaptureFixture[str],
        no_tty,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("aibom_brain.verbs._git_github_user", lambda root: None)
        f = manifest(root, [row(assessment=initial_assessment())])
        rc = run_import(root, f, "--yes")
        assert rc == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "--reviewer" in captured.err
        assert "BRAIN_REVIEWER" in captured.err
        assert "github.user" in captured.err
        assert not any((root / "claims").glob("*.json"))


def test_per_row_reviewer_wins_over_flag(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    f = manifest(root, [row(reviewer="rowrat", assessment=initial_assessment())])
    assert run_import(root, f, "--reviewer", "flagrater", "--yes") == 0
    out_json(capsys)
    stored = stored_json(next((root / "assessments").glob("*.json")))
    assert stored["reviewer"] == "rowrat"


def test_invalid_row_reviewer_exit_3(
    root: Path, capsys: pytest.CaptureFixture[str], no_tty
) -> None:
    f = manifest(root, [row(reviewer="not a handle!")])
    rc = run_import(root, f, "--reviewer", "alice", "--yes")
    assert rc == 3
    out = json.loads(assert_skill_rule(rc, capsys))
    finding = out["findings"][0]
    assert finding["rule"] == "L-SCHEMA-01"
    assert finding["record_id"] == "line 1"
    assert "reviewer" in finding["path"]


def test_tty_gate(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    f = manifest(root, [row()])

    monkeypatch.setattr(sys, "stdin", fake_stdin(False))
    rc = run_import(root, f)
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "TTY" in captured.err or "--yes" in captured.err

    monkeypatch.setattr(sys, "stdin", fake_stdin(False))
    assert run_import(root, f, "--yes") == 0
    out_json(capsys)

    monkeypatch.setattr(sys, "stdin", fake_stdin(True))
    assert run_import(root, f) == 0
    out = out_json(capsys)
    assert out["created"] == 0  # replay of what --yes already imported


def test_missing_manifest_exit_4(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    missing = str(root / "nope.ndjson")
    rc = run_import(root, missing, "--reviewer", "alice", "--yes")
    assert rc == 4
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("brain:")
    assert "cannot read manifest" in captured.err


def test_empty_manifest_noop_exit_0(root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
    path = root / "manifest.ndjson"
    path.write_text("\n\n", encoding="utf-8")
    assert run_import(root, str(path), "--reviewer", "alice", "--yes") == 0
    assert out_json(capsys) == {"count": 0, "created": 0, "skipped": 0, "records": []}
