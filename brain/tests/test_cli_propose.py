"""CLI tests for `brain propose`: stdin/file input, replay, refusals, exit codes."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from helpers import (
    FROZEN,
    SCHEMA_VERSION,
    assert_skill_rule,
    make_claim,
    make_proposal_claim,
    write,
)

from aibom_brain.cli import main


@pytest.fixture(autouse=True)
def freeze_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aibom_brain.verbs.propose.now_utc", lambda: FROZEN)


class TestPropose:
    def test_file_happy_path(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        doc = make_proposal_claim()
        doc.pop("id")  # agents never send placeholders: the CLI owns both stamps
        doc.pop("proposed_at")
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        pid = out["id"]
        assert out["created"] is True
        assert out["path"] == str(root / "proposals" / f"{pid}.json")
        stored = json.loads((root / "proposals" / f"{pid}.json").read_text(encoding="utf-8"))
        assert stored["proposed_at"] == FROZEN
        assert stored["id"] == pid
        assert stored["kind"] == "claim"
        assert set(out) == {"created", "id", "path"}
        # exact compact stdout shape
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 0  # replay converges
        expected = (
            '{"created":false,"id":"'
            + pid
            + '","path":"'
            + str(root / "proposals" / f"{pid}.json")
            + '"}\n'
        )
        assert capsys.readouterr().out == expected

    def test_stdin_happy_path(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        doc = make_proposal_claim()
        doc.pop("id")
        doc.pop("proposed_at")
        monkeypatch_stdin(json.dumps(doc))
        rc = main(["propose", "--root", str(root), "--file", "-"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["created"] is True
        assert (root / "proposals" / f"{out['id']}.json").is_file()

    def test_replay_same_content_created_false(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        doc = make_proposal_claim()
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(doc), encoding="utf-8")
        assert main(["propose", "--root", str(root), "--file", str(proposal_file)]) == 0
        capsys.readouterr()
        assert main(["propose", "--root", str(root), "--file", str(proposal_file)]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["created"] is False
        assert len(list((root / "proposals").glob("*.json"))) == 1

    def test_collision_different_content_exit_5(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        doc = make_proposal_claim()
        pid = doc["id"]
        diverged = {**doc, "statement": "a different statement"}
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(diverged), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        # diverged content hashes to a different id: normal created write
        assert rc == 0
        capsys.readouterr()
        # force the collision: pre-write the diverged doc under the original id
        target = root / "proposals" / f"{pid}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(diverged), encoding="utf-8")
        proposal_file.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 5
        captured = capsys.readouterr()
        assert captured.out == ""  # SKILL rule: only exit 3 writes stdout
        assert "brain:" in captured.err

    def test_schema_refusal_exit_3_envelope(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = {
            "kind": "claim",
            "statement": "",
            "proposed_by": "h/m",
            "proposed_at": FROZEN,
            "schema_version": SCHEMA_VERSION,
        }
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(bad), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert out["count"] == len(out["findings"]) >= 1
        assert all(f["rule"] == "L-SCHEMA-01" for f in out["findings"])
        assert all(
            set(f) == {"rule", "record_id", "path", "detail", "remediation"}
            for f in out["findings"]
        )

    def test_duplicate_key_stdin_exit_3(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch_stdin('{"kind": "claim", "kind": "claim"}')
        rc = main(["propose", "--root", str(root), "--file", "-"])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert out["findings"][0]["rule"] == "L-JSON-01"

    def test_bad_json_exit_3(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        proposal_file = root / "proposal.json"
        proposal_file.write_text("{oops", encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["findings"][0]["rule"] == "L-JSON-01"

    def test_nan_exit_3(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        proposal_file = root / "proposal.json"
        proposal_file.write_text('{"x": NaN}', encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 3
        assert_skill_rule(rc, capsys)

    def test_non_object_exit_3(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        monkeypatch_stdin("[1, 2]")
        rc = main(["propose", "--root", str(root), "--file", "-"])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert out["findings"][0]["rule"] == "L-JSON-01"

    def test_input_id_and_proposed_at_ignored_cli_stamps(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        doc = make_proposal_claim()
        expected_pid = str(doc["id"])  # content hash of the body
        doc["id"] = "p-00000000000f"
        doc["proposed_at"] = "1999-01-01T00:00:00Z"
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["id"] == expected_pid  # input id ignored, CLI's hash wins
        stored = json.loads((root / "proposals" / f"{out['id']}.json").read_text(encoding="utf-8"))
        assert stored["proposed_at"] == FROZEN  # input timestamp ignored
        assert stored["id"] == expected_pid

    def test_malformed_id_refused_exit_3(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        doc = make_proposal_claim()
        doc.pop("proposed_at")
        doc["id"] = "p-ABC"  # present but malformed: pattern still applies
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert all(f["rule"] == "L-SCHEMA-01" for f in out["findings"])
        assert any("$.id" in f["detail"] and "pattern" in f["detail"] for f in out["findings"])

    def test_lint_catches_stored_proposal_missing_proposed_at(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        doc = make_proposal_claim()
        del doc["proposed_at"]  # hand-write a broken STORED record
        write(root, "proposals", doc)
        rc = main(["lint", "--root", str(root)])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        schema_findings = [f for f in out["findings"] if f["rule"] == "L-SCHEMA-01"]
        assert schema_findings
        assert any(
            "missing required property 'proposed_at'" in f["detail"] for f in schema_findings
        )

    def test_assessment_kind_proposal(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        doc = {
            "kind": "assessment",
            "claim": str(claim["id"]),
            "verdict": "supported",
            "supersedes": None,
            "evidence": [],
            "note": "ok",
            "proposed_by": "h/m",
            "schema_version": SCHEMA_VERSION,
        }
        proposal_file = root / "proposal.json"
        proposal_file.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["propose", "--root", str(root), "--file", str(proposal_file)])
        assert rc == 0


def monkeypatch_stdin(text: str) -> None:
    sys.stdin = io.StringIO(text)
