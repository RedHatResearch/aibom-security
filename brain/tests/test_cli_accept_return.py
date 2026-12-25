"""CLI tests for `brain accept` and `brain return`: TTY gate, reviewer, conflicts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from helpers import (
    FROZEN,
    SCHEMA_VERSION,
    assert_skill_rule,
    git,
    make_claim,
    make_proposal_claim,
    out_json,
    write,
)

from aibom_brain.cli import main
from aibom_brain.ids import proposal_id


@pytest.fixture(autouse=True)
def freeze_time_and_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aibom_brain.verbs.accept.now_utc", lambda: FROZEN)
    monkeypatch.setattr("aibom_brain.verbs.return_.now_utc", lambda: FROZEN)
    counter = iter(range(100))
    monkeypatch.setattr(
        "aibom_brain.verbs.accept.assessment_id",
        lambda rng=None, taken=(): f"a-{next(counter):012x}",
    )


@pytest.fixture(autouse=True)
def no_env_reviewer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAIN_REVIEWER", raising=False)


@pytest.fixture()
def no_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", type("FakeStdin", (), {"isatty": lambda self: False})())


@pytest.fixture()
def tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", type("FakeStdin", (), {"isatty": lambda self: True})())


def propose(root: Path, doc: dict) -> str:
    """Store a proposal the way `brain propose` would (id + proposed_at stamped)."""
    proposal = dict(doc)
    proposal["id"] = proposal_id(proposal)
    proposal["proposed_at"] = FROZEN
    write(root, "proposals", proposal)
    return str(proposal["id"])


def assessment_proposal(cid: str, **overrides: object) -> dict:
    doc: dict[str, object] = {
        "kind": "assessment",
        "claim": cid,
        "verdict": "supported",
        "supersedes": None,
        "evidence": [],
        "note": "looks right",
        "proposed_by": "harness/model",
        "proposed_at": FROZEN,
        "schema_version": SCHEMA_VERSION,
    }
    doc.update(overrides)
    return doc


class TestAcceptAssessmentKind:
    def test_happy_path(
        self, root: Path, capsys: pytest.CaptureFixture[str], tty, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        monkeypatch.setenv("BRAIN_REVIEWER", "alice")
        assert main(["accept", "--root", str(root), pid]) == 0
        out = out_json(capsys)
        assert set(out) == {"accepted", "written"}
        assert out["accepted"] == [pid]
        assert len(out["written"]) == 1
        entry = out["written"][0]
        assert set(entry) == {"kind", "id", "path"}
        assert entry["kind"] == "assessment"
        stored = json.loads(Path(str(entry["path"])).read_text(encoding="utf-8"))
        assert stored["claim"] == claim["id"]
        assert stored["verdict"] == "supported"
        assert stored["supersedes"] is None
        assert stored["from_proposal"] == pid
        assert stored["at"] == FROZEN
        assert stored["schema_version"] == SCHEMA_VERSION

    def test_reviewer_resolution_flag(self, root: Path, no_tty) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        rc = main(["accept", "--root", str(root), "--reviewer", "alice", "--yes", pid])
        assert rc == 0
        stored = json.loads(next((root / "assessments").glob("*.json")).read_text())
        assert stored["reviewer"] == "alice"

    def test_reviewer_resolution_env(
        self,
        root: Path,
        capsys: pytest.CaptureFixture[str],
        no_tty,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("BRAIN_REVIEWER", "env-person")
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        rc = main(["accept", "--root", str(root), "--yes", pid])
        assert rc == 0
        stored = json.loads(next((root / "assessments").glob("*.json")).read_text())
        assert stored["reviewer"] == "env-person"

    def test_reviewer_resolution_git_config(self, root: Path, no_tty) -> None:
        git(root, "init", "-q")
        git(root, "config", "github.user", "gituser")
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        rc = main(["accept", "--root", str(root), "--yes", pid])
        assert rc == 0
        stored = json.loads(next((root / "assessments").glob("*.json")).read_text())
        assert stored["reviewer"] == "gituser"

    def test_reviewer_unresolvable_exit_2(
        self,
        root: Path,
        capsys: pytest.CaptureFixture[str],
        no_tty,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("aibom_brain.verbs._git_github_user", lambda root: None)
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        rc = main(["accept", "--root", str(root), "--yes", pid])
        assert rc == 2
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "--reviewer" in err
        assert "BRAIN_REVIEWER" in err
        assert "github.user" in err

    def test_already_accepted_exit_5(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        assert main(["accept", "--root", str(root), "--reviewer", "a", "--yes", pid]) == 0
        capsys.readouterr()
        rc = main(["accept", "--root", str(root), "--reviewer", "a", "--yes", pid])
        assert rc == 5
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "already accepted" in err


class TestAcceptClaimKind:
    def test_happy_path_with_initial_assessment(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        doc = make_proposal_claim()
        doc["assessment"] = {
            "verdict": "supported",
            "evidence": [{"source": "hf", "pin": "abc123"}],
        }
        pid = propose(root, doc)
        assert main(["accept", "--root", str(root), "--reviewer", "alice", "--yes", pid]) == 0
        out = out_json(capsys)
        kinds = [w["kind"] for w in out["written"]]
        assert kinds == ["claim", "assessment"]
        cid = out["written"][0]["id"]
        assessment = json.loads(
            (root / "assessments" / f"{out['written'][1]['id']}.json").read_text()
        )
        assert assessment["claim"] == cid
        assert assessment["supersedes"] is None
        assert assessment["note"] == f"accepted with claim {cid}"
        assert assessment["from_proposal"] == pid
        claim = json.loads((root / "claims" / f"{cid}.json").read_text())
        assert claim["from_proposal"] == pid

    def test_happy_path_without_initial_assessment(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        doc = make_proposal_claim("fresh claim")
        pid = propose(root, doc)
        assert main(["accept", "--root", str(root), "--reviewer", "alice", "--yes", pid]) == 0
        out = out_json(capsys)
        assert [w["kind"] for w in out["written"]] == ["claim"]
        assert not (root / "assessments").exists()

    def test_existing_claim_refuses_exit_5_immutable(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        claim = make_claim()  # hand-minted, no from_proposal
        path = write(root, "claims", claim)
        before = path.read_bytes()
        doc = make_proposal_claim(claim["statement"])  # same content => same cid
        pid = propose(root, doc)
        rc = main(["accept", "--root", str(root), "--reviewer", "alice", "--yes", pid])
        assert rc == 5
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "already exists" in err
        assert "immutable" in err
        assert path.read_bytes() == before  # claims are immutable; nothing mutated

    def test_standing_unchanged_by_proposal(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        doc = make_proposal_claim(claim["statement"])
        propose(root, doc)  # pending proposal never touches standing
        assert main(["list", "--root", str(root)]) == 0
        items = out_json(capsys)["items"]
        assert items[0]["standing"] == "unassessed"
        assert items[0]["pending"] is True

    def test_pending_clears_after_accept(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        doc = make_proposal_claim("fresh claim")
        pid = propose(root, doc)
        assert main(["accept", "--root", str(root), "--reviewer", "alice", "--yes", pid]) == 0
        out_json(capsys)
        assert main(["list", "--root", str(root)]) == 0
        items = out_json(capsys)["items"]
        assert len(items) == 1
        assert items[0]["pending"] is False
        assert main(["list", "--root", str(root), "--has-pending"]) == 0
        assert out_json(capsys)["items"] == []


class TestTTYGate:
    def test_accept_refuses_non_tty_without_yes(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        rc = main(["accept", "--root", str(root), "--reviewer", "alice", pid])
        assert rc == 2
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "TTY" in err or "--yes" in err

    def test_return_refuses_non_tty_without_yes(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        doc = make_proposal_claim()
        pid = propose(root, doc)
        rc = main(
            [
                "return",
                "--root",
                str(root),
                "--reviewer",
                "alice",
                "--reason",
                "dup",
                "--note",
                "n",
                pid,
            ]
        )
        assert rc == 2
        assert assert_skill_rule(rc, capsys) == ""

    def test_accept_tty_passes_without_yes(
        self, root: Path, capsys: pytest.CaptureFixture[str], tty
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        assert main(["accept", "--root", str(root), "--reviewer", "alice", pid]) == 0


class TestReturn:
    def test_happy_path(self, root: Path, capsys: pytest.CaptureFixture[str], no_tty) -> None:
        doc = make_proposal_claim()
        pid = propose(root, doc)
        rc = main(
            [
                "return",
                "--root",
                str(root),
                "--reviewer",
                "alice",
                "--yes",
                "--reason",
                "duplicate",
                "--note",
                "already covered",
                pid,
            ]
        )
        assert rc == 0
        out = out_json(capsys)
        assert set(out) == {"returned", "path"}
        assert out["returned"] == pid
        stored = json.loads((root / "dispositions" / f"{pid}.json").read_text())
        assert stored["status"] == "returned"
        assert stored["reviewer"] == "alice"
        assert stored["reason"] == "duplicate"
        assert stored["note"] == "already covered"
        assert stored["at"] == FROZEN

    def test_returned_visible_without_standing_change(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        doc = make_proposal_claim(claim["statement"])
        pid = propose(root, doc)
        assert (
            main(
                [
                    "return",
                    "--root",
                    str(root),
                    "--reviewer",
                    "alice",
                    "--yes",
                    "--reason",
                    "duplicate",
                    "--note",
                    "n",
                    pid,
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert main(["show", "--root", str(root), pid]) == 0
        assert out_json(capsys)["status"] == "returned"
        assert main(["list", "--root", str(root)]) == 0
        assert out_json(capsys)["items"][0]["standing"] == "unassessed"

    def test_already_accepted_refuses_exit_5(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        pid = propose(root, assessment_proposal(str(claim["id"])))
        assert main(["accept", "--root", str(root), "--reviewer", "a", "--yes", pid]) == 0
        capsys.readouterr()
        rc = main(
            [
                "return",
                "--root",
                str(root),
                "--reviewer",
                "a",
                "--yes",
                "--reason",
                "dup",
                "--note",
                "n",
                pid,
            ]
        )
        assert rc == 5
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "already accepted" in err

    def test_already_returned_refuses_exit_5(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        doc = make_proposal_claim()
        pid = propose(root, doc)
        args = [
            "return",
            "--root",
            str(root),
            "--reviewer",
            "a",
            "--yes",
            "--reason",
            "dup",
            "--note",
            "n",
            pid,
        ]
        assert main(args) == 0
        capsys.readouterr()
        rc = main(args)
        assert rc == 5
        assert assert_skill_rule(rc, capsys) == ""

    def test_missing_reason_required_exit_2(self, root: Path, no_tty) -> None:
        doc = make_proposal_claim()
        pid = propose(root, doc)
        with pytest.raises(SystemExit) as excinfo:
            main(["return", "--root", str(root), "--reviewer", "a", "--yes", pid])
        assert excinfo.value.code == 2

    def test_empty_reason_exit_2(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        doc = make_proposal_claim()
        pid = propose(root, doc)
        rc = main(
            [
                "return",
                "--root",
                str(root),
                "--reviewer",
                "a",
                "--yes",
                "--reason",
                "",
                "--note",
                "n",
                pid,
            ]
        )
        assert rc == 2
        assert assert_skill_rule(rc, capsys) == ""

    def test_unknown_proposal_exit_4(
        self, root: Path, capsys: pytest.CaptureFixture[str], no_tty
    ) -> None:
        rc = main(
            [
                "return",
                "--root",
                str(root),
                "--reviewer",
                "a",
                "--yes",
                "--reason",
                "dup",
                "--note",
                "n",
                "p-ffffffffffff",
            ]
        )
        assert rc == 4
        assert assert_skill_rule(rc, capsys) == ""
