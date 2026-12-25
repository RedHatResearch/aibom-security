"""Tests for the lint registry: every rule fails closed, findings never write."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pytest
from helpers import (
    SCHEMA_VERSION,
    git,
    git_init,
    make_assessment,
    make_claim,
    make_disposition,
    make_proposal_claim,
    write,
)

from aibom_brain.jsonio import dumps_record
from aibom_brain.lint import Finding, lint, sort_findings
from aibom_brain.records import RECORD_DIRS


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    for dirname in RECORD_DIRS.values():
        (tmp_path / dirname).mkdir()
    return tmp_path


def rules(findings: list[Finding]) -> list[str]:
    return [f.rule for f in findings]


class TestCleanLedger:
    def test_clean_committed_repo_no_findings(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        git_init(root)
        assert lint(root) == []

    def test_missing_dirs_are_not_findings(self, root: Path) -> None:
        # a ledger with only claims/: absent dirs are absent records, not findings
        claim = make_claim()
        write(root, "claims", claim)
        for dirname in ("assessments", "proposals", "dispositions"):
            (root / dirname).rmdir()
        git_init(root)
        assert lint(root) == []


class TestJsonAndSchema:
    def test_l_json_01_bad_json(self, root: Path) -> None:
        (root / "claims" / "bad.json").write_text("{oops", encoding="utf-8")
        findings = lint(root)
        assert "L-JSON-01" in rules(findings)

    def test_l_json_01_duplicate_keys(self, root: Path) -> None:
        (root / "claims" / "dup.json").write_text('{"id": "x", "id": "y"}', encoding="utf-8")
        assert "L-JSON-01" in rules(lint(root))

    def test_l_schema_01_enum_violation(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assessment = make_assessment(str(claim["id"]))
        assessment["verdict"] = "maybe"
        write(root, "assessments", assessment)
        assert "L-SCHEMA-01" in rules(lint(root))

    def test_l_schema_02_drift(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        schemas = root / "schemas"
        schemas.mkdir()
        package_dir = resources.files("aibom_brain").joinpath("schemas")
        for packaged in package_dir.iterdir():
            target = schemas / packaged.name
            target.write_text(packaged.read_text(encoding="utf-8"), encoding="utf-8")
        drifted = schemas / "claim.schema.json"
        drifted.write_text(
            drifted.read_text(encoding="utf-8").replace("minLength", "minLength ", 1),
            encoding="utf-8",
        )
        assert "L-SCHEMA-02" in rules(lint(root))

    def test_l_schema_02_missing_copy(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        schemas = root / "schemas"
        schemas.mkdir()
        package_dir = resources.files("aibom_brain").joinpath("schemas")
        for packaged in package_dir.iterdir():
            if packaged.name != "claim.schema.json":
                (schemas / packaged.name).write_text(
                    packaged.read_text(encoding="utf-8"), encoding="utf-8"
                )
        assert "L-SCHEMA-02" in rules(lint(root))

    def test_no_schema_dir_no_drift_finding(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assert "L-SCHEMA-02" not in rules(lint(root))


class TestIds:
    def test_l_id_01_duplicate_id(self, root: Path) -> None:
        # two claim files carrying the same id (one under a mismatched filename,
        # which also trips L-ID-02)
        claim = make_claim()
        write(root, "claims", claim)
        twin = dict(claim)
        write(root, "claims", twin, name="twin-copy")
        assert "L-ID-01" in rules(lint(root))

    def test_l_id_02_filename_mismatch(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim, name="wrongname")
        assert "L-ID-02" in rules(lint(root))

    def test_l_id_02_disposition_named_by_proposal_id_ok(self, root: Path) -> None:
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        assert "L-ID-02" not in rules(lint(root))


class TestRefs:
    def test_l_ref_01_dangling_supersedes(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(
            root,
            "assessments",
            make_assessment(str(claim["id"]), supersedes="a-ffffffffffff"),
        )
        assert "L-REF-01" in rules(lint(root))

    def test_l_ref_01_unknown_claim(self, root: Path) -> None:
        write(root, "assessments", make_assessment("c-ffffffffffff"))
        assert "L-REF-01" in rules(lint(root))

    def test_l_ref_01_dangling_from_proposal(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(
            root,
            "assessments",
            make_assessment(str(claim["id"]), from_proposal="p-ffffffffffff"),
        )
        assert "L-REF-01" in rules(lint(root))

    def test_l_ref_01_dangling_disposition_proposal(self, root: Path) -> None:
        write(root, "dispositions", make_disposition("p-ffffffffffff"))
        assert "L-REF-01" in rules(lint(root))

    def test_l_ref_01_dangling_claim_supersedes(self, root: Path) -> None:
        claim = make_claim()
        claim["supersedes"] = "c-ffffffffffff"
        write(root, "claims", claim)
        assert "L-REF-01" in rules(lint(root))

    def test_l_ref_01_dangling_claim_from_proposal(self, root: Path) -> None:
        claim = make_claim()
        claim["from_proposal"] = "p-ffffffffffff"
        write(root, "claims", claim)
        assert "L-REF-01" in rules(lint(root))

    def test_l_ref_02_claim_from_proposal_kind_mismatch(self, root: Path) -> None:
        claim = make_claim()
        claim["from_proposal"] = "p-000000000001"
        write(root, "claims", claim)
        doc = {
            "id": "p-000000000001",
            "kind": "assessment",
            "claim": str(claim["id"]),
            "verdict": "supported",
            "supersedes": None,
            "evidence": [],
            "note": "n",
            "proposed_by": "h/m",
            "proposed_at": "2026-12-25T00:00:00Z",
            "schema_version": SCHEMA_VERSION,
        }
        write(root, "proposals", doc)
        assert "L-REF-02" in rules(lint(root))

    def test_claim_supersedes_resolving_lints_clean(self, root: Path) -> None:
        claim = make_claim()
        claim["supersedes"] = str(make_claim("other claim")["id"])
        write(root, "claims", claim)
        write(root, "claims", make_claim("other claim"))
        git_init(root)
        findings = [f for f in lint(root) if f.rule.startswith("L-REF")]
        assert findings == []

    def test_l_ref_02_cross_claim_supersedes(self, root: Path) -> None:
        claim_a = make_claim("claim A")
        claim_b = make_claim("claim B")
        write(root, "claims", claim_a)
        write(root, "claims", claim_b)
        write(root, "assessments", make_assessment(str(claim_a["id"]), rid="a-000000000001"))
        write(
            root,
            "assessments",
            make_assessment(str(claim_b["id"]), supersedes="a-000000000001", rid="a-000000000002"),
        )
        assert "L-REF-02" in rules(lint(root))

    def test_l_ref_02_from_proposal_kind_mismatch(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        proposal = make_proposal_claim()  # kind: claim
        write(root, "proposals", proposal)
        write(
            root,
            "assessments",
            make_assessment(str(claim["id"]), from_proposal=str(proposal["id"])),
        )
        assert "L-REF-02" in rules(lint(root))

    def test_returned_assessment_proposal_lints_clean(self, root: Path) -> None:
        doc = {
            "id": "p-000000000001",
            "kind": "assessment",
            "claim": "c-000000000001",
            "verdict": "supported",
            "supersedes": None,
            "evidence": [],
            "note": "n",
            "proposed_by": "h/m",
            "proposed_at": "2026-12-25T00:00:00Z",
            "schema_version": SCHEMA_VERSION,
        }
        write(root, "proposals", doc)
        write(root, "dispositions", make_disposition("p-000000000001"))
        git(root, "init", "-q")
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "init")
        assert rules(lint(root)) == []


class TestChains:
    def _claim(self, root: Path) -> str:
        claim = make_claim()
        write(root, "claims", claim)
        return str(claim["id"])

    def test_l_chain_01_cycle(self, root: Path) -> None:
        cid = self._claim(root)
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000002", rid="a-000000000001"),
        )
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000001", rid="a-000000000002"),
        )
        assert "L-CHAIN-01" in rules(lint(root))

    def test_l_chain_02_fork(self, root: Path) -> None:
        cid = self._claim(root)
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000001", rid="a-000000000002"),
        )
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000001", rid="a-000000000003"),
        )
        assert "L-CHAIN-02" in rules(lint(root))

    def test_l_chain_03_multi_tip(self, root: Path) -> None:
        # two roots on one claim => multi-root, reported under L-CHAIN-03
        cid = self._claim(root)
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(root, "assessments", make_assessment(cid, rid="a-000000000002"))
        assert "L-CHAIN-03" in rules(lint(root))


class TestDisposition:
    def test_l_disp_01_both_accepted_and_returned(self, root: Path) -> None:
        proposal = make_proposal_claim()
        pid = str(proposal["id"])
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(pid))
        claim = make_claim("accepted via proposal")
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"]), from_proposal=pid))
        assert "L-DISP-01" in rules(lint(root))

    def test_returned_alone_is_fine(self, root: Path) -> None:
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        findings = [f for f in lint(root) if f.rule.startswith("L-DISP")]
        assert findings == []


class TestGitRules:
    def test_l_git_01_not_a_repo(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assert "L-GIT-01" in rules(lint(root))

    def test_l_git_03_uncommitted_modification(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assessment = make_assessment(str(claim["id"]))
        write(root, "assessments", assessment)
        git_init(root)
        # head-gap: edit the committed assessment without committing
        path = root / "assessments" / f"{assessment['id']}.json"
        record = dict(assessment)
        record["note"] = "edited after commit"
        path.write_text(dumps_record(record), encoding="utf-8")
        assert "L-GIT-03" in rules(lint(root))

    def test_l_git_03_untracked_record(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        git_init(root)
        write(root, "assessments", make_assessment(str(claim["id"])))  # untracked
        assert "L-GIT-03" in rules(lint(root))

    def test_l_git_02_history_modification(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        git_init(root)
        # modify a committed claim, then commit the modification
        path = root / "claims" / f"{claim['id']}.json"
        record = dict(claim)
        record["statement"] = "rewritten statement"
        path.write_text(dumps_record(record), encoding="utf-8")
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "modify")
        assert "L-GIT-02" in rules(lint(root))

    def test_l_git_02_deletion_in_history(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        git_init(root)
        (root / "claims" / f"{claim['id']}.json").unlink()
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "delete")
        assert "L-GIT-02" in rules(lint(root))

    def test_clean_repo_passes_git_rules(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        git_init(root)
        findings = [f for f in lint(root) if f.rule.startswith("L-GIT")]
        assert findings == []

    def test_no_git_history_yet_only_git_03(self, root: Path) -> None:
        # fresh repo, records staged but uncommitted: L-GIT-03 (uncommitted),
        # not L-GIT-02 (history is empty) or L-GIT-01 (it is a repo).
        claim = make_claim()
        write(root, "claims", claim)
        git(root, "init", "-q")
        git(root, "add", "-A")
        found = rules(lint(root))
        assert "L-GIT-03" in found
        assert "L-GIT-02" not in found
        assert "L-GIT-01" not in found


class TestSortFindings:
    def test_sorted_by_rule_then_path(self) -> None:
        a = Finding("L-JSON-01", "r1", "claims/a.json", "d", "x")
        b = Finding("L-GIT-01", "", "root", "d", "x")
        c = Finding("L-CHAIN-01", "r2", "claims/c.json", "d", "x")
        d = Finding("L-CHAIN-01", "r3", "claims/b.json", "d", "x")
        assert sort_findings([b, c, a, d]) == [a, d, c, b]

    def test_lint_never_writes(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        before = {p: p.read_text(encoding="utf-8") for p in root.rglob("*.json")}
        lint(root)
        after = {p: p.read_text(encoding="utf-8") for p in root.rglob("*.json")}
        assert before == after
