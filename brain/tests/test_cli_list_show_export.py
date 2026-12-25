"""CLI tests for `brain list`, `show`, `export`: filters, views, exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import (
    assert_skill_rule,
    make_assessment,
    make_claim,
    make_disposition,
    make_proposal_claim,
    out_json,
    write,
)

from aibom_brain.cli import main


class TestList:
    def test_envelope_shape(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assert main(["list", "--root", str(root)]) == 0
        out = out_json(capsys)
        assert set(out) == {"items", "total", "limit", "offset", "truncated"}
        assert out["total"] == 1
        assert out["limit"] == 50
        assert out["offset"] == 0
        assert out["truncated"] is False
        assert out["items"] == [
            {
                "id": claim["id"],
                "statement": claim["statement"],
                "standing": "unassessed",
                "pending": False,
            }
        ]

    def test_sorted_by_id(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        for statement in ("aaa", "bbb", "ccc"):
            write(root, "claims", make_claim(statement))
        assert main(["list", "--root", str(root)]) == 0
        items = out_json(capsys)["items"]
        assert [i["id"] for i in items] == sorted(i["id"] for i in items)

    def test_standing_filter(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim_a = make_claim("aaa")
        claim_b = make_claim("bbb")
        write(root, "claims", claim_a)
        write(root, "claims", claim_b)
        write(root, "assessments", make_assessment(str(claim_a["id"]), verdict="supported"))
        assert main(["list", "--root", str(root), "--standing", "supported"]) == 0
        out = out_json(capsys)
        assert [i["id"] for i in out["items"]] == [claim_a["id"]]
        assert main(["list", "--root", str(root), "--standing", "unassessed"]) == 0
        assert [i["id"] for i in out_json(capsys)["items"]] == [claim_b["id"]]

    def test_standing_invalid_exit_2(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["list", "--root", str(root), "--standing", "wrong"])
        assert excinfo.value.code == 2
        assert capsys.readouterr().out == ""

    def test_source_filter(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        claim["evidence"] = [{"source": "https://huggingface.co/x", "pin": "p"}]
        write(root, "claims", claim)
        write(root, "claims", make_claim("bbb"))
        assert main(["list", "--root", str(root), "--source", "huggingface"]) == 0
        assert [i["id"] for i in out_json(capsys)["items"]] == [claim["id"]]

    def test_has_pending(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim("aaa")
        write(root, "claims", claim)
        write(root, "claims", make_claim("bbb"))
        proposal = make_proposal_claim("aaa")
        write(root, "proposals", proposal)
        assert main(["list", "--root", str(root), "--has-pending"]) == 0
        out = out_json(capsys)
        assert [i["id"] for i in out["items"]] == [claim["id"]]
        assert out["items"][0]["pending"] is True

    def test_limit_offset_truncated(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        for statement in ("aaa", "bbb", "ccc"):
            write(root, "claims", make_claim(statement))
        assert main(["list", "--root", str(root), "--limit", "2"]) == 0
        out = out_json(capsys)
        assert out["total"] == 3
        assert out["limit"] == 2
        assert out["truncated"] is True
        assert len(out["items"]) == 2
        assert main(["list", "--root", str(root), "--limit", "2", "--offset", "1"]) == 0
        out = out_json(capsys)
        assert out["offset"] == 1
        assert len(out["items"]) == 2
        assert main(["list", "--root", str(root), "--limit", "0"]) == 0
        assert len(out_json(capsys)["items"]) == 3

    def test_missing_claims_dir_exit_4(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = main(["list", "--root", str(tmp_path)])
        assert rc == 4
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "brain:" in err

    def test_corrupt_chain_exit_3(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        cid = str(claim["id"])
        # fork: two assessments supersede the same predecessor's successor chain
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(
            root,
            "assessments",
            make_assessment(cid, rid="a-000000000002", supersedes="a-000000000001"),
        )
        write(
            root,
            "assessments",
            make_assessment(cid, rid="a-000000000003", supersedes="a-000000000001"),
        )
        rc = main(["list", "--root", str(root)])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert out["findings"][0]["rule"] == "L-CHAIN-02"


class TestShow:
    def test_claim_view(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        first = make_assessment(str(claim["id"]), rid="a-000000000001")
        second = make_assessment(
            str(claim["id"]), rid="a-000000000002", supersedes="a-000000000001"
        )
        write(root, "assessments", first)
        write(root, "assessments", second)
        proposal = make_proposal_claim("different claim")
        write(root, "proposals", proposal)
        assert main(["show", "--root", str(root), str(claim["id"])]) == 0
        out = out_json(capsys)
        assert set(out) == {"claim", "assessments", "proposals"}
        assert out["claim"] == claim
        assert [a["id"] for a in out["assessments"]] == ["a-000000000001", "a-000000000002"]
        assert out["proposals"] == []

    def test_claim_view_includes_targeting_proposals(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        proposal = make_proposal_claim(claim["statement"])
        write(root, "proposals", proposal)
        assert main(["show", "--root", str(root), str(claim["id"])]) == 0
        out = out_json(capsys)
        assert [p["id"] for p in out["proposals"]] == [proposal["id"]]
        assert set(out["proposals"][0]) == {"id", "kind", "status", "proposed_by", "proposed_at"}
        assert out["proposals"][0]["status"] == "pending"

    def test_prefix_resolution(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        prefix = str(claim["id"])[:6]
        assert main(["show", "--root", str(root), prefix]) == 0
        assert out_json(capsys)["claim"] == claim

    def test_unknown_id_exit_4(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        rc = main(["show", "--root", str(root), "c-ffffffffffff"])
        assert rc == 4
        assert assert_skill_rule(rc, capsys) == ""

    def test_ambiguous_prefix_exit_4(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"]), rid="a-000000000001"))
        write(root, "assessments", make_assessment(str(claim["id"]), rid="a-000000000002"))
        rc = main(["show", "--root", str(root), "a-00000000000"])
        assert rc == 4
        err = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        assert "ambiguous" in err

    def test_bare_prefix_exit_4(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        rc = main(["show", "--root", str(root), "000000000001"])
        assert rc == 4
        assert assert_skill_rule(rc, capsys) == ""

    def test_proposal_view(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        assert main(["show", "--root", str(root), str(proposal["id"])]) == 0
        out = out_json(capsys)
        assert set(out) == {"proposal", "status"}
        assert out["status"] == "pending"

    def test_proposal_view_returned(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        assert main(["show", "--root", str(root), str(proposal["id"])]) == 0
        assert out_json(capsys)["status"] == "returned"

    def test_assessment_view(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assessment = make_assessment(str(claim["id"]))
        write(root, "assessments", assessment)
        assert main(["show", "--root", str(root), "a-000000000001"]) == 0
        out = out_json(capsys)
        assert set(out) == {"assessment", "claim"}
        assert out["assessment"] == assessment
        assert out["claim"] == claim

    def test_corrupt_chain_exit_3(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        cid = str(claim["id"])
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(root, "assessments", make_assessment(cid, rid="a-000000000002"))
        write(
            root,
            "assessments",
            make_assessment(cid, rid="a-000000000003", supersedes="a-000000000001"),
        )
        rc = main(["show", "--root", str(root), cid])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert out["findings"][0]["rule"] == "L-CHAIN-03"


class TestRootResolution:
    def test_env_resolves_root(
        self, root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        monkeypatch.setenv("BRAIN_LEDGER_ROOT", str(root))
        assert main(["list"]) == 0
        assert [i["id"] for i in out_json(capsys)["items"]] == [claim["id"]]

    def test_no_root_no_env_exit_2(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("BRAIN_LEDGER_ROOT", raising=False)
        rc = main(["list"])
        assert rc == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "ledger root not set" in captured.err

    def test_flag_overrides_env(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root_a = tmp_path / "a"
        (root_a / "claims").mkdir(parents=True)
        claim_a = make_claim("statement A")
        write(root_a, "claims", claim_a)
        root_b = tmp_path / "b"
        (root_b / "claims").mkdir(parents=True)
        claim_b = make_claim("statement B")
        write(root_b, "claims", claim_b)
        monkeypatch.setenv("BRAIN_LEDGER_ROOT", str(root_a))
        assert main(["list", "--root", str(root_b)]) == 0
        items = out_json(capsys)["items"]
        assert [i["id"] for i in items] == [claim_b["id"]]

    def test_env_without_claims_marker_exit_4(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        not_a_ledger = tmp_path / "not-a-ledger"
        not_a_ledger.mkdir()
        monkeypatch.setenv("BRAIN_LEDGER_ROOT", str(not_a_ledger))
        rc = main(["list"])
        assert rc == 4
        captured = capsys.readouterr()
        assert captured.out == ""
        assert f"no ledger at {not_a_ledger}" in captured.err

    def test_empty_env_is_unset_exit_2(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAIN_LEDGER_ROOT", "")
        rc = main(["list"])
        assert rc == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "ledger root not set" in captured.err


class TestExport:
    def test_json_all_kinds_keys_stable(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assessment = make_assessment(str(claim["id"]))
        write(root, "assessments", assessment)
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        assert main(["export", "--root", str(root)]) == 0
        out = out_json(capsys)
        assert set(out) == {"claims", "assessments", "proposals", "dispositions"}
        assert out["claims"] == [claim]
        assert out["assessments"] == [assessment]
        assert out["proposals"] == [proposal]
        assert len(out["dispositions"]) == 1

    def test_json_single_kind_others_empty(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assert main(["export", "--root", str(root), "--kind", "claims"]) == 0
        out = out_json(capsys)
        assert set(out) == {"claims", "assessments", "proposals", "dispositions"}
        assert out["claims"] == [claim]
        assert out["assessments"] == []
        assert out["proposals"] == []
        assert out["dispositions"] == []

    def test_superseded_included(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"]), rid="a-000000000001"))
        assert main(["export", "--root", str(root), "--kind", "assessments"]) == 0
        assert len(out_json(capsys)["assessments"]) == 1

    def test_verdict_history_preserved(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(
            root,
            "assessments",
            make_assessment(str(claim["id"]), verdict="supported", rid="a-000000000001"),
        )
        write(
            root,
            "assessments",
            make_assessment(
                str(claim["id"]),
                verdict="contradicted",
                rid="a-000000000002",
                supersedes="a-000000000001",
            ),
        )
        assert main(["export", "--root", str(root), "--kind", "assessments"]) == 0
        assessments = out_json(capsys)["assessments"]
        assert [a["verdict"] for a in assessments] == ["supported", "contradicted"]

    def test_ndjson(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        assert main(["export", "--root", str(root), "--format", "ndjson"]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0]) == claim
        assert json.loads(lines[1]) == proposal

    def test_ndjson_kind_order(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        assessment = make_assessment(str(claim["id"]))
        write(root, "assessments", assessment)
        assert main(["export", "--root", str(root), "--format", "ndjson"]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert json.loads(lines[0])["id"] == claim["id"]
        assert json.loads(lines[1])["id"] == assessment["id"]

    def test_missing_root_exit_4(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(["export", "--root", str(tmp_path / "nope")])
        assert rc == 4
        assert assert_skill_rule(rc, capsys) == ""


class TestUnknownCommand:
    def test_unknown_command_exit_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["frobnicate"])
        assert excinfo.value.code == 2
