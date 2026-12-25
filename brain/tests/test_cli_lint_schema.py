"""CLI tests for `brain lint` and `brain schema`, plus the crash handler."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import assert_skill_rule, git_init, make_claim, out_json, write

from aibom_brain.cli import build_parser, main
from aibom_brain.errors import OperationalError


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    for dirname in ("claims", "assessments", "proposals", "dispositions"):
        (tmp_path / dirname).mkdir()
    return tmp_path


class TestLintVerb:
    def test_clean_exit_0_envelope(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        git_init(root)
        assert main(["lint", "--root", str(root)]) == 0
        capsys.readouterr()  # exit 0: clean stdout parse is implied below
        rc = main(["lint", "--root", str(root)])
        assert rc == 0
        # exact compact shape pin for the clean lint envelope
        assert capsys.readouterr().out == '{"ok":true,"count":0,"findings":[]}\n'

    def test_findings_exit_3_envelope(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        (root / "claims" / "bad.json").write_text("{oops", encoding="utf-8")
        rc = main(["lint", "--root", str(root)])
        assert rc == 3
        out = json.loads(assert_skill_rule(rc, capsys))
        assert out["ok"] is False
        assert out["count"] == len(out["findings"]) >= 1
        assert all(
            set(f) == {"rule", "record_id", "path", "detail", "remediation"}
            for f in out["findings"]
        )
        rules = [f["rule"] for f in out["findings"]]
        assert "L-JSON-01" in rules
        assert "L-GIT-01" in rules  # tmp root is not a git repo

    def test_uncommitted_change_l_git_03(
        self, root: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        git_init(root)
        (root / "claims" / f"{claim['id']}.json").write_text(
            (root / "claims" / f"{claim['id']}.json").read_text(encoding="utf-8").upper(),
            encoding="utf-8",
        )
        rc = main(["lint", "--root", str(root)])
        assert rc == 3
        rules = [f["rule"] for f in json.loads(assert_skill_rule(rc, capsys))["findings"]]
        assert "L-GIT-03" in rules


class TestSchemaVerb:
    def test_default_is_cli(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema"]) == 0
        out = out_json(capsys)
        assert out["format_version"] == "1.0.0"

    def test_cli_contract_structure(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        out = out_json(capsys)
        assert set(out) == {"format_version", "commands", "enums", "exit_codes", "ids"}
        assert set(out["commands"]) == {
            "propose",
            "list",
            "show",
            "export",
            "import",
            "lint",
            "schema",
            "accept",
            "return",
        }
        for name, command in out["commands"].items():
            assert set(command) == {"args", "flags", "stdout"}, name
            assert isinstance(command["args"], list)
            assert isinstance(command["flags"], dict)

    def test_cli_root_flag_shape(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        flags = out_json(capsys)["commands"]
        expected = {"arg": "path", "required": False, "note": "default: $BRAIN_LEDGER_ROOT"}
        for name in ("propose", "list", "show", "export", "import", "lint", "accept", "return"):
            assert flags[name]["flags"]["--root"] == expected, name
        assert "--root" not in flags["schema"]["flags"]

    def test_cli_import_command_shape(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        command = out_json(capsys)["commands"]["import"]
        assert command["args"] == []
        assert set(command["flags"]) == {"--root", "--file", "--reviewer", "--yes"}
        assert command["flags"]["--file"]["required"] is True
        assert command["flags"]["--root"]["required"] is False
        assert command["flags"]["--reviewer"] == {"arg": "string"}
        assert command["flags"]["--file"]["note"] == "- reads NDJSON rows from stdin"

        # the published contract must match what the real parser accepts
        parser = build_parser()
        args = parser.parse_args(["import", "--file", "m.ndjson"])
        assert args.command == "import"
        assert args.file == "m.ndjson"
        assert args.root is None
        assert args.reviewer is None
        assert args.yes is False
        with pytest.raises(SystemExit) as excinfo:  # --file is required
            parser.parse_args(["import"])
        assert excinfo.value.code == 2
        # representative full argv: --file - reads the manifest from stdin
        parsed = parser.parse_args(
            ["import", "--root", "led", "--file", "-", "--reviewer", "alice", "--yes"]
        )
        assert parsed.root == Path("led")  # "arg": "path"
        assert parsed.file == "-"
        assert parsed.reviewer == "alice"  # "arg": "string"
        assert parsed.yes is True  # "arg": None (store_true)

    def test_cli_exact_compact_stdout(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        text = capsys.readouterr().out
        assert text.endswith("}\n")
        out = json.loads(text)
        # compact: no spaces after separators
        assert '"format_version":"1.0.0"' in text
        assert text == json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n"

    def test_cli_enums_extracted_from_schemas(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        enums = out_json(capsys)["enums"]
        assert enums["assessment.verdict"] == ["supported", "contradicted", "inconclusive"]
        assert enums["proposal.kind"] == ["claim", "assessment"]
        assert enums["proposal.verdict"] == ["supported", "contradicted", "inconclusive"]
        assert enums["disposition.status"] == ["returned"]
        # derived-state literals, bare keys
        assert enums["standing"] == ["unassessed", "supported", "contradicted", "inconclusive"]
        assert enums["proposal_status"] == ["accepted", "returned", "pending"]

    def test_exit_codes_block(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        out = out_json(capsys)
        assert set(out["exit_codes"]) == {"0", "1", "2", "3", "4", "5"}
        assert out["exit_codes"]["3"] == (
            "findings or validation refusal; stdout carries the findings envelope"
        )

    def test_ids_block(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "cli"]) == 0
        ids = out_json(capsys)["ids"]
        assert set(ids) == {"pattern", "prefixes", "resolution"}
        assert ids["prefixes"] == {"claim": "c-", "assessment": "a-", "proposal": "p-"}

    def test_record_kind_emits_packaged_schema(self, capsys: pytest.CaptureFixture[str]) -> None:
        from aibom_brain.validate import load_schema

        assert main(["schema", "claim"]) == 0
        assert out_json(capsys) == load_schema("claim")
        assert main(["schema", "disposition"]) == 0
        assert out_json(capsys) == load_schema("disposition")

    def test_compact_stdout_exact(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["schema", "disposition"]) == 0
        expected = json.dumps(
            json.loads(capsys.readouterr().out), separators=(",", ":"), ensure_ascii=False
        )
        capsys.readouterr()
        assert main(["schema", "disposition"]) == 0
        assert capsys.readouterr().out == expected + "\n"

    def test_invalid_kind_exit_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["schema", "wrong"])
        assert excinfo.value.code == 2
        assert capsys.readouterr().out == ""


class TestCrashHandler:
    def test_operational_error_exit_1(
        self, root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(root: Path) -> dict:
            raise OperationalError("disk exploded")

        monkeypatch.setattr("aibom_brain.verbs.lint.run", boom)
        rc = main(["lint", "--root", str(root)])
        assert rc == 1
        err_text = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        err = json.loads(err_text.splitlines()[-1])
        assert err == {"error": {"type": "OperationalError", "message": "disk exploded"}}

    def test_unexpected_exception_exit_1(
        self, root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(root: Path) -> dict:
            raise RuntimeError("surprise")

        monkeypatch.setattr("aibom_brain.verbs.lint.run", boom)
        rc = main(["lint", "--root", str(root)])
        assert rc == 1
        err_text = capsys.readouterr().err
        assert assert_skill_rule(rc, capsys) == ""
        err = json.loads(err_text.splitlines()[-1])
        assert err["error"]["type"] == "OperationalError"
        assert "RuntimeError" in err["error"]["message"]

    def test_bare_brain_prints_help_exit_0(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([]) == 0
        captured = capsys.readouterr()
        assert "usage: brain" in captured.out
        assert "propose" in captured.out
