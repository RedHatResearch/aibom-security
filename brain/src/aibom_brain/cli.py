"""brain CLI: argparse tree, dispatch, and the single exit-code mapping.

Only this module maps exceptions to exit codes (SKILL rule: stdout parses on
exit 3 and only 3 among nonzero codes):
0 ok; 1 unexpected crash (stderr JSON); 2 usage; 3 findings envelope on stdout;
4 not found; 5 conflict. Verb handlers return a payload (or pre-rendered text)
and never call sys.exit.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from aibom_brain.errors import BrainError, NotFoundError, OperationalError, RefusalError
from aibom_brain.jsonio import emit_json
from aibom_brain.verbs import UsageError
from aibom_brain.verbs import accept as accept_verb
from aibom_brain.verbs import export as export_verb
from aibom_brain.verbs import import_ as import_verb
from aibom_brain.verbs import lint as lint_verb
from aibom_brain.verbs import list as list_verb
from aibom_brain.verbs import propose as propose_verb
from aibom_brain.verbs import return_ as return_verb
from aibom_brain.verbs import schema as schema_verb
from aibom_brain.verbs import show as show_verb
from aibom_brain.verbs.export import EXPORT_KINDS
from aibom_brain.verbs.list import STANDINGS
from aibom_brain.verbs.schema import KINDS as SCHEMA_KINDS

_ROOT_HELP = "ledger root directory (default: $BRAIN_LEDGER_ROOT)"

_PROPOSE_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain propose --file proposal.json
  cat proposal.json | brain propose --root ~/ledger --file -"""

_LIST_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain list
  brain list --root ~/ledger --standing supported --limit 10
  brain list --root ~/ledger --source huggingface.co --has-pending"""

_SHOW_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain show c-abc123def456
  brain show --root ~/ledger p-ab12"""

_EXPORT_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain export
  brain export --root ~/ledger --format ndjson --kind claims"""

_IMPORT_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain import --file manifest.ndjson
  brain import --root ~/ledger --file manifest.ndjson --reviewer alice --yes"""

_LINT_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain lint
  brain lint --root ~/ledger"""

_SCHEMA_EPILOG = """examples:
  brain schema
  brain schema claim"""

_ACCEPT_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain accept p-ab12
  brain accept --root ~/ledger --reviewer alice --yes p-ab12"""

_RETURN_EPILOG = """examples (BRAIN_LEDGER_ROOT set):
  brain return --reason duplicate --note "already covered" p-ab12
  brain return --root ~/ledger --reason duplicate --note "already covered" p-ab12"""


def build_parser() -> argparse.ArgumentParser:
    """The full brain command tree; every subcommand has --help with examples."""
    parser = argparse.ArgumentParser(
        prog="brain",
        description="Agent-propose, human-ratify ledger for research claims.",
        epilog="Run `brain <command> --help` for examples.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    _add(
        sub,
        "propose",
        "append a proposal (agent-facing)",
        _PROPOSE_EPILOG,
        _propose_args,
    )
    _add(sub, "list", "list claims with derived standing", _LIST_EPILOG, _list_args)
    _add(
        sub,
        "show",
        "show a claim, assessment, or proposal record",
        _SHOW_EPILOG,
        _show_args,
    )
    _add(
        sub,
        "export",
        "export ledger records as JSON or NDJSON",
        _EXPORT_EPILOG,
        _export_args,
    )
    _add(
        sub,
        "import",
        "bulk-ratify pre-decided records into the ledger (human-only)",
        _IMPORT_EPILOG,
        _import_args,
    )
    _add(sub, "lint", "run every lint rule over the ledger", _LINT_EPILOG, _lint_args)
    _add(
        sub,
        "schema",
        "emit a record schema or the CLI contract",
        _SCHEMA_EPILOG,
        _schema_args,
    )
    _add(
        sub,
        "accept",
        "ratify a proposal into ledger records (human-only)",
        _ACCEPT_EPILOG,
        _accept_args,
    )
    _add(
        sub,
        "return",
        "disposition a proposal back as returned (human-only)",
        _RETURN_EPILOG,
        _return_args,
    )
    return parser


def _add(
    sub: Any,
    name: str,
    help_text: str,
    epilog: str,
    add_args: Any,
) -> None:
    parser = sub.add_parser(
        name,
        help=help_text,
        description=help_text,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_args(parser)


def _root_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=False, type=Path, help=_ROOT_HELP)


def _propose_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("--file", required=True, help="proposal JSON file path, or - for stdin")


def _list_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("--source", help="substring match on any evidence[].source")
    parser.add_argument("--standing", choices=STANDINGS, help="filter by derived standing")
    parser.add_argument(
        "--has-pending", action="store_true", help="only claims with a pending proposal"
    )
    parser.add_argument("--limit", type=int, default=50, help="max items (default 50; 0 = all)")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N items")


def _show_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("ref", help="record id or typed prefix (c-/a-/p-)")


def _export_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("--format", choices=("json", "ndjson"), default="json")
    parser.add_argument("--kind", choices=EXPORT_KINDS, default=None)


def _import_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("--file", required=True, help="NDJSON manifest file path, or - for stdin")
    parser.add_argument("--reviewer", help="override ratifier resolution")
    parser.add_argument("--yes", action="store_true", help="confirm without a TTY check")


def _lint_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)


def _schema_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("kind", nargs="?", choices=SCHEMA_KINDS, default="cli")


def _accept_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("--reviewer", help="override reviewer resolution")
    parser.add_argument("--yes", action="store_true", help="confirm without a TTY check")
    parser.add_argument("ref", help="proposal id or typed prefix (p-)")


def _return_args(parser: argparse.ArgumentParser) -> None:
    _root_arg(parser)
    parser.add_argument("--reviewer", help="override reviewer resolution")
    parser.add_argument("--reason", required=True, help="why the proposal is returned")
    parser.add_argument("--note", required=True, help="free-form note for the proposer")
    parser.add_argument("--yes", action="store_true", help="confirm without a TTY check")
    parser.add_argument("ref", help="proposal id or typed prefix (p-)")


def resolve_root(flag: Path | None) -> Path:
    """--root flag wins verbatim; else $BRAIN_LEDGER_ROOT (read exactly once).

    Env values expand ~ and resolve to absolute. The resolved directory must
    contain claims/ (the ledger marker) — missing dir and missing marker are
    the same failure.
    """
    if flag is not None:
        root = flag
    else:
        value = os.environ.get("BRAIN_LEDGER_ROOT", "")
        if not value:
            raise UsageError("ledger root not set: pass --root DIR or set BRAIN_LEDGER_ROOT")
        root = Path(value).expanduser().resolve()
    if not (root / "claims").is_dir():
        raise NotFoundError(f"no ledger at {root}")
    return root


def dispatch(args: argparse.Namespace) -> Any:
    """Run the parsed command; returns the payload (or pre-rendered stdout text)."""
    match args.command:
        case "schema":
            return schema_verb.run(args.kind)
        case None:
            return None  # bare `brain`: parser prints help in main()
    root = resolve_root(args.root)
    match args.command:
        case "propose":
            return propose_verb.run(root, args.file)
        case "list":
            return list_verb.run(
                root,
                source=args.source,
                standing=args.standing,
                has_pending=args.has_pending,
                limit=args.limit,
                offset=args.offset,
            )
        case "show":
            return show_verb.run(root, args.ref)
        case "export":
            return export_verb.run(root, fmt=args.format, kind=args.kind)
        case "import":
            return import_verb.run(root, args.file, reviewer=args.reviewer, yes=args.yes)
        case "lint":
            return lint_verb.run(root)
        case "accept":
            return accept_verb.run(root, args.ref, reviewer=args.reviewer, yes=args.yes)
        case "return":
            return return_verb.run(
                root,
                args.ref,
                reason=args.reason,
                note=args.note,
                reviewer=args.reviewer,
                yes=args.yes,
            )
    raise OperationalError(f"unhandled command: {args.command}")  # pragma: no cover


def main(argv: list[str] | None = None) -> int:
    """Entry point: parse, dispatch, map the result to stdout and an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        payload = dispatch(args)
    except BrainError as exc:
        return _fail(exc)
    except Exception as exc:  # noqa: BLE001 — the crash handler is the point
        return _fail(OperationalError(f"{type(exc).__name__}: {exc}"))
    if isinstance(payload, str):  # pre-rendered (export) — emit as-is
        sys.stdout.write(payload)
    elif payload is not None:
        sys.stdout.write(emit_json(payload))
    return 0


def _fail(exc: BrainError) -> int:
    """Map a BrainError to stderr/stdout output and its exit code."""
    if isinstance(exc, RefusalError):
        envelope = {
            "ok": False,
            "count": len(exc.findings),
            "findings": [f.to_json() for f in exc.findings],
        }
        sys.stdout.write(emit_json(envelope))
        sys.stderr.write(f"brain: {exc.message}\n")
    elif isinstance(exc, OperationalError):
        sys.stderr.write(emit_json({"error": {"type": type(exc).__name__, "message": exc.message}}))
    else:
        sys.stderr.write(f"brain: {exc.message}\n")
    return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
