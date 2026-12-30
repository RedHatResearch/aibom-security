"""Deterministic generation of schemas, contracts, policies, registry, and fixtures.

``--check`` builds the same tree into a temporary directory and compares bytes,
so stale artifacts and orphaned files in the managed output directories fail.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

from pbench.records.authoring.contracts import contract_index, policy_index
from pbench.records.authoring.verification import (
    VerificationError,
    build_all_artifacts,
    verify_all,
)
from pbench.records.canonical import normalise_json_bytes

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECORDS_DIR = PACKAGE_ROOT / "records"
# Source checkout: <repo>/provenancebench/src/pbench/records/generate.py.
# Fall back to the working tree when installed outside the repository.
CONTRACTS_DOCS_DIR = PACKAGE_ROOT.parent / "docs" / "records" / "contracts"
if not CONTRACTS_DOCS_DIR.is_dir():
    CONTRACTS_DOCS_DIR = Path.cwd() / "docs" / "records" / "contracts"

MANAGED_DIRS = ("schemas", "contracts", "policies", "registry")
FIXTURE_DIRNAME = "fixtures"


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def render_tree(
    artifacts: dict[str, Any],
    *,
    output_dir: Path,
    fixture_dir: Path | None = None,
) -> dict[Path, bytes]:
    """Render the complete managed tree into memory (path -> bytes)."""
    files: dict[Path, bytes] = {}
    for name, schema in artifacts["schemas"].items():
        files[output_dir / "schemas" / name] = normalise_json_bytes(schema)
    for domain, artifact in artifacts["contracts"].items():
        files[output_dir / "contracts" / f"{domain}.json"] = artifact.body
    files[output_dir / "contracts" / "index.json"] = normalise_json_bytes(
        contract_index(artifacts["contracts"])
    )
    for filename, (data, _) in artifacts["policies"].items():
        files[output_dir / "policies" / filename] = data
    files[output_dir / "policies" / "index.json"] = normalise_json_bytes(
        policy_index(artifacts["policies"])
    )
    files[output_dir / "registry" / "index.json"] = artifacts["registry_bytes"]

    fixtures = artifacts["fixtures"]
    target_fixture_dir = fixture_dir if fixture_dir is not None else output_dir / FIXTURE_DIRNAME
    for path, record in fixtures.valid.items():
        files[target_fixture_dir / "valid" / path] = normalise_json_bytes(record)
    for path, record in fixtures.invalid.items():
        files[target_fixture_dir / path] = normalise_json_bytes(record)
    for path, data in fixtures.raw_invalid.items():
        files[target_fixture_dir / path] = data
    for hex_value, data in fixtures.artifacts.items():
        files[target_fixture_dir / "artifacts" / "sha256" / hex_value] = data
    files[target_fixture_dir / "artifacts" / "index.json"] = normalise_json_bytes(
        fixtures.artifact_index
    )
    files[target_fixture_dir / "index.json"] = normalise_json_bytes(fixtures.index)
    return files


def write_tree(files: dict[Path, bytes]) -> None:
    for path, data in files.items():
        _write(path, data)


def _managed_paths(root: Path, fixture_root: Path) -> set[Path]:
    paths: set[Path] = set()
    for name in MANAGED_DIRS:
        directory = root / name
        if directory.exists():
            paths.update(path for path in directory.rglob("*") if path.is_file())
    if fixture_root.exists():
        paths.update(path for path in fixture_root.rglob("*") if path.is_file())
    return paths


def generate(
    *,
    output_dir: Path = DEFAULT_RECORDS_DIR,
    fixture_dir: Path | None = None,
    check: bool = False,
) -> int:
    """Generate artifacts, or verify them byte-for-byte with ``check=True``."""
    artifacts = build_all_artifacts()
    verify_all(artifacts, CONTRACTS_DOCS_DIR)
    if fixture_dir is None:
        fixture_dir = output_dir / FIXTURE_DIRNAME
    files = render_tree(artifacts, output_dir=output_dir, fixture_dir=fixture_dir)

    if check:
        with tempfile.TemporaryDirectory(prefix="pbench-records-") as temp_dir:
            staged = Path(temp_dir)
            staged_fixture_dir = staged / "fixtures"
            staged_files = render_tree(artifacts, output_dir=staged, fixture_dir=staged_fixture_dir)
            write_tree(staged_files)
            # Fixture files were staged under <temp>/fixtures but belong under
            # the caller's selected fixture directory.
            expected = {
                (fixture_dir / path.relative_to(staged_fixture_dir))
                if path.is_relative_to(staged_fixture_dir)
                else (output_dir / path.relative_to(staged))
                if path.is_relative_to(staged)
                else path: data
                for path, data in staged_files.items()
            }
        actual_paths = _managed_paths(output_dir, fixture_dir)
        expected_paths = set(expected)
        errors: list[str] = []
        for path in sorted(expected_paths - actual_paths):
            errors.append(f"missing: {path}")
        for path in sorted(actual_paths - expected_paths):
            errors.append(f"orphan: {path}")
        for path in sorted(expected_paths & actual_paths):
            if path.read_bytes() != expected[path]:
                errors.append(f"drift: {path}")
        if errors:
            raise VerificationError("generated tree is out of date:\n" + "\n".join(errors))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    write_tree(files)
    expected_paths = set(files)
    for path in _managed_paths(output_dir, fixture_dir) - expected_paths:
        path.unlink()
    return 0


def verify(
    *,
    output_dir: Path = DEFAULT_RECORDS_DIR,
    fixture_dir: Path | None = None,
    docs_dir: Path = CONTRACTS_DOCS_DIR,
) -> int:
    """Verify schemas, fixtures, registry, ids, and contract examples."""
    artifacts = build_all_artifacts()
    examples = verify_all(artifacts, docs_dir)
    if fixture_dir is None:
        fixture_dir = output_dir / FIXTURE_DIRNAME
    expected = render_tree(artifacts, output_dir=output_dir, fixture_dir=fixture_dir)
    errors: list[str] = []
    for path, data in sorted(expected.items()):
        if not path.is_file():
            errors.append(f"missing: {path}")
        elif path.read_bytes() != data:
            errors.append(f"drift: {path}")
    if errors:
        raise VerificationError("generated files failed verification:\n" + "\n".join(errors))
    return examples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pbench-records",
        description="Generate and verify the #78 assessment record pack.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser("generate", help="write generated artifacts")
    generate_parser.add_argument(
        "--check",
        action="store_true",
        help="build to a temporary directory and fail on drift or orphans",
    )
    generate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RECORDS_DIR,
        help=f"artifact root (default: {DEFAULT_RECORDS_DIR})",
    )
    generate_parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help="fixture output directory (default: <output-dir>/fixtures)",
    )

    verify_parser = subparsers.add_parser("verify", help="verify generated artifacts")
    verify_parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RECORDS_DIR,
        help=f"artifact root (default: {DEFAULT_RECORDS_DIR})",
    )
    verify_parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help="fixture directory (default: <output-dir>/fixtures)",
    )
    verify_parser.add_argument(
        "--docs-dir",
        type=Path,
        default=CONTRACTS_DOCS_DIR,
        help=f"contract markdown directory (default: {CONTRACTS_DOCS_DIR})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            generate(
                output_dir=args.output_dir,
                fixture_dir=args.fixture_dir,
                check=args.check,
            )
            if args.check:
                print("pbench-records: generated tree is current")
            else:
                print(f"pbench-records: wrote artifacts under {args.output_dir}")
                print(
                    "pbench-records: fixtures written under "
                    f"{args.fixture_dir or args.output_dir / FIXTURE_DIRNAME}"
                )
        elif args.command == "verify":
            examples = verify(
                output_dir=args.output_dir,
                fixture_dir=args.fixture_dir,
                docs_dir=args.docs_dir,
            )
            print(f"pbench-records: verification passed ({examples} contract examples)")
        else:  # pragma: no cover - argparse enforces commands
            parser.error(f"unknown command {args.command}")
    except (VerificationError, OSError, ValueError) as exc:
        print(f"pbench-records: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
