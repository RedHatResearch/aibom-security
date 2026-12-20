"""Docs examples and carriers stay byte-identical to the generated machine pack."""

from __future__ import annotations

import json
from pathlib import Path

from pbench.records.canonical import normalise_json_bytes
from pbench.records.carriers import make_cyclonedx_bom, make_dsse, make_statement

RECORDS_ROOT = Path(__file__).resolve().parents[2] / "records"
EXAMPLES_ROOT = Path(__file__).resolve().parents[3] / "docs" / "records" / "examples"
VALID_ROOT = RECORDS_ROOT / "fixtures" / "valid"
CASE_1 = VALID_ROOT / "lineage" / "cases" / "case-1.json"
CARRIER_BUILDERS = {
    "carrier-attestation.json": make_statement,
    "carrier-dsse.json": make_dsse,
    "carrier-cdx.json": make_cyclonedx_bom,
}


def test_examples_mirror_the_machine_pack_byte_for_byte() -> None:
    expected = {
        path.relative_to(VALID_ROOT): path.read_bytes()
        for path in sorted(VALID_ROOT.rglob("*.json"))
    }
    for name in CARRIER_BUILDERS:
        expected[Path(name)] = (RECORDS_ROOT / name).read_bytes()
    mirrored = {
        path.relative_to(EXAMPLES_ROOT): path.read_bytes()
        for path in sorted(EXAMPLES_ROOT.rglob("*.json"))
    }
    assert mirrored == expected, (
        "docs/records/examples/ has drifted from the machine pack; "
        "regenerate both with pbench-records and pbench.records.carriers"
    )


def test_carriers_are_built_from_the_current_case_1_decision() -> None:
    record = json.loads(CASE_1.read_text(encoding="utf-8"))
    for name, build in CARRIER_BUILDERS.items():
        assert (RECORDS_ROOT / name).read_bytes() == normalise_json_bytes(build(record)), (
            f"{name} no longer matches the case-1 decision; rebuild it with pbench.records.carriers"
        )
