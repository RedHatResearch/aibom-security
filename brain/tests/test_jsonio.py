"""Tests for strict JSON discipline: decode, canonical form, dumps, emission."""

from __future__ import annotations

import json

import pytest

from aibom_brain.jsonio import (
    DuplicateKeyError,
    canonical_json,
    dumps_record,
    emit_json,
    strict_loads,
)


class TestStrictLoads:
    def test_accepts_valid_json(self) -> None:
        assert strict_loads('{"a": 1, "b": [true, null]}') == {"a": 1, "b": [True, None]}

    def test_rejects_duplicate_keys(self) -> None:
        with pytest.raises(DuplicateKeyError):
            strict_loads('{"a": 1, "a": 2}')

    def test_rejects_duplicate_nested_keys(self) -> None:
        with pytest.raises(ValueError):
            strict_loads('{"outer": {"x": 1, "x": 2}}')

    def test_rejects_nan(self) -> None:
        with pytest.raises(ValueError, match="non-standard JSON constant"):
            strict_loads('{"a": NaN}')

    def test_rejects_infinity(self) -> None:
        with pytest.raises(ValueError, match="non-standard JSON constant"):
            strict_loads('{"a": Infinity}')

    def test_rejects_negative_infinity(self) -> None:
        with pytest.raises(ValueError, match="non-standard JSON constant"):
            strict_loads('{"a": -Infinity}')

    def test_accepts_regular_floats(self) -> None:
        assert strict_loads('{"a": 1.5}') == {"a": 1.5}

    def test_accepts_empty_object_and_array(self) -> None:
        assert strict_loads('{"a": [], "b": {}}') == {"a": [], "b": {}}


class TestCanonicalJson:
    def test_sorted_keys_and_compact_separators(self) -> None:
        result = canonical_json({"b": 2, "a": 1})
        assert result == b'{"a":1,"b":2}'

    def test_idempotent(self) -> None:
        obj = {"z": [3, {"y": "é"}], "a": None, "m": True}
        once = canonical_json(obj)
        assert canonical_json(json.loads(once.decode("utf-8"))) == once

    def test_key_order_irrelevant(self) -> None:
        assert canonical_json({"a": 1, "b": 2}) == canonical_json({"b": 2, "a": 1})

    def test_non_ascii_unescaped(self) -> None:
        assert b"\xc3\xa9" in canonical_json({"a": "é"})

    def test_returns_bytes(self) -> None:
        assert isinstance(canonical_json({}), bytes)


class TestDumpsRecord:
    def test_two_space_indent_and_trailing_newline(self) -> None:
        text = dumps_record({"a": 1, "b": {"c": [1, 2]}})
        assert text.endswith("}\n")
        assert text == '{\n  "a": 1,\n  "b": {\n    "c": [\n      1,\n      2\n    ]\n  }\n}\n'

    def test_preserves_written_key_order(self) -> None:
        text = dumps_record({"z": 1, "a": 2})
        assert text.index('"z"') < text.index('"a"')


class TestEmitJson:
    def test_compact_with_trailing_newline(self) -> None:
        assert emit_json({"a": 1, "b": [1, 2]}) == '{"a":1,"b":[1,2]}\n'

    def test_parses_back(self) -> None:
        out = emit_json({"ok": False, "count": 2, "findings": [{"rule": "L-GIT-01"}]})
        assert json.loads(out) == {"ok": False, "count": 2, "findings": [{"rule": "L-GIT-01"}]}
