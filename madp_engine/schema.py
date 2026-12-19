"""Minimal JSON-schema subset validator (required, type, enum) so CI needs no extra package."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "schemas"
_T = {"string": str, "integer": int, "number": (int, float), "array": (list, tuple), "object": dict,
      "boolean": bool}


def load(name: str) -> dict:
    return json.loads((ROOT / f"{name}.schema.json").read_text(encoding="utf-8"))


def errors(row: dict, schema: dict) -> list[str]:
    out = [f"missing {k}" for k in schema.get("required", []) if k not in row]
    for k, spec in schema.get("properties", {}).items():
        if k not in row or row[k] is None:
            continue
        t = spec.get("type")
        if t and not isinstance(row[k], _T[t]) or (t == "integer" and isinstance(row[k], bool)):
            out.append(f"{k}: expected {t}, got {type(row[k]).__name__}")
        if "enum" in spec and row[k] not in spec["enum"]:
            out.append(f"{k}: {row[k]!r} not in {spec['enum']}")
    return out
