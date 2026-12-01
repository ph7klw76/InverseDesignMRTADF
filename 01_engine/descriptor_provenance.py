"""Hash-verified provenance sidecars for scientific descriptor CSV files."""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd

MANIFEST_SCHEMA = "descriptor_csv_provenance_v1"


class ProvenanceError(RuntimeError):
    pass


def sha256_file(path, block_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar_path(csv_path):
    return str(csv_path) + ".manifest.json"


def file_records(paths):
    records = []
    for path in sorted({os.path.abspath(str(p)) for p in paths}):
        if os.path.isfile(path):
            records.append({
                "path": path,
                "size": int(os.path.getsize(path)),
                "sha256": sha256_file(path),
            })
    return records


def write_descriptor_csv_manifest(csv_path, descriptor_kind, producer,
                                  settings=None, source_files=None,
                                  source_batches=None):
    csv_path = os.path.abspath(str(csv_path))
    df = pd.read_csv(csv_path)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "descriptor_kind": str(descriptor_kind),
        "csv": {
            "path": csv_path,
            "sha256": sha256_file(csv_path),
            "rows": int(len(df)),
            "columns": [str(c) for c in df.columns],
        },
        "producer": producer,
        "settings": settings or {},
        "source_files": file_records(source_files or []),
        "source_batches": source_batches or [],
    }
    with open(sidecar_path(csv_path), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest


def verify_descriptor_csv_manifest(csv_path, expected_kind=None,
                                   expected_settings=None,
                                   expected_producer=None):
    csv_path = os.path.abspath(str(csv_path))
    manifest_path = sidecar_path(csv_path)
    if not os.path.isfile(manifest_path):
        raise ProvenanceError(f"missing provenance sidecar: {manifest_path}")
    try:
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception as exc:
        raise ProvenanceError(f"unreadable provenance sidecar: {exc}") from exc
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ProvenanceError(
            f"unsupported provenance schema: {manifest.get('schema')!r}")
    if expected_kind and manifest.get("descriptor_kind") != expected_kind:
        raise ProvenanceError(
            f"descriptor kind {manifest.get('descriptor_kind')!r}, "
            f"expected {expected_kind!r}")
    producer = manifest.get("producer") or {}
    for key, expected in (expected_producer or {}).items():
        if producer.get(key) != expected:
            raise ProvenanceError(
                f"manifest producer {key!r}={producer.get(key)!r}, "
                f"expected {expected!r}")
    csv_meta = manifest.get("csv") or {}
    actual_hash = sha256_file(csv_path)
    if csv_meta.get("sha256") != actual_hash:
        raise ProvenanceError("CSV SHA256 does not match its provenance sidecar")
    df = pd.read_csv(csv_path)
    if int(csv_meta.get("rows", -1)) != len(df):
        raise ProvenanceError("CSV row count does not match its provenance sidecar")
    if list(csv_meta.get("columns") or []) != [str(c) for c in df.columns]:
        raise ProvenanceError("CSV columns do not match its provenance sidecar")
    settings = manifest.get("settings") or {}
    for key, expected in (expected_settings or {}).items():
        if key not in settings:
            raise ProvenanceError(f"manifest does not declare required setting {key!r}")
        actual = settings[key]
        if isinstance(expected, float):
            try:
                same = abs(float(actual) - expected) <= 1e-12
            except Exception:
                same = False
        else:
            same = actual == expected
        if not same:
            raise ProvenanceError(
                f"manifest setting {key!r}={actual!r}, expected {expected!r}")
    return manifest
