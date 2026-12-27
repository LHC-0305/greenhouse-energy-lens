"""Tests for CLI helpers, dependency sync and packaging metadata."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from greenhouse_lens.config import DATA_DICTIONARY, GROUND_TRUTH_COLUMNS
from scripts.generate_data import main as generate_main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_generates_csv_metadata_and_sha256(tmp_path):
    csv_path = tmp_path / "gen.csv"
    meta_path = tmp_path / "gen.meta.json"
    rc = generate_main(
        [
            "--preset",
            "transition",
            "--days",
            "7",
            "--seed",
            "9",
            "--out",
            str(csv_path),
            "--metadata-out",
            str(meta_path),
        ]
    )
    assert rc == 0
    raw_bytes = csv_path.read_bytes()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["csv_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
    assert meta["data_source"] == "synthetic_demo_only_not_field_measurement"
    assert meta["rows"] == 168

    df = pd.read_csv(csv_path)
    assert len(df) == 168
    assert "hour_sin" not in df.columns  # Derived helpers omitted from exported CSV.
    assert set(df.columns).issubset({item["column"] for item in DATA_DICTIONARY})
    assert df["synthetic_anomaly_flag"].sum() > 0


def test_cli_clean_and_no_label_modes(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    generate_main(["--days", "7", "--no-anomalies", "--out", str(clean_csv)])
    df_clean = pd.read_csv(clean_csv)
    assert df_clean["synthetic_anomaly_flag"].sum() == 0

    unlabeled_csv = tmp_path / "unlabeled.csv"
    generate_main(["--days", "7", "--no-labels", "--out", str(unlabeled_csv)])
    df_unlabeled = pd.read_csv(unlabeled_csv)
    for col in GROUND_TRUTH_COLUMNS:
        assert col not in df_unlabeled.columns


def test_cli_dictionary_only_and_validation_errors(tmp_path):
    md_path = tmp_path / "dict.md"
    assert generate_main(["--dictionary-only", "--dictionary-out", str(md_path)]) == 0
    text = md_path.read_text(encoding="utf-8")
    for item in DATA_DICTIONARY:
        assert item["column"] in text

    with pytest.raises(SystemExit):
        generate_main(["--dictionary-only"])
    with pytest.raises(SystemExit):
        generate_main(["--days", "3", "--out", str(tmp_path / "bad.csv")])


def _normalize_requirement(line: str) -> tuple[str, str]:
    line = line.split("#", 1)[0].strip()
    if not line or line.startswith("-"):
        return "", ""
    match = re.match(r"^([A-Za-z0-9_.-]+)\s*(.*)$", line)
    assert match is not None, f"Unparseable requirement: {line}"
    name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
    spec = match.group(2).replace(" ", "")
    return name, spec


def test_requirements_and_pyproject_dependencies_synced():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj_deps = dict(_normalize_requirement(d) for d in pyproject["project"]["dependencies"])
    req_lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    req_deps = dict(d for d in (_normalize_requirement(line) for line in req_lines) if d[0])
    assert proj_deps == req_deps
    assert set(req_deps) == {
        "numpy",
        "pandas",
        "plotly",
        "matplotlib",
        "openpyxl",
        "scikit-learn",
        "streamlit",
        "threadpoolctl",
    }

    dev_opt = dict(
        _normalize_requirement(d) for d in pyproject["project"]["optional-dependencies"]["dev"]
    )
    dev_lines = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    dev_req = dict(d for d in (_normalize_requirement(line) for line in dev_lines) if d[0])
    assert dev_opt == dev_req


def test_packaging_packages_and_script_entry_point_exist():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for pkg in pyproject["tool"]["setuptools"]["packages"]:
        init_file = ROOT / Path(*pkg.split(".")) / "__init__.py"
        assert init_file.is_file(), f"Missing package init: {init_file}"
    entry = pyproject["project"]["scripts"]["gel-generate-data"]
    mod_name, func_name = entry.split(":")
    assert callable(getattr(importlib.import_module(mod_name), func_name))


def test_deployment_and_startup_files_wired_correctly():
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "/_stcore/health" in dockerfile
    assert '"--server.port=8501"' in dockerfile

    for rel in (
        "start.bat",
        "start.sh",
        "scripts/start_windows.ps1",
        "scripts/start_unix.sh",
        ".streamlit/config.toml",
        ".github/workflows/ci.yml",
        "run_app.py",
    ):
        assert (ROOT / rel).is_file(), f"Missing file: {rel}"

    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "ruff check" in ci and "pytest" in ci and "/_stcore/health" in ci
    ps1 = (ROOT / "scripts/start_windows.ps1").read_text(encoding="utf-8")
    assert "requirements.txt" in ps1 and ".venv" in ps1
    sh = (ROOT / "scripts/start_unix.sh").read_text(encoding="utf-8")
    assert "requirements.txt" in sh and ".venv" in sh
