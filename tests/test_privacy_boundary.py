"""Clean-room boundary tests: no proprietary competition code, numbers or private data.

Forbidden tokens are assembled dynamically so this scanner never matches its own source.
"""

from __future__ import annotations

import re
from pathlib import Path

from greenhouse_lens.config import GROUND_TRUTH_COLUMNS

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
SKIP_DATA_SUBDIRS = {"generated", "raw", "private", "external"}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".yml",
    ".yaml",
    ".txt",
    ".ps1",
    ".sh",
    ".bat",
    ".cfg",
    ".ini",
}
TEXT_FILENAMES = {"Dockerfile", ".gitignore", ".dockerignore", "LICENSE"}
DATA_SUFFIXES = {".csv", ".xlsx", ".xls", ".parquet", ".pkl", ".pickle", ".joblib", ".feather"}


def _iter_repo_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if rel.parts[0] == "data" and len(rel.parts) > 1 and rel.parts[1] in SKIP_DATA_SUBDIRS:
            continue
        yield path, rel


def _is_text_file(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_FILENAMES


def test_no_competition_proprietary_tokens_in_source_or_docs():
    # Constructed at runtime; never written as contiguous literals here.
    token_algo = "sa" + "sr"
    token_const = "23" + ".08"
    token_comp = "温室能耗" + "哨兵"
    algo_pattern = re.compile(rf"(?<![a-z]){token_algo}(?![a-z])", re.IGNORECASE)
    local_user_path_pattern = re.compile("[A-Za-z]:" + r"\\Users\\")

    offenders: list[str] = []
    for path, rel in _iter_repo_files():
        if not _is_text_file(path):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        reasons = []
        if algo_pattern.search(text):
            reasons.append("proprietary algorithm abbreviation")
        if token_const in text:
            reasons.append("internal parameter literal")
        if token_comp in text:
            reasons.append("competition project title")
        if local_user_path_pattern.search(text):
            reasons.append("personal absolute Windows path")
        if reasons:
            offenders.append(f"{rel}: {', '.join(reasons)}")

    assert not offenders, "Clean-room boundary violations:\n" + "\n".join(offenders)


def test_no_private_data_files_or_secrets_present_in_repo():
    offenders = []
    for path, rel in _iter_repo_files():
        if path.suffix.lower() in DATA_SUFFIXES:
            offenders.append(str(rel))
        if path.name in {".env", "secrets.toml"} or path.suffix.lower() in {".pem", ".key"}:
            offenders.append(str(rel))
    assert not offenders, f"Data files or secrets must not live in the repo tree: {offenders}"


def test_gitignore_blocks_private_data_and_secrets():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = {
        line.strip() for line in gitignore.splitlines() if line.strip() and not line.startswith("#")
    }
    for pattern in (
        "data/raw/",
        "data/private/",
        "data/external/",
        "data/generated/",
        ".env",
        ".streamlit/secrets.toml",
    ):
        assert pattern in lines, f".gitignore missing {pattern}"


def test_ground_truth_columns_explicitly_restricted_in_dictionary():
    from greenhouse_lens.config import DATA_DICTIONARY

    entries = {row["column"]: row for row in DATA_DICTIONARY}
    for col in GROUND_TRUTH_COLUMNS:
        assert entries[col]["required"] == "仅内置"
        assert "剥离" in entries[col]["description"]
    assert "is_synthetic" in entries and entries["is_synthetic"]["required"] == "内置列"


def test_required_open_source_docs_exist_and_state_boundaries():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "合成演示" in readme or "合成数据" in readme
    assert "非实测" in readme
    assert "边界" in readme
    assert "开源前检查清单" in readme or "open_source_checklist" in readme

    methodology = (ROOT / "docs" / "methodology.md").read_text(encoding="utf-8")
    assert "未解释残差" in methodology
    assert "非因果" in methodology or "相关性分解" in methodology or "统计相关" in methodology
    assert "真值" in methodology

    checklist = (ROOT / "docs" / "open_source_checklist.md").read_text(encoding="utf-8")
    assert "权属" in checklist or "知识产权" in checklist
    assert "历史" in checklist  # Must remind users that gitignore does not purge git history.
    assert "许可证" in checklist
