"""Verify README numbers, result images, benchmarks.md snapshot and run commands never drift."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_contains_all_benchmark_strings_and_images():
    json_path = ROOT / "docs" / "benchmark_results.json"
    assert json_path.exists(), (
        "缺少 docs/benchmark_results.json，请先运行 scripts/export_readme_figures.py"
    )
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    missing = [s for s in doc["check_strings"] if s not in readme]
    assert not missing, f"README 与基准快照不一致，缺少 {len(missing)} 项：{missing[:3]}"

    for fname in doc["png_files"]:
        p = ROOT / "docs" / "images" / fname
        assert p.exists() and p.stat().st_size > 10_000, f"README 结果图缺失或过小：{fname}"
        assert f"docs/images/{fname}" in readme

    md_snapshot = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert md_snapshot == doc["benchmarks_md"]


def test_export_script_offline_check_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_readme_figures.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"离线一致性检查失败：\n{proc.stdout}\n{proc.stderr}"


def test_readme_required_commands_boundaries_and_no_personal_paths():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for frag in (
        "pip install -r requirements.txt",
        "streamlit run app.py",
        "pytest -q",
        "ruff check .",
        "合成演示",
        "非实测",
        "边界",
        "open_source_checklist",
        "开源前检查清单",
        "examples/quickstart_energy_attribution.py",
        "examples/anomaly_detection_and_alerts.py",
    ):
        assert frag in readme, f"README 缺少必要内容：{frag}"

    # Dynamic regex so scanner rules never match this test's own source code.
    bs = chr(92) * 2
    local_path_pat = re.compile("[A-Za-z]:" + bs + "Users" + bs)
    assert not local_path_pat.search(readme), "README 包含本机用户绝对路径"
