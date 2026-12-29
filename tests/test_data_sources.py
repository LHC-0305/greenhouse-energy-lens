"""数据来源表核验、真实 ERA5 与合成负荷口径边界及 DML 可复现性测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from greenhouse_lens import APP_VERSION
from greenhouse_lens.analytics.causal_drift import dml_partial_linear_plr

ROOT = Path(__file__).resolve().parents[1]


def test_verify_data_sources_offline_check_passes() -> None:
    """自包含核验脚本离线校验通过且来源表与 README 标记块一致。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_data_sources.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DATA_SOURCE_CHECK_PASS repo=greenhouse-energy-lens" in proc.stdout


def test_version_and_era5_vs_synthetic_provenance_separation() -> None:
    """包版本遵循 v0.1 起点规则；ERA5 缓存与合成负荷来源声明分离且占比明确。"""
    assert APP_VERSION == "0.1.0"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "不可直接套沈阳" in readme
    assert "13,176" in readme or "13176" in readme
    meta = json.loads(
        (ROOT / "data/public/open_meteo_shenyang_hourly_2022_2024.meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert meta["n_hours"] == 13176
    manifest = json.loads((ROOT / "docs/data_sources.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["sources"]}
    assert by_id["gh_synthetic_main_demo"]["verification_status"] == "演示参数"
    assert by_id["gh_shenyang_era5_cache"]["verification_status"] == "已复核"


def test_dml_fixed_seed_reproducible() -> None:
    """固定随机种子下阻塞交叉拟合 DML 估计完全可复现（演示合成样本）。"""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(600, 2))
    t = 0.5 * x[:, 0] + rng.normal(size=600)
    y = 2.0 * t + x[:, 1] + rng.normal(size=600)
    r1 = dml_partial_linear_plr(y, t, x, seed=42, embargo=12, n_splits=5)
    r2 = dml_partial_linear_plr(y, t, x, seed=42, embargo=12, n_splits=5)
    assert r1["theta"] == r2["theta"]
    assert r1["se_hac"] == r2["se_hac"]
    assert r1["mean_abs_psi_orth_check"] < 1e-8
