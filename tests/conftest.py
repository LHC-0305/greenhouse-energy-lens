"""Shared fixtures and warm-import strategy for AppTest on shared machines."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Warm heavy imports before AppTest starts its timed script thread. The script thread
# shares sys.modules with the main process; on loaded CPUs cold-importing sklearn inside
# the timed run can exceed Streamlit's default timeout even though the app itself is fast.
import plotly.graph_objects  # noqa: F401,E402
import pyarrow  # noqa: F401,E402
import sklearn.ensemble  # noqa: F401,E402
import sklearn.linear_model  # noqa: F401,E402
import streamlit  # noqa: F401,E402
from threadpoolctl import threadpool_limits  # noqa: E402

import greenhouse_lens.alerts.service  # noqa: F401,E402
import greenhouse_lens.analytics.attribution  # noqa: F401,E402
import greenhouse_lens.data.generator  # noqa: F401,E402
import greenhouse_lens.data.schema  # noqa: F401,E402
import greenhouse_lens.ui.views.alerts_view  # noqa: F401,E402
import greenhouse_lens.ui.views.anomaly_view  # noqa: F401,E402
import greenhouse_lens.ui.views.attribution_view  # noqa: F401,E402
import greenhouse_lens.ui.views.overview  # noqa: F401,E402
import greenhouse_lens.ui.views.scenario_data  # noqa: F401,E402
import greenhouse_lens.viz.charts  # noqa: F401,E402
from greenhouse_lens.analytics.anomaly import DetectorConfig, run_anomaly_detection  # noqa: E402
from greenhouse_lens.analytics.attribution import fit_driver_attribution  # noqa: E402
from greenhouse_lens.data.generator import generate_synthetic_data  # noqa: E402
from greenhouse_lens.data.schema import validate_and_prepare_external_csv  # noqa: E402
from greenhouse_lens.ui.common import exportable_source_frame  # noqa: E402


@pytest.fixture(scope="session")
def winter_df():
    return generate_synthetic_data(preset="winter", days=45, area_m2=1000.0, seed=42)


@pytest.fixture(scope="session")
def winter_detection(winter_df):
    with threadpool_limits(limits=2):
        return run_anomaly_detection(winter_df, DetectorConfig(strategy="vote"))


@pytest.fixture(scope="session")
def winter_attribution(winter_df):
    with threadpool_limits(limits=2):
        return fit_driver_attribution(winter_df)


@pytest.fixture
def external_full_df(winter_df):
    export = exportable_source_frame(winter_df.iloc[:360].copy(), include_ground_truth=False)
    clean, report = validate_and_prepare_external_csv(export)
    assert report.ok and clean is not None
    return clean


@pytest.fixture
def app_at():
    from streamlit.testing.v1 import AppTest

    with threadpool_limits(limits=2):
        yield AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
