"""Unit tests for ChartBuilder wiring, TrendAnalyzer rolling mean, and canonical ProfileCache."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl

from datachef.agent.investigation_agent import InvestigationAgent
from datachef.agent.prompt_builder import PromptBuilder
from datachef.analytics.profiler import DatasetProfiler
from datachef.analytics.trend_analyzer import TrendAnalyzer
from datachef.context.models import InvestigationState
from datachef.persistence.profile_cache import ProfileCache
from datachef.tools.registry import ToolRegistry


def _make_agent(df: pl.DataFrame) -> InvestigationAgent:
    profile = DatasetProfiler().profile(df, source_path="charts.csv")
    state = InvestigationState(dataset_profile=profile)
    registry = ToolRegistry()
    return InvestigationAgent(MagicMock(), registry, PromptBuilder(profile, registry), df, state)


def test_try_build_chart_wires_histogram_box_plot_and_scatter() -> None:
    df = pl.DataFrame({
        "sales": [10.0, 20.0, 30.0, 40.0, 250.0],
        "profit": [2.0, 4.0, 6.0, 8.0, 50.0],
        "region": ["East", "West", "East", "West", "East"],
    })
    agent = _make_agent(df)

    hist_json = agent._try_build_chart("get_column_stats", {"columns": ["region", "sales"]}, {})
    assert hist_json is not None
    assert json.loads(hist_json)["data"][0]["type"] == "histogram"

    # Categorical-only stats should not attempt a numeric histogram
    assert agent._try_build_chart("get_column_stats", {"columns": ["region"]}, {}) is None

    box_json = agent._try_build_chart("detect_outliers", {"column": "sales"}, {})
    assert box_json is not None
    assert json.loads(box_json)["data"][0]["type"] == "box"

    scatter_json = agent._try_build_chart(
        "get_top_correlations",
        {"columns": ["sales", "profit"]},
        {"pairs": [{"col_a": "sales", "col_b": "profit", "correlation": 0.99}]},
    )
    assert scatter_json is not None
    assert json.loads(scatter_json)["data"][0]["type"] == "scatter"

    assert agent._try_build_chart("get_top_correlations", {"columns": ["sales", "profit"]}, {"pairs": []}) is None


def test_trend_analyzer_polars_rolling_mean_matches_expected() -> None:
    df = pl.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
    result = TrendAnalyzer().monotonic_trend(df, value_col="val", window=3)
    assert result["chart_data"]["rolling_mean"] == [1.0, 1.5, 2.0, 3.0, 4.0]

    result_large_window = TrendAnalyzer().monotonic_trend(df, value_col="val", window=100)
    assert result_large_window["chart_data"]["rolling_mean"] == [1.0, 1.5, 2.0, 2.5, 3.0]


def test_profile_cache_consolidated_in_persistence() -> None:
    work_dir = Path(".pytest-records") / str(uuid.uuid4())
    work_dir.mkdir(parents=True)
    try:
        data_file = work_dir / "data.csv"
        data_file.write_text("x\n1\n2\n3\n", encoding="utf-8")
        df = pl.read_csv(data_file)
        profile = DatasetProfiler().profile(df, source_path=str(data_file))

        cache = ProfileCache(cache_dir=work_dir / "cache")
        assert cache.get(str(data_file)) is None
        cache.put(profile)
        loaded = cache.get(str(data_file))
        assert loaded is not None
        assert loaded.row_count == 3
        cache.invalidate(str(data_file))
        assert cache.get(str(data_file)) is None

        duplicate_path = Path(__file__).parents[2] / "datachef" / "context" / "profile_cache.py"
        assert not duplicate_path.exists()
    finally:
        shutil.rmtree(work_dir)
