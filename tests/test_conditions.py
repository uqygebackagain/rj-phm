"""测试 conditions 模块：validate_condition, annotate, load_periods。"""

import pandas as pd
import pytest

from src.preprocessing.conditions import (
    filter_by_condition,
    validate_condition,
    load_periods,
    list_conditions,
    get_condition,
)


@pytest.fixture
def df() -> pd.DataFrame:
    """模拟 1 个月宽表（含 stage 检测所需列 + 目标列）。"""
    idx = pd.date_range("2025-06-01", periods=2000, freq="30s")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    data = {
        "RJDCS.G2_TNH_v": rng.uniform(0, 3000, 2000),
        "RJDCS.G2_DWATT": rng.uniform(0, 250, 2000),
        "RJDCS.G2_FQG": rng.uniform(0, 10, 2000),
        "RJDCS.G2_CSGV": rng.uniform(0, 90, 2000),
        "RJDCS.G2_TTXM": rng.uniform(500, 600, 2000),
    }
    return pd.DataFrame(data, index=idx)


class TestValidateCondition:
    def test_valid_condition(self, df: pd.DataFrame):
        missing = validate_condition("high_load", df)
        assert missing == []

    def test_missing_column(self, df: pd.DataFrame):
        d = df.drop(columns=["RJDCS.G2_DWATT"])
        missing = validate_condition("high_load", d)
        assert "RJDCS.G2_DWATT" in missing

    def test_stability_column_check(self, df: pd.DataFrame):
        missing = validate_condition("steady_high_load", df)
        assert missing == []


class TestAnnotate:
    def test_filter_returns_cycle_cols(self, df: pd.DataFrame):
        r = filter_by_condition(df, "high_load", annotate=True)
        if len(r) > 0:
            assert "_cycle_id" in r.columns
            assert "_stage" in r.columns

    def test_cycle_stage_values(self, df: pd.DataFrame):
        r = filter_by_condition(df, "startup", annotate=True)
        if len(r) > 0:
            stages = r["_stage"].unique()
            for s in stages:
                assert s in ("S1", "S2", "S3", "S4", "S5", "S0") or s == ""

    def test_annotate_false_no_cycle_cols(self, df: pd.DataFrame):
        r = filter_by_condition(df, "high_load", annotate=False)
        if len(r) > 0:
            assert "_cycle_id" not in r.columns
            assert "_stage" not in r.columns


class TestLoadPeriods:
    def test_load_periods_returns_data(self):
        # 读一个存在的月份
        available = []
        for y in (2025,):
            for m in range(1, 13):
                try:
                    df = load_periods([(y, m)], "high_load")
                    if len(df) > 0:
                        available.append((y, m, len(df)))
                except FileNotFoundError:
                    continue
        assert len(available) > 0, "至少应该有一个月份有 high_load 数据"
        assert all(a[2] > 0 for a in available)

    def test_load_periods_with_annotate(self):
        r = load_periods([(2025, 6)], "high_load", annotate=True)
        if len(r) > 0:
            assert "_cycle_id" in r.columns

    def test_load_periods_empty_periods(self):
        r = load_periods([], "high_load")
        assert len(r) == 0


class TestListConditions:
    def test_list_conditions_nonempty(self):
        conds = list_conditions()
        assert len(conds) > 0
        assert "high_load" in conds
        assert "full_load" in conds
        assert "startup" in conds

    def test_get_condition_keys(self):
        c = get_condition("high_load")
        assert "description" in c
        assert "stage" in c
        assert "filters" in c
