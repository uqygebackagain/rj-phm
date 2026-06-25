"""stage_boundaries 边界条件测试

使用 2025-04 真实数据，验证 detect_cycles / get_stage / get_startup_window
在不完整 cycle 场景下的行为。

运行: uv run pytest tests/test_stage_boundaries.py -v
"""

import pytest
import pandas as pd

from src.preprocessing.stage_boundaries import detect_cycles, get_stage, get_startup_window


class TestHeadTruncated:
    """头部截断：错过 tg_on 和 startup"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-01 14:00":"2025-04-01 22:00"]

    def test_detects_one_cycle(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) == 1

    def test_tg_on_missing(self, df):
        cycles = detect_cycles(df)
        assert pd.isna(cycles.loc["C01", "tg_on"])

    def test_startup_is_first_row(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "startup"] == df.index[0]

    def test_fire_is_first_row(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "fire"] == df.index[0]

    def test_unloaded_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "unloaded"])

    def test_shutdown_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "shutdown"])


class TestTailTruncated:
    """尾部截断：没有 shutdown"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-30 15:00":"2025-04-30 20:00"]

    def test_detects_one_cycle(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) == 1

    def test_startup_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "startup"])

    def test_loaded_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "loaded"])

    def test_unloaded_equals_last_row(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "unloaded"] == df.index[-1]

    def test_shutdown_equals_last_row(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "shutdown"] == df.index[-1]

    def test_unloaded_equals_shutdown(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "unloaded"] == cycles.loc["C01", "shutdown"]


class TestSteadyStateMiddle:
    """稳态运行中段 — 隐式循环"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-10":"2025-04-11"]

    def test_detects_one_cycle(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) == 1

    def test_implicit_cycle_tg_on_none(self, df):
        cycles = detect_cycles(df)
        assert pd.isna(cycles.loc["C01", "tg_on"])

    def test_implicit_cycle_startup_is_first(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "startup"] == df.index[0]

    def test_implicit_cycle_shutdown_is_last(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "shutdown"] == df.index[-1]

    def test_implicit_cycle_tg_off_none(self, df):
        cycles = detect_cycles(df)
        assert pd.isna(cycles.loc["C01", "tg_off"])

    def test_implicit_cycle_fire_is_first(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "fire"] == df.index[0]

    def test_implicit_cycle_loaded_is_first(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "loaded"] == df.index[0]


class TestStartupOnly:
    """只截取启机过程"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-08 08:00":"2025-04-08 12:00"]

    def test_detects_one_cycle(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) == 1

    def test_startup_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "startup"])

    def test_fire_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "fire"])

    def test_loaded_detected(self, df):
        cycles = detect_cycles(df)
        assert pd.notna(cycles.loc["C01", "loaded"])

    def test_unloaded_equals_last_row(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "unloaded"] == df.index[-1]

    def test_shutdown_equals_last_row(self, df):
        cycles = detect_cycles(df)
        assert cycles.loc["C01", "shutdown"] == df.index[-1]


class TestCrossCycleTruncated:
    """跨 cycle 截断"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-01 20:00":"2025-04-08 10:00"]

    def test_detects_at_least_one(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) >= 1

    def test_c02_startup_detected(self, df):
        cycles = detect_cycles(df)
        startups = cycles["startup"].dropna()
        assert len(startups) >= 1


class TestPureDowntime:
    """纯停机期"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-02":"2025-04-07"]

    def test_zero_cycles(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) == 0


class TestCompleteCycle:
    """完整 cycle 对照"""

    @pytest.fixture
    def df(self, df_2025_04):
        return df_2025_04.loc["2025-04-22":"2025-04-23 03:00"]

    def test_one_cycle(self, df):
        cycles = detect_cycles(df)
        assert len(cycles) == 1

    def test_all_fields_present(self, df):
        cycles = detect_cycles(df)
        c = cycles.loc["C01"]
        for col in [
            "tg_on",
            "startup",
            "fire",
            "igv_bottom",
            "sync",
            "loaded",
            "unloaded",
            "shutdown",
            "tg_off",
        ]:
            assert pd.notna(c[col]), f"{col} 不应为 None"

    def test_stage_ordering(self, df):
        cycles = detect_cycles(df)
        c = cycles.loc["C01"]
        assert c["tg_on"] < c["startup"]
        assert c["startup"] < c["fire"]
        assert c["fire"] < c["igv_bottom"]
        assert c["igv_bottom"] < c["sync"]
        assert c["sync"] < c["loaded"]
        assert c["loaded"] < c["unloaded"]
        assert c["unloaded"] < c["shutdown"]
        assert c["shutdown"] < c["tg_off"]


class TestGetStageFaultTolerance:
    """缺失边界时 get_stage 应返回 (None, None)"""

    @pytest.fixture
    def empty_cycle(self):
        return pd.Series(
            {
                "tg_on": pd.NaT,
                "startup": pd.NaT,
                "fire": pd.NaT,
                "igv_bottom": pd.NaT,
                "sync": pd.NaT,
                "loaded": pd.NaT,
                "unloaded": pd.NaT,
                "full_load": pd.NaT,
                "shutdown": pd.NaT,
                "tg_off": pd.NaT,
            }
        )

    def test_all_stages_return_none(self, empty_cycle):
        for stage in ["S1", "S2", "S3", "S4", "S5", "full", "entire", "full_load"]:
            t0, t1 = get_stage(empty_cycle, stage)
            assert t0 is None and t1 is None

    def test_invalid_stage_raises(self, empty_cycle):
        with pytest.raises(ValueError):
            get_stage(empty_cycle, "S6")

    def test_partial_cycle_s5_missing(self):
        partial = pd.Series(
            {
                "tg_on": pd.NaT,
                "startup": pd.Timestamp("2025-04-08 08:30"),
                "fire": pd.Timestamp("2025-04-08 08:47"),
                "igv_bottom": pd.Timestamp("2025-04-08 08:50"),
                "sync": pd.Timestamp("2025-04-08 08:51"),
                "loaded": pd.Timestamp("2025-04-08 08:53"),
                "unloaded": pd.NaT,
                "full_load": pd.NaT,
                "shutdown": pd.NaT,
                "tg_off": pd.NaT,
            }
        )
        t0, t1 = get_stage(partial, "S5")
        assert t0 is None and t1 is None

    def test_partial_cycle_s4_ok(self):
        partial = pd.Series(
            {
                "tg_on": pd.NaT,
                "startup": pd.Timestamp("2025-04-08 08:30"),
                "fire": pd.Timestamp("2025-04-08 08:47"),
                "igv_bottom": pd.Timestamp("2025-04-08 08:50"),
                "sync": pd.Timestamp("2025-04-08 08:51"),
                "loaded": pd.Timestamp("2025-04-08 08:53"),
                "unloaded": pd.NaT,
                "full_load": pd.NaT,
                "shutdown": pd.NaT,
                "tg_off": pd.NaT,
            }
        )
        t0, t1 = get_stage(partial, "S4")
        assert t0 == pd.Timestamp("2025-04-08 08:51")
        assert t1 == pd.Timestamp("2025-04-08 08:53")


class TestGetStartupWindowFaultTolerance:
    """get_startup_window 在缺失 fire 时应 fallback 到 startup"""

    def test_no_fire_uses_startup(self, df_2025_04):
        df = df_2025_04.loc["2025-04-30 15:00":"2025-04-30 20:00"]
        cycles = detect_cycles(df)
        window = get_startup_window(cycles.loc["C01"], df)
        assert len(window) > 0

    def test_no_fire_no_startup_returns_empty(self):
        empty = pd.Series(
            {
                "tg_on": pd.NaT,
                "startup": pd.NaT,
                "fire": pd.NaT,
                "igv_bottom": pd.NaT,
                "sync": pd.NaT,
                "loaded": pd.NaT,
                "unloaded": pd.NaT,
                "full_load": pd.NaT,
                "shutdown": pd.NaT,
                "tg_off": pd.NaT,
            }
        )
        df = pd.DataFrame(index=pd.date_range("2025-04-01", periods=10, freq="1min"))
        window = get_startup_window(empty, df)
        assert len(window) == 0


class TestDataGapSegmentation:
    """数据不连续时按时间间隙分段检测"""

    def test_2025_04_has_9_cycles(self, df_2025_04):
        cycles = detect_cycles(df_2025_04)
        assert len(cycles) == 9
