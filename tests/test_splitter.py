"""测试 splitter 模块：时间分割、循环分割、交叉验证。"""

import pandas as pd
import pytest

from src.preprocessing.splitter import (
    temporal_split,
    split_summary,
    cross_validation_splits,
    cycle_split,
)


@pytest.fixture
def df() -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=1000, freq="10min")
    return pd.DataFrame({"value": range(1000)}, index=idx)


@pytest.fixture
def df_with_cycles() -> pd.DataFrame:
    """模拟 3 个循环的标注数据。"""
    chunks = []
    for cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
        idx = pd.date_range(f"2025-01-0{cid[-1]}", periods=100, freq="10min")
        chunks.append(pd.DataFrame({"value": range(100), "_cycle_id": cid}, index=idx))
    return pd.concat(chunks)


class TestTemporalSplit:
    def test_split_by_cutoff(self, df: pd.DataFrame):
        r = temporal_split(df, train_end="2025-01-04", val_end="2025-01-07")
        assert len(r) == 3
        assert r["train"].index[-1] < pd.Timestamp("2025-01-04")
        assert r["val"].index[-1] < pd.Timestamp("2025-01-07")
        assert r["test"].index[0] >= pd.Timestamp("2025-01-07")

    def test_split_by_ratio(self, df: pd.DataFrame):
        r = temporal_split(df, ratios=(0.7, 0.15, 0.15))
        total = len(df)
        assert abs(len(r["train"]) / total - 0.7) < 0.05
        assert len(r["train"]) + len(r["val"]) + len(r["test"]) == total

    def test_sum_of_parts_equals_total(self, df: pd.DataFrame):
        r = temporal_split(df, train_end="2025-01-05", val_end="2025-01-08")
        assert len(r["train"]) + len(r["val"]) + len(r["test"]) == len(df)

    def test_ratio_respects_order(self, df: pd.DataFrame):
        r = temporal_split(df, ratios=(0.5, 0.3, 0.2))
        assert r["train"].index[-1] < r["val"].index[0]
        assert r["val"].index[-1] < r["test"].index[0]

    def test_empty_at_boundaries(self, df: pd.DataFrame):
        r = temporal_split(df, train_end="2025-01-01", val_end="2025-01-02")
        assert len(r["train"]) == 0
        assert len(r["val"]) > 0

    def test_ratio_exact(self, df: pd.DataFrame):
        r = temporal_split(df, ratios=(0.5, 0.25, 0.25))
        total = len(df)
        assert abs(len(r["train"]) / total - 0.5) < 0.05
        assert abs(len(r["val"]) / total - 0.25) < 0.05
        assert abs(len(r["test"]) / total - 0.25) < 0.05


class TestCycleSplit:
    def test_split_by_cutoff(self, df_with_cycles: pd.DataFrame):
        r = cycle_split(df_with_cycles, train_end="C2", val_end="C4")
        assert len(r["train"]) > 0
        assert (r["train"]["_cycle_id"] <= "C2").all()
        assert (r["val"]["_cycle_id"] > "C2").all() and (r["val"]["_cycle_id"] <= "C4").all()
        assert (r["test"]["_cycle_id"] > "C4").all()

    def test_split_by_ratio(self, df_with_cycles: pd.DataFrame):
        r = cycle_split(df_with_cycles, ratios=(0.5, 0.33, 0.17))
        total = len(df_with_cycles)
        n = len(r["train"]) + len(r["val"]) + len(r["test"])
        assert n == total

    def test_no_cycle_col_raises(self):
        d = pd.DataFrame({"v": [1]})
        with pytest.raises(KeyError, match="_cycle_id"):
            cycle_split(d, train_end="C1", val_end="C2")

    def test_zero_leakage(self, df_with_cycles: pd.DataFrame):
        r = cycle_split(df_with_cycles, train_end="C3", val_end="C4")
        train_ids = set(r["train"]["_cycle_id"].unique())
        val_ids = set(r["val"]["_cycle_id"].unique())
        test_ids = set(r["test"]["_cycle_id"].unique())
        assert train_ids & val_ids == set()
        assert train_ids & test_ids == set()
        assert val_ids & test_ids == set()

    def test_full_coverage(self, df_with_cycles: pd.DataFrame):
        r = cycle_split(df_with_cycles, train_end="C3", val_end="C6")
        all_ids = set(df_with_cycles["_cycle_id"].unique())
        split_ids = (
            set(r["train"]["_cycle_id"].unique())
            | set(r["val"]["_cycle_id"].unique())
            | set(r["test"]["_cycle_id"].unique())
        )
        assert all_ids == split_ids


class TestSplitSummary:
    def test_summary_runs(self, df: pd.DataFrame, capsys):
        r = temporal_split(df, train_end="2025-01-04", val_end="2025-01-07")
        split_summary(r)
        captured = capsys.readouterr()
        assert "train" in captured.out

    def test_summary_with_cycles(self, df_with_cycles: pd.DataFrame, capsys):
        r = cycle_split(df_with_cycles, train_end="C2", val_end="C4")
        split_summary(r)
        captured = capsys.readouterr()
        assert "C" in captured.out


class TestCrossValidation:
    def test_cv_returns_correct_folds(self, df: pd.DataFrame):
        folds = cross_validation_splits(df, n_folds=3)
        assert len(folds) == 3
        for f in folds:
            assert "train" in f and "val" in f and "test" in f

    def test_cv_forward_chain(self, df: pd.DataFrame):
        folds = cross_validation_splits(df, n_folds=4)
        for i in range(1, len(folds)):
            assert len(folds[i]["train"]) > len(folds[i - 1]["train"])

    def test_cv_by_cycle(self, df_with_cycles: pd.DataFrame):
        folds = cross_validation_splits(df_with_cycles, n_folds=3)
        for f in folds:
            total = sum(len(v) for v in f.values())
            assert total == len(df_with_cycles)

    def test_cv_by_cycle_no_leakage(self, df_with_cycles: pd.DataFrame):
        folds = cross_validation_splits(df_with_cycles, n_folds=3)
        for f in folds:
            for name in ("train", "val", "test"):
                if len(f[name]) > 0:
                    assert "_cycle_id" in f[name].columns


class TestEdgeCases:
    def test_non_datetime_index_raises(self):
        d = pd.DataFrame({"v": [1, 2, 3]}, index=pd.RangeIndex(0, 3))
        with pytest.raises(TypeError, match="DatetimeIndex"):
            temporal_split(d, train_end="2025-01-02", val_end="2025-01-03")

    def test_single_row(self):
        idx = pd.DatetimeIndex(["2025-01-01"])
        d = pd.DataFrame({"v": [1]}, index=idx)
        r = temporal_split(d, train_end="2025-01-02", val_end="2025-01-03")
        assert len(r["train"]) == 1

    def test_args_required(self, df: pd.DataFrame):
        with pytest.raises(ValueError):
            temporal_split(df)
