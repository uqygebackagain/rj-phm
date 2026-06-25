"""时间序列数据集分割工具。

提供两种分割策略：
  - temporal_split: 按时间戳硬切（简单快速）
  - cycle_split: 按循环边界切（零泄漏，推荐用于训练）
"""

import pandas as pd
from typing import cast

SplitResult = dict[str, pd.DataFrame]


def temporal_split(
    df: pd.DataFrame,
    *,
    train_end: str | None = None,
    val_end: str | None = None,
    ratios: tuple[float, float, float] | None = None,
) -> SplitResult:
    """按时间顺序分割 DataFrame 为 train / val / test。

    Args:
        df: 时序数据（DatetimeIndex，已排序）。
        train_end: 训练集截止日期（不含），如 "2025-06-30"。
        val_end:   验证集截止日期（不含），如 "2025-09-30"。
        ratios:    (train_ratio, val_ratio, test_ratio)，如 (0.7, 0.15, 0.15)。

    必须且仅需指定 train_end+val_end 或 ratios 之一。
    """
    if train_end is not None and val_end is not None:
        return _split_by_cutoff(df, train_end, val_end)
    if ratios is not None:
        return _split_by_ratio(df, ratios)
    raise ValueError("必须指定 train_end+val_end 或 ratios")


def _split_by_cutoff(df: pd.DataFrame, train_end: str, val_end: str) -> SplitResult:
    _validate_index(df)
    train = df.loc[df.index < train_end].copy()
    val = df.loc[(df.index >= train_end) & (df.index < val_end)].copy()
    test = df.loc[df.index >= val_end].copy()
    return {"train": train, "val": val, "test": test}


def _split_by_ratio(df: pd.DataFrame, ratios: tuple[float, float, float]) -> SplitResult:
    _validate_index(df)
    t = df.index
    start, end = t[0], t[-1]
    span_s = (end - start).total_seconds()
    r1, r2, _ = ratios
    c1 = start + pd.Timedelta(seconds=span_s * r1)
    c2 = start + pd.Timedelta(seconds=span_s * (r1 + r2))
    return _split_by_cutoff(df, str(c1), str(c2))


def _validate_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame 索引必须为 DatetimeIndex")
    if not df.index.is_monotonic_increasing:
        df.sort_index(inplace=True)


def cycle_split(
    df: pd.DataFrame,
    *,
    train_end: str | None = None,
    val_end: str | None = None,
    ratios: tuple[float, float, float] | None = None,
    cycle_col: str = "_cycle_id",
) -> SplitResult:
    """按循环边界分割 DataFrame（零泄漏）。

    每个循环完整属于一个集合，不会跨 train/val/test 边界。

    Args:
        df: 带 _cycle_id 标注列的 DataFrame（来自 filter_by_condition(annotate=True)）。
        train_end: 训练集截止循环 ID（含），如 "C10"。
        val_end:   验证集截止循环 ID（含），如 "C15"。
        ratios:    (train_ratio, val_ratio, test_ratio)，按循环数量分割。
        cycle_col: 循环 ID 列名，默认 "_cycle_id"。

    必须且仅需指定 train_end+val_end 或 ratios 之一。
    """
    if cycle_col not in df.columns:
        raise KeyError(f"缺少 '{cycle_col}' 列。请在 filter_by_condition() 时使用 annotate=True")
    cycles = _sorted_cycle_ids(df, cycle_col)

    if train_end is not None and val_end is not None:
        return _split_by_cycle_cutoff(df, cycles, train_end, val_end, cycle_col)
    if ratios is not None:
        return _split_by_cycle_ratio(df, cycles, ratios, cycle_col)
    raise ValueError("必须指定 train_end+val_end 或 ratios")


def _sorted_cycle_ids(df: pd.DataFrame, col: str) -> list[str]:
    # 自然排序：C1 < C2 < ... < C10 < C11
    ids = [x for x in df[col].unique() if x]
    return sorted(ids, key=lambda x: int(x.lstrip("C")) if x.startswith("C") else x)


def _split_by_cycle_cutoff(
    df: pd.DataFrame, cycles: list[str], train_end: str, val_end: str, col: str
) -> SplitResult:
    return {
        "train": cast(pd.DataFrame, df[df[col] <= train_end].copy()),
        "val": cast(pd.DataFrame, df[(df[col] > train_end) & (df[col] <= val_end)].copy()),
        "test": cast(pd.DataFrame, df[df[col] > val_end].copy()),
    }


def _split_by_cycle_ratio(
    df: pd.DataFrame, cycles: list[str], ratios: tuple[float, float, float], col: str
) -> SplitResult:
    n = len(cycles)
    n1 = round(n * ratios[0])
    n2 = round(n * (ratios[0] + ratios[1]))
    train_cycles = cycles[:n1]
    val_cycles = cycles[n1:n2]
    test_cycles = cycles[n2:]
    return {
        "train": cast(pd.DataFrame, df[df[col].isin(train_cycles)].copy()),
        "val": cast(pd.DataFrame, df[df[col].isin(val_cycles)].copy()),
        "test": cast(pd.DataFrame, df[df[col].isin(test_cycles)].copy()),
    }


def split_summary(result: SplitResult) -> None:
    total = sum(len(v) for v in result.values())
    print(f"{'':>6s}  {'行数':>8s}  {'占比':>6s}  {'起始':>19s}  {'结束':>19s}")
    print("-" * 64)
    for name in ("train", "val", "test"):
        v = result[name]
        if len(v) == 0:
            print(f"{name:>6s}  {0:>8d}  {'0.0%':>6s}  {'—':>19s}  {'—':>19s}")
        else:
            ratio = len(v) / total * 100
            t0 = str(v.index[0])
            t1 = str(v.index[-1])
            s0 = f"{t0:>19s}  {t1:>19s}"
            if cycle_col := _infer_cycle_col(v):
                c0 = v[cycle_col].iloc[0]
                c1 = v[cycle_col].iloc[-1]
                s0 += f"  (C{c0}~C{c1})"
            print(f"{name:>6s}  {len(v):>8,d}  {ratio:>5.1f}%  {s0}")


def _infer_cycle_col(df: pd.DataFrame) -> str | None:
    for c in ("_cycle_id", "_cycle"):
        if c in df.columns:
            return c
    return None


def cross_validation_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
    *,
    cycle_col: str | None = "_cycle_id",
) -> list[SplitResult]:
    """按时间顺序生成 n_folds 折交叉验证（前向链式）。

    第 i 折: train = fold_i 之前的所有数据, val = fold_i, test = fold_i 之后的数据

    Args:
        df: 时序数据或带 _cycle_id 的数据。
        n_folds: 折数。
        cycle_col: 若指定且列存在，按循环边界切分（零泄漏）；否则按时间戳硬切。

    Returns:
        list[SplitResult]: 长度 = n_folds
    """
    if cycle_col and cycle_col in df.columns:
        cycles = _sorted_cycle_ids(df, cycle_col)
        n = len(cycles)
        folds = [cycles[i * n // n_folds : (i + 1) * n // n_folds] for i in range(n_folds)]
        results = []
        for i in range(n_folds):
            train_list = cycles[: i * n // n_folds]
            test_list = cycles[(i + 1) * n // n_folds :]
            results.append(
                {
                    "train": cast(pd.DataFrame, df[df[cycle_col].isin(train_list)].copy())
                    if train_list
                    else pd.DataFrame(),
                    "val": cast(pd.DataFrame, df[df[cycle_col].isin(folds[i])].copy()),
                    "test": cast(pd.DataFrame, df[df[cycle_col].isin(test_list)].copy())
                    if test_list
                    else pd.DataFrame(),
                }
            )
        return results

    # fallback: timestamp-based
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame 索引必须为 DatetimeIndex")
    t = df.index
    start, end = t[0], t[-1]
    span_s = (end - start).total_seconds()
    results = []
    for i in range(n_folds):
        c0 = start + pd.Timedelta(seconds=span_s * i / n_folds)
        c1 = start + pd.Timedelta(seconds=span_s * (i + 1) / n_folds)
        train = df.loc[df.index < c0].copy()
        val = df.loc[(df.index >= c0) & (df.index < c1)].copy()
        test = df.loc[df.index >= c1].copy()
        results.append({"train": train, "val": val, "test": test})
    return results
