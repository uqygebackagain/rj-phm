"""工况筛选条件管理：从 YAML 加载条件，对 DataFrame 进行筛选和注释。"""

from functools import cache
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

from src.data_sources import read_dataframe
from src.preprocessing.stage_boundaries import detect_cycles, get_stage

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "conditions.yaml"

_STAGE_DEFS: dict[str, tuple[str, str]] = {
    "S1": ("startup", "fire"),
    "S2": ("fire", "igv_bottom"),
    "S3": ("igv_bottom", "sync"),
    "S4": ("sync", "loaded"),
    "S5": ("loaded", "unloaded"),
}

_OVERLAP_DAYS = 7


@cache
def load_conditions() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))["conditions"]


def list_conditions() -> list[str]:
    return list(load_conditions().keys())


def get_condition(name: str) -> dict:
    cfg = load_conditions()
    if name not in cfg:
        raise KeyError(f"未知工况条件: {name}，可选: {list(cfg.keys())}")
    return cfg[name]


def validate_condition(name: str, df: pd.DataFrame) -> list[str]:
    condition = get_condition(name)
    missing: list[str] = []
    for f in condition.get("filters", []):
        col = f["column"]
        if col not in df.columns:
            missing.append(col)
    stability = condition.get("stability")
    if stability and stability["column"] not in df.columns:
        missing.append(stability["column"])
    return missing


def _attach_cycle_labels(
    df: pd.DataFrame,
    cycles: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if cycles is None:
        cycles = detect_cycles(df)
    if len(cycles) == 0:
        return df.copy()

    result = df.copy()
    result["_cycle_id"] = ""
    result["_stage"] = ""

    for cid, cycle in cycles.iterrows():
        for sname, (sc, ec) in _STAGE_DEFS.items():
            t0 = cycle.get(sc)
            t1 = cycle.get(ec)
            if t0 is not None and t1 is not None and not pd.isna(t0) and not pd.isna(t1):
                m = (result.index >= t0) & (result.index <= t1)
                result.loc[m, "_cycle_id"] = cid
                result.loc[m, "_stage"] = sname

        t0 = cycle.get("startup")
        t1 = cycle.get("shutdown")
        if t0 is not None and t1 is not None and not pd.isna(t0) and not pd.isna(t1):
            m = (result.index >= t0) & (result.index <= t1) & (result["_cycle_id"] == "")
            result.loc[m, "_cycle_id"] = cid
            result.loc[m, "_stage"] = "S0"

    return result


def filter_by_condition(
    df: pd.DataFrame,
    condition_name: str,
    *,
    annotate: bool = False,
    cycles: pd.DataFrame | None = None,
) -> pd.DataFrame:
    condition = get_condition(condition_name)
    stages = condition.get("stage", "S5")
    if isinstance(stages, str):
        stages = [stages]

    filters = condition.get("filters", [])
    stability = condition.get("stability")
    if cycles is None:
        cycles = detect_cycles(df)

    if len(cycles) == 0:
        return pd.DataFrame()

    mask = pd.Series(False, index=df.index)
    for _, cycle in cycles.iterrows():
        for stage in stages:
            if stage == "full":
                t0 = cycle.get("startup")
                t1 = cycle.get("shutdown")
            else:
                t0, t1 = get_stage(cycle, stage)
            if t0 is not None and t1 is not None and not pd.isna(t0) and not pd.isna(t1):
                mask |= (df.index >= t0) & (df.index <= t1)

    result = df.loc[mask].copy()
    if len(result) == 0:
        return result

    for f in filters:
        col = f["column"]
        if col not in result.columns:
            continue
        if "min" in f:
            result = result[result[col] >= f["min"]]
        if "max" in f:
            result = result[result[col] <= f["max"]]

    if stability is not None:
        col = stability["column"]
        window = stability["window"]
        max_std = stability["max_std"]
        if col in result.columns:
            rolling_std = result[col].rolling(window, min_periods=1).std()
            result = result[rolling_std <= max_std]

    if annotate and len(result) > 0:
        annotated = _attach_cycle_labels(df, cycles=cycles)
        result = result.join(annotated[["_cycle_id", "_stage"]])

    return result


def summarize_condition(df: pd.DataFrame, condition_name: str) -> dict:
    condition = get_condition(condition_name)
    filtered = filter_by_condition(df, condition_name)
    total_rows = len(df)
    kept_rows = len(filtered)

    power_col = "RJDCS.G2_DWATT"
    power_info: dict = {}
    if power_col in df.columns and kept_rows > 0:
        power_info = {
            "power_min": filtered[power_col].min(),
            "power_max": filtered[power_col].max(),
            "power_mean": filtered[power_col].mean(),
        }

    return {
        "condition": condition_name,
        "description": condition.get("description", ""),
        "total_rows": total_rows,
        "kept_rows": kept_rows,
        "keep_ratio": kept_rows / total_rows if total_rows > 0 else 0,
        **power_info,
    }


def _next_month(y: int, m: int) -> tuple[int, int]:
    if m == 12:
        return (y + 1, 1)
    return (y, m + 1)


def _month_bounds(y: int, m: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(y, m, 1)
    if m == 12:
        end = pd.Timestamp(y, 12, 31, 23, 59, 59)
    else:
        end = pd.Timestamp(y, m + 1, 1) - pd.Timedelta(seconds=1)
    return start, end  # pyright: ignore[reportReturnType]


def load_periods(
    periods: list[tuple[int, int]],
    condition_name: str,
    *,
    annotate: bool = False,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """多月经读取 + 工况筛选（一站式入口）。

    逐月处理，每个月份加载当月数据 + 下月前 7 天重叠窗口用于循环检测。
    每个循环归属到启机月份（tg_on 所在月份），跨月尾巴数据归启机月份带走。
    不会重复计数，不会遗漏数据。

    Args:
        periods: [(year, month), ...] 列表
        condition_name: conditions.yaml 中的条件名
        annotate: 是否附加 _cycle_id / _stage 标注
        columns: 可选的列筛选（传给 read_dataframe）

    Returns:
        串联后的 DataFrame（空时返回空的 DataFrame）
    """
    sorted_periods = sorted(periods)
    chunks: list[pd.DataFrame] = []
    global_cycle_num = 0  # 全局循环序号，避免跨月份 ID 碰撞

    for i, (y, m) in enumerate(sorted_periods):
        this_month = read_dataframe(y, m, columns=columns)
        if len(this_month) == 0:
            continue

        # 加载下月前 _OVERLAP_DAYS 天用于 cycle 检测
        overlap_parts: list[pd.DataFrame] = []
        for j in range(i + 1, len(sorted_periods)):
            ny, nm = sorted_periods[j]
            if (ny, nm) == _next_month(y, m):
                odf: pd.DataFrame = read_dataframe(ny, nm, columns=columns)
                if len(odf) > 0:
                    cutoff = odf.index[0] + pd.Timedelta(days=_OVERLAP_DAYS)
                    odf = odf[odf.index <= cutoff]  # pyright: ignore[reportAssignmentType]
                    overlap_parts.append(odf)
                break
            # 如果下月数据不可用（空），跳过
            odf: pd.DataFrame = read_dataframe(ny, nm, columns=columns)
            if len(odf) > 0:
                break

        combined = pd.concat([this_month] + overlap_parts) if overlap_parts else this_month

        # detect_cycles 在 combined 数据上运行，保证跨月循环被正确检测
        all_cycles = detect_cycles(combined)
        if len(all_cycles) == 0:
            continue

        # 全局编号：每月分配连续 ID，避免不同月份 C01/C02 碰撞
        detected_ids = sorted(all_cycles.index, key=lambda x: int(x[1:]))
        id_map = {old: f"C{global_cycle_num + j + 1:02d}" for j, old in enumerate(detected_ids)}
        all_cycles.rename(index=id_map, inplace=True)
        global_cycle_num += len(all_cycles)

        # 归属：只保留 tg_on 落在当月内的循环
        month_start, month_end = _month_bounds(y, m)
        attrib_mask = (
            all_cycles["tg_on"].notna()
            & (all_cycles["tg_on"] >= month_start)
            & (all_cycles["tg_on"] <= month_end)
        )
        attrib_cycles = cast(pd.DataFrame, all_cycles[attrib_mask])
        if len(attrib_cycles) == 0:
            continue

        filtered = filter_by_condition(
            combined,
            condition_name,
            annotate=annotate,
            cycles=attrib_cycles,
        )
        if len(filtered) > 0:
            chunks.append(filtered)

    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks)
