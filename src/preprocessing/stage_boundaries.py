"""检测燃气轮机启停循环及五阶段分界时间戳。

用法:
    from src.preprocessing.stage_boundaries import detect_cycles, get_stage, build_stage_table

    cycles = detect_cycles(df)                   # → DataFrame, 索引 C01~C09
    t0, t1 = get_stage(cycles.loc["C01"], "S5")  # → (并网, 解列) 时间戳
    s5_data = df.loc[t0:t1]

返回的 cycles DataFrame 列含义:
    tg_on     盘车开 (0→1)
    startup   启动 (1→2)
    fire      点火 (燃料 > 0.1 kg/s 且转速 > 700 rpm)
    igv_bottom IGV 最低点 (起动机脱开时刻)
    sync      额定转速 ≥ 2980 rpm
    loaded    并网 (DWATT > 1 MW)
    unloaded  解列 (DWATT 末次 > 1 MW)
    full_load 满负荷 (DWATT > 峰值80% 且 ≥ 200 MW)
    shutdown  停机 (2→1)
    tg_off    盘车停 (1→0)

S1~S5 对应:
    S1 = startup → fire         盘车清吹
    S2 = fire → igv_bottom      共同加速
    S3 = igv_bottom → sync      独立加速
    S4 = sync → loaded          全速空载
    S5 = loaded → unloaded      负荷调整
"""

import numpy as np
import pandas as pd

_GAP_THRESHOLD = pd.Timedelta(minutes=30)

_COL_TNH = "RJDCS.G2_TNH_v"
_COL_FQG = "RJDCS.G2_FQG"
_COL_CSGV = "RJDCS.G2_CSGV"
_COL_DWATT = "RJDCS.G2_DWATT"


def _split_by_gaps(df: pd.DataFrame) -> list[pd.DataFrame]:
    """按时间间隙（>30 分钟）将 DataFrame 切分为多个连续段。"""
    if len(df) == 0:
        return []
    gaps = df.index.to_series().diff()
    gap_positions = gaps[gaps > _GAP_THRESHOLD].index
    if len(gap_positions) == 0:
        return [df]
    segments = []
    starts = [df.index[0]] + list(gap_positions)
    ends = [t - pd.Timedelta(seconds=1) for t in gap_positions] + [df.index[-1]]
    for s, e in zip(starts, ends):
        if s <= e:
            segments.append(df.loc[s:e])
    return segments


def _detect_stages(seg: pd.DataFrame):
    """在 startup→shutdown 段内检测五阶段边界。"""
    sync_t = None
    rated_mask = seg[_COL_TNH] >= 2980
    if rated_mask.any():
        sync_t = seg.index[rated_mask][0]

    fire_t = None
    for thr in [0.1, 0.05]:
        if fire_t is not None:
            break
        candidates = seg.index[seg[_COL_FQG] > thr]
        for ft in candidates:
            if seg.loc[ft, _COL_TNH] > 700:
                fire_t = ft
                break
    if fire_t is None:
        fire_t = seg.index[0]

    igv_t = None
    t_lo = fire_t
    t_hi = sync_t if sync_t is not None else seg.index[-1]
    search = seg.loc[t_lo:t_hi]
    if len(search) > 0:
        igv_t = search[_COL_CSGV].idxmin()

    loaded_t = None
    search_start = sync_t if sync_t is not None else seg.index[0]
    search = seg.loc[search_start:]
    if len(search) > 0:
        load_mask = search[_COL_DWATT] > 1
        if load_mask.any():
            loaded_t = search.index[load_mask][0]

    unloaded_t = None
    if loaded_t is not None:
        search = seg.loc[seg.index > loaded_t]
        if len(search) > 0:
            mask = search[_COL_DWATT] > 1
            if mask.any():
                unloaded_t = search.index[mask][-1]

    full_load_t = None
    search_start = loaded_t if loaded_t is not None else seg.index[0]
    search = seg.loc[search_start:]
    if len(search) > 0:
        peak_load = search[_COL_DWATT].max()
        threshold = max(peak_load * 0.8, 200)
        fl_mask = search[_COL_DWATT] > threshold
        if fl_mask.any():
            full_load_t = search.index[fl_mask][0]

    return {
        "fire": fire_t,
        "igv_bottom": igv_t,
        "sync": sync_t,
        "loaded": loaded_t,
        "unloaded": unloaded_t,
        "full_load": full_load_t,
    }


def _detect_cycles_in_segment(seg: pd.DataFrame) -> list[dict]:
    """在单个连续时间段内检测启停循环。"""
    s = seg[_COL_TNH]

    region = np.zeros(len(s), dtype=int)
    region[(s >= 0.5) & (s < 10)] = 1
    region[s >= 10] = 2

    prev = np.roll(region, 1)
    prev[0] = region[0]
    trans_idx = np.where(region != prev)[0]
    trans_times = seg.index[trans_idx]
    from_region = prev[trans_idx]
    to_region = region[trans_idx]

    starts_1_to_2 = np.where((from_region == 1) & (to_region == 2))[0]
    stops_2_to_1 = np.where((from_region == 2) & (to_region == 1))[0]
    tg_ons = np.where((from_region == 0) & (to_region == 1))[0]
    tg_offs = np.where((from_region == 1) & (to_region == 0))[0]

    rows = []
    for idx in starts_1_to_2:
        t_startup = trans_times[idx]

        prior_tg = tg_ons[tg_ons < idx]
        t_tg_on = trans_times[prior_tg[-1]] if len(prior_tg) > 0 else None

        next_stop = stops_2_to_1[stops_2_to_1 > idx]
        if len(next_stop) == 0:
            continue
        sd_idx = next_stop[0]
        t_shutdown = trans_times[sd_idx]

        after_tg = tg_offs[tg_offs > sd_idx]
        t_tg_off = trans_times[after_tg[0]] if len(after_tg) > 0 else None

        max_sp = s[t_startup:t_shutdown].max()
        if max_sp < 2800:
            continue

        rows.append(
            {
                "tg_on": t_tg_on,
                "startup": t_startup,
                "shutdown": t_shutdown,
                "tg_off": t_tg_off,
            }
        )

    if len(rows) == 0:
        mask = s >= 10
        if mask.any():
            idx = seg.index[mask]
            gaps = idx.to_series().diff()
            split_at = gaps[gaps > pd.Timedelta(hours=1)].index
            seg_starts = [idx[0]] + list(split_at)
            seg_ends = [t - pd.Timedelta(seconds=1) for t in split_at] + [idx[-1]]
            for rs, re in zip(seg_starts, seg_ends):
                if rs <= re:
                    rows.append(
                        {
                            "tg_on": None,
                            "startup": rs,
                            "shutdown": re,
                            "tg_off": None,
                        }
                    )

    return rows


def detect_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """从宽表 DataFrame 中检测启停循环，返回五阶段时间戳表。

    处理流程：
    1. 按时间间隙（>30 分钟）将数据切分为多个连续段
    2. 每个段独立检测启停循环，防止跨天数据错误配对
    3. 合并所有段的检测结果

    Args:
        df: 必须包含 TNH_v, FQG, CSGV, DWATT 列。

    Returns:
        pd.DataFrame: 每行一个循环，列:
            tg_on | startup | fire | igv_bottom | sync | loaded | unloaded | full_load | shutdown | tg_off
    """
    segments = _split_by_gaps(df)

    all_rows = []
    for seg in segments:
        all_rows.extend(_detect_cycles_in_segment(seg))

    result = []
    for c in all_rows:
        seg = df[c["startup"] : c["shutdown"]]
        stages = _detect_stages(seg)
        result.append(
            {
                "tg_on": c["tg_on"],
                "startup": c["startup"],
                "fire": stages["fire"],
                "igv_bottom": stages["igv_bottom"],
                "sync": stages["sync"],
                "loaded": stages["loaded"],
                "unloaded": stages["unloaded"],
                "full_load": stages["full_load"],
                "shutdown": c["shutdown"],
                "tg_off": c["tg_off"],
            }
        )

    index = [f"C{i + 1:02d}" for i in range(len(result))]
    return pd.DataFrame(result, index=index)


def get_stage(cycle: pd.Series, stage: str) -> tuple:
    """返回循环某阶段 (起点, 终点) 时间戳，直接用于 df.loc[start:end]。

    Args:
        cycle: detect_cycles() 返回的一行 (pd.Series)
        stage: "S1"~"S5"、"full"（整运行段）、"entire"（盘车开→盘车停）、
               "full_load"（并网→满负荷）

    Returns:
        (start_timestamp, end_timestamp)
    """
    stage_map = {
        "S1": ("startup", "fire"),
        "S2": ("fire", "igv_bottom"),
        "S3": ("igv_bottom", "sync"),
        "S4": ("sync", "loaded"),
        "S5": ("loaded", "unloaded"),
        "full": ("startup", "shutdown"),
        "entire": ("tg_on", "tg_off"),
        "full_load": ("loaded", "full_load"),
    }
    if stage not in stage_map:
        raise ValueError(f"stage 必须是 {list(stage_map.keys())}，收到 {stage!r}")

    start_col, end_col = stage_map[stage]
    t0 = cycle[start_col]
    t1 = cycle[end_col]

    if pd.isna(t0) or pd.isna(t1):
        return None, None
    return t0, t1


def get_startup_window(
    cycle: pd.Series, df: pd.DataFrame, before: str = "5min", after: str = "30min"
) -> pd.DataFrame:
    """截取启机窗口：从点火前到满负荷（或停机）后的数据。"""
    fire_t = cycle.get("fire")
    if pd.isna(fire_t):
        fire_t = cycle.get("startup")
    if pd.isna(fire_t):
        return pd.DataFrame()

    t_end = cycle.get("full_load")
    if pd.isna(t_end):
        t_end = cycle.get("shutdown")
    if pd.isna(t_end):
        t_end = fire_t

    start = fire_t - pd.Timedelta(before)
    end = t_end + pd.Timedelta(after)
    return df.loc[start:end].copy()


def build_stage_table(cycles: pd.DataFrame) -> pd.DataFrame:
    """从 detect_cycles() 结果构建阶段边界时间表。

    返回 MultiIndex 列 DataFrame:
        Cycle | S1 盘车清吹 (开始 | 结束 | 用时(m))
              | S2 共同加速 (开始 | 结束 | 用时(m))
              | ... | 全段 (开始 | 结束 | 用时(h))
    """
    stage_defs = [
        ("S1", "S1 盘车清吹"),
        ("S2", "S2 共同加速"),
        ("S3", "S3 独立加速"),
        ("S4", "S4 全速空载"),
        ("S5", "S5 负荷调整"),
    ]
    rows = []
    for _, c in cycles.iterrows():
        row = {}
        for stg_id, stg_name in stage_defs:
            t0, t1 = get_stage(c, stg_id)
            dur = (t1 - t0).total_seconds() / 60 if t0 is not None else float("nan")
            row[(stg_name, "开始")] = t0
            row[(stg_name, "结束")] = t1
            row[(stg_name, "用时(m)")] = dur
        t0, t1 = get_stage(c, "full")
        row[("全段", "开始")] = t0
        row[("全段", "结束")] = t1
        h = (t1 - t0).total_seconds() / 3600 if t0 is not None else float("nan")
        row[("全段", "用时(h)")] = h
        rows.append(row)

    cols = [(s_name, e) for _, s_name in stage_defs for e in ("开始", "结束", "用时(m)")] + [
        ("全段", "开始"),
        ("全段", "结束"),
        ("全段", "用时(h)"),
    ]
    idx = pd.MultiIndex.from_tuples(cols)
    df = pd.DataFrame(rows, index=cycles.index, columns=idx)
    df.index.name = "Cycle"
    return df
