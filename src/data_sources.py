"""从 config/data_sources.yaml 读取并展开传感器列名。"""

from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "data_sources.yaml"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@cache
def load() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))


def _get_base_path() -> Path:
    p = Path(load()["processed_data"]["base_path"])
    return _PROJECT_ROOT / p if not p.is_absolute() else p


def _expand_combustion_pulse(cat: dict) -> list[str]:
    prefix = "RJDCS.G2_A_96KP"
    return [f"{prefix}{c}_{b['name']}" for c in cat["combustors"] for b in cat["bands"]]


def _expand_thermocouple(cat: dict) -> list[str]:
    prefix = "RJDCS.G2_TTXD1_"
    rng = cat["range"]
    try:
        start, end = (int(x.strip()) for x in rng.split("~"))
    except ValueError:
        return []
    return [f"{prefix}{i}" for i in range(start, end + 1)]


def _expand_points(cat: dict) -> list[str]:
    return [p["name"] for p in cat.get("points", [])]


def get_columns(category: str) -> list[str]:
    cfg = load()
    cat = cfg["processed_data"]["sensor_categories"].get(category)
    if cat is None:
        msg = f"未知分类: {category}，可选: {list(all_categories().keys())}"
        raise KeyError(msg)

    if category == "combustion_pulse":
        return _expand_combustion_pulse(cat)
    if category == "exhaust_thermocouple":
        return _expand_thermocouple(cat)
    return _expand_points(cat)


def all_categories() -> dict[str, dict]:
    return load()["processed_data"]["sensor_categories"]


def filter_columns(**kwargs: str) -> list[str]:
    cat_key = kwargs.pop("category", None)
    if cat_key is None:
        return []
    columns = get_columns(cat_key)
    if not columns:
        return columns
    combustor = kwargs.get("combustor")
    band = kwargs.get("band")
    if combustor or band:
        columns = [
            c
            for c in columns
            if (not combustor or f"KP{combustor}_" in c) and (not band or c.endswith(f"_{band}"))
        ]
    return columns


def data_path(year: int, month: int, *, must_exist: bool = False) -> Path:
    path = _get_base_path() / str(year) / f"{month:02d}" / "sensors.parquet"
    if must_exist and not path.exists():
        msg = f"数据文件不存在: {path}"
        raise FileNotFoundError(msg)
    return path


def available_periods() -> list[tuple[str, str]]:
    base = _get_base_path()
    if not base.exists():
        return []
    result = []
    for year_dir in sorted(base.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir():
                continue
            if (month_dir / "sensors.parquet").exists():
                result.append((year_dir.name, month_dir.name))
    return result


def read_dataframe(
    year: int,
    month: int,
    columns: list[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    return pd.read_parquet(data_path(year, month, must_exist=True), columns=columns, **kwargs)
