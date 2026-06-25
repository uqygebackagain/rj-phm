"""tests fixture — 通过 data_sources 加载真实 parquet 数据"""

import pytest
import pandas as pd
from src.data_sources import read_dataframe


@pytest.fixture(scope="session")
def df_2025_04() -> pd.DataFrame:
    """2025-04 完整宽表（~129.6 万行）"""
    return read_dataframe(2025, 4)
