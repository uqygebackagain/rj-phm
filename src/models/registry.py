"""模型注册与版本管理"""

import datetime
import re
from pathlib import Path

import joblib
import yaml

from src.models.base import BaseDetector

REGISTRY_ROOT = Path("models/registry")


def _model_dir(model_id: str) -> Path:
    """模型存储路径：models/registry/<类型>/<model_id>/"""
    # 从 model_id 前缀推断类型（如 "pca_2025_01" → "pca"）
    prefix = model_id.split("_")[0]
    return REGISTRY_ROOT / prefix / model_id


def _id_for(typ: str, year: int, *months: int | str) -> str:
    parts = [typ, str(year)]
    for m in months:
        parts.append(str(m).lower())
    return "_".join(parts)


class ModelRegistry:
    """注册、查询、加载已训练模型。

    模型存储在 ``models/registry/<model_id>/`` 下：
    - model.joblib — 序列化检测器
    - metadata.yaml — 训练元数据
    """

    @staticmethod
    def register(
        detector: BaseDetector,
        *,
        model_id: str | None = None,
        metadata: dict | None = None,
        force: bool = False,
    ) -> str:
        # 自动生成 model_id
        if model_id is None:
            cfg = metadata or {}
            years = cfg.get("train_years", [])
            months = cfg.get("train_months", [])
            if years:
                y = years[0]
                if months:
                    if len(months) == 1:
                        model_id = _id_for("pca", y, f"{months[0]:02d}")
                    else:
                        model_id = _id_for("pca", y, f"{months[0]:02d}", f"{months[-1]:02d}")
                else:
                    model_id = _id_for("pca", y, "full")
            else:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                model_id = f"pca_{ts}"

        d = _model_dir(model_id)
        if d.exists() and not force:
            raise FileExistsError(f"模型 {model_id} 已存在，设置 force=True 覆盖")

        d.mkdir(parents=True, exist_ok=True)

        joblib.dump(detector, d / "model.joblib")

        meta: dict = {"model_id": model_id, **(metadata or {})}
        if "created_at" not in meta:
            meta["created_at"] = datetime.datetime.now().isoformat()
        with open(d / "metadata.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)

        return model_id

    @staticmethod
    def load(model_id: str) -> tuple[BaseDetector, dict]:
        d = _model_dir(model_id)
        if not d.exists():
            raise FileNotFoundError(f"模型 {model_id} 不存在于 {d}")

        detector = joblib.load(d / "model.joblib")
        with open(d / "metadata.yaml", encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}
        return detector, metadata

    @staticmethod
    def list_models(
        detector_type: str | None = None,
        year: int | None = None,
    ) -> list[dict]:
        if not REGISTRY_ROOT.exists():
            return []
        results = []
        # 同时搜索新旧结构保证兼容
        seen_ids: set[str] = set()
        for meta_file in sorted(REGISTRY_ROOT.rglob("metadata.yaml")):
            meta = yaml.safe_load(meta_file.read_bytes()) or {}
            mid = meta.get("model_id")
            if mid is None or mid in seen_ids:
                continue
            seen_ids.add(mid)
            if detector_type and meta.get("detector_type") != detector_type:
                continue
            if year is not None:
                my = meta.get("train_years", [])
                if year not in my:
                    continue
            results.append(meta)
        return results

    @staticmethod
    def find(
        strategy: str = "yoy",
        year: int = 2026,
        month: int = 4,
        n_months: int = 3,
        detector_type: str = "pca",
    ) -> str | None:
        """按比较场景查找最合适的 model_id。

        在注册表中搜索实际存在的模型，而非仅构造 ID。

        Parameters
        ----------
        strategy : "yoy" | "trend" | "mom"
            yoy  — 前一年同月
            trend — 最近一年的全年模型
            mom  — 滚动过去 N 个月
        """
        all_models = ModelRegistry.list_models(detector_type=detector_type)
        all_ids = {m["model_id"] for m in all_models}

        if strategy == "yoy":
            for y in range(year - 1, 0, -1):
                mid = _id_for(detector_type, y, f"{month:02d}")
                if mid in all_ids:
                    return mid
            return None

        elif strategy == "trend":
            # 最近一年的全年(≥11个月)模型
            full = [m for m in all_models if len(m.get("train_months", [])) >= 11]
            if full:
                return max(full, key=lambda m: max(m.get("train_years", [0])))["model_id"]
            # 回退到包含月份最多的模型
            if all_models:
                return max(all_models, key=lambda m: len(m.get("train_months", [])))["model_id"]
            return None

        elif strategy == "mom":
            start = max(1, month - n_months + 1)
            if start < month:
                # 先找指定长度的滚动模型
                for y in range(year - 1, 0, -1):
                    mid = _id_for(detector_type, y, f"{start:02d}", f"{month:02d}")
                    if mid in all_ids:
                        return mid
            # 回退到单月
            for y in range(year - 1, 0, -1):
                mid = _id_for(detector_type, y, f"{month:02d}")
                if mid in all_ids:
                    return mid
            return None

        raise ValueError(f"未知策略: {strategy}")

    @staticmethod
    def delete(model_id: str) -> None:
        import shutil

        d = _model_dir(model_id)
        if d.exists():
            shutil.rmtree(d)
