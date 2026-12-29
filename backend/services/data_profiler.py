"""
Dataset profiling service — shape, dtypes, nulls, statistics, cardinality
"""

import pandas as pd
import numpy as np
from loguru import logger


class DataProfiler:
    def profile(
        self,
        df: pd.DataFrame,
        *,
        large_row_threshold: int = 50_000,
    ) -> dict:
        logger.info(f"Profiling dataset: {df.shape}")
        row_count = int(df.shape[0])
        is_large = row_count >= large_row_threshold
        sample_df = (
            df.sample(n=large_row_threshold, random_state=42) if is_large else df
        )
        if is_large:
            sample_mem = float(sample_df.memory_usage(deep=False).sum())
            memory_mb = round((sample_mem / len(sample_df)) * row_count / 1e6, 3)
            dup_ratio = float(sample_df.duplicated().mean())
            duplicate_rows = int(round(dup_ratio * row_count))
        else:
            memory_mb = round(df.memory_usage(deep=True).sum() / 1e6, 3)
            duplicate_rows = int(df.duplicated().sum())

        profile = {
            "shape": {"rows": row_count, "cols": int(df.shape[1])},
            "columns": [],
            "memory_mb": memory_mb,
            "duplicate_rows": duplicate_rows,
            "sampled_for_heavy_stats": is_large,
        }

        for col in df.columns:
            series = df[col]
            stats_series = sample_df[col] if is_large else series
            col_info = {
                "name": col,
                "dtype": str(series.dtype),
                "null_count": int(series.isnull().sum()),
                "null_pct": round(series.isnull().mean() * 100, 2),
                "unique_count": int(stats_series.nunique()),
            }

            if pd.api.types.is_numeric_dtype(series):
                desc = stats_series.describe()
                col_info.update(
                    {
                        "kind": "numeric",
                        "mean": self._safe_float(desc.get("mean")),
                        "std": self._safe_float(desc.get("std")),
                        "min": self._safe_float(desc.get("min")),
                        "q25": self._safe_float(desc.get("25%")),
                        "median": self._safe_float(desc.get("50%")),
                        "q75": self._safe_float(desc.get("75%")),
                        "max": self._safe_float(desc.get("max")),
                        "skewness": self._safe_float(stats_series.skew()),
                        "kurtosis": self._safe_float(stats_series.kurtosis()),
                    }
                )
            elif pd.api.types.is_datetime64_any_dtype(series):
                col_info.update(
                    {
                        "kind": "datetime",
                        "min": str(stats_series.min()),
                        "max": str(stats_series.max()),
                    }
                )
            else:
                top_values = stats_series.value_counts().head(5).to_dict()
                col_info.update(
                    {
                        "kind": "categorical",
                        "top_values": {str(k): int(v) for k, v in top_values.items()},
                    }
                )

            profile["columns"].append(col_info)

        return profile

    def _safe_float(self, val) -> float | None:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return round(float(val), 6)
