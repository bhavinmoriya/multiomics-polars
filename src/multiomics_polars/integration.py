"""Polars-native multi-omics integration: QC filtering, normalization, and
sample-wise joining across omics layers.

All heavy per-feature transforms are expressed as vectorized Polars
expressions over `pl.all().exclude("sample_id")` rather than per-column
Python loops, so this scales cleanly to real-sized omics matrices
(tens of thousands of features) while staying legible.
"""

from __future__ import annotations

import polars as pl


def feature_cols(df: pl.DataFrame, id_col: str = "sample_id") -> list[str]:
    return [c for c in df.columns if c != id_col]


def qc_filter(
    df: pl.DataFrame,
    id_col: str = "sample_id",
    max_missing_rate: float = 0.2,
    min_variance: float = 1e-8,
) -> pl.DataFrame:
    """Drop features with too much missingness or near-zero variance.

    Both checks are computed in a single Polars pass over the feature
    columns rather than one query per column.
    """
    feats = feature_cols(df, id_col)
    n = df.height

    missing_rate = df.select(
        [pl.col(c).is_null().sum().alias(c) for c in feats]
    ).row(0)
    variance = df.select([pl.col(c).var().alias(c) for c in feats]).row(0)

    keep = [
        c
        for c, miss, var in zip(feats, missing_rate, variance)
        if (miss / n) <= max_missing_rate and (var is not None) and var > min_variance
    ]
    return df.select([id_col, *keep])


def impute_median(df: pl.DataFrame, id_col: str = "sample_id") -> pl.DataFrame:
    """Fill missing values feature-wise with the column median."""
    feats = feature_cols(df, id_col)
    return df.with_columns(
        [pl.col(c).fill_null(pl.col(c).median()) for c in feats]
    )


def zscore_normalize(df: pl.DataFrame, id_col: str = "sample_id") -> pl.DataFrame:
    """Per-feature z-score normalization (mean 0, std 1)."""
    feats = feature_cols(df, id_col)
    exprs = [
        ((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).alias(c) for c in feats
    ]
    return df.with_columns(exprs)


def log1p_normalize(df: pl.DataFrame, id_col: str = "sample_id") -> pl.DataFrame:
    """log1p transform, suitable for count-like data (RNA-seq, proteomics
    intensities) before z-scoring."""
    feats = feature_cols(df, id_col)
    exprs = [pl.col(c).log1p().alias(c) for c in feats]
    return df.with_columns(exprs)


def preprocess_layer(
    df: pl.DataFrame,
    id_col: str = "sample_id",
    log_transform: bool = True,
    max_missing_rate: float = 0.2,
    min_variance: float = 1e-8,
) -> pl.DataFrame:
    """Standard per-layer pipeline: QC filter -> impute -> (log) -> z-score."""
    out = qc_filter(df, id_col, max_missing_rate, min_variance)
    out = impute_median(out, id_col)
    if log_transform:
        out = log1p_normalize(out, id_col)
    out = zscore_normalize(out, id_col)
    return out


def integrate_layers(
    layers: dict[str, pl.DataFrame],
    id_col: str = "sample_id",
    prefix_features: bool = True,
) -> pl.DataFrame:
    """Inner-join preprocessed omics layers on sample_id into one wide table.

    Feature columns are prefixed with the layer name (e.g. 'gene_0001' ->
    'transcriptomics__gene_0001') to keep provenance visible once layers are
    concatenated side by side.
    """
    joined: pl.DataFrame | None = None
    for name, df in layers.items():
        renamed = df.rename(
            {c: f"{name}__{c}" for c in feature_cols(df, id_col)}
        ) if prefix_features else df
        joined = renamed if joined is None else joined.join(renamed, on=id_col, how="inner")
    if joined is None:
        raise ValueError("No layers provided to integrate.")
    return joined
