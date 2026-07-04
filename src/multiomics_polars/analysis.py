"""Exploratory analysis on top of an integrated multi-omics matrix:
PCA, KMeans clustering, per-feature differential testing, and cross-layer
correlation structure.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from multiomics_polars.integration import feature_cols


def run_pca(
    df: pl.DataFrame, id_col: str = "sample_id", n_components: int = 2
) -> tuple[pl.DataFrame, PCA]:
    """PCA over the integrated feature matrix. Returns a DataFrame with
    sample_id + PC columns, plus the fitted sklearn PCA object (exposes
    .explained_variance_ratio_)."""
    feats = feature_cols(df, id_col)
    X = df.select(feats).to_numpy()
    n_components = min(n_components, X.shape[1], X.shape[0])
    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(X)
    pc_cols = {f"PC{i+1}": scores[:, i] for i in range(n_components)}
    result = pl.DataFrame({id_col: df[id_col], **pc_cols})
    return result, pca


def run_kmeans(
    df: pl.DataFrame, id_col: str = "sample_id", n_clusters: int = 2, seed: int = 0
) -> pl.DataFrame:
    """KMeans over the integrated feature matrix. Returns sample_id + cluster
    label."""
    feats = feature_cols(df, id_col)
    X = df.select(feats).to_numpy()
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    return pl.DataFrame({id_col: df[id_col], "cluster": labels.astype(str)})


def differential_features(
    df: pl.DataFrame,
    group: pl.DataFrame,
    group_col: str,
    id_col: str = "sample_id",
    top_n: int = 20,
) -> pl.DataFrame:
    """Two-group Welch's t-test per feature, ranked by |t-statistic|.

    `group` must be a DataFrame with id_col and group_col containing exactly
    two distinct group values.
    """
    merged = df.join(group.select([id_col, group_col]), on=id_col, how="inner")
    labels = merged[group_col].unique().to_list()
    if len(labels) != 2:
        raise ValueError(f"differential_features requires exactly 2 groups, got {labels}")
    a_mask = (merged[group_col] == labels[0]).to_numpy()
    b_mask = ~a_mask

    feats = feature_cols(df, id_col)
    X = merged.select(feats).to_numpy()
    t_stats, p_vals = stats.ttest_ind(X[a_mask], X[b_mask], axis=0, equal_var=False)

    result = pl.DataFrame(
        {
            "feature": feats,
            "t_stat": t_stats,
            "p_value": p_vals,
            "abs_t": np.abs(t_stats),
        }
    ).sort("abs_t", descending=True)
    return result.head(top_n).drop("abs_t")


def cross_layer_correlation(
    layers: dict[str, pl.DataFrame],
    id_col: str = "sample_id",
    top_k_per_layer: int = 15,
) -> pl.DataFrame:
    """Feature-feature Pearson correlation matrix across layers, restricted
    to the top-variance features per layer to keep the matrix readable.

    Returns a long-format DataFrame: feature_a, feature_b, correlation.
    """
    trimmed: dict[str, pl.DataFrame] = {}
    for name, df in layers.items():
        feats = feature_cols(df, id_col)
        variances = df.select([pl.col(c).var().alias(c) for c in feats]).row(0)
        top = [f for f, _ in sorted(zip(feats, variances), key=lambda x: -(x[1] or 0))[:top_k_per_layer]]
        trimmed[name] = df.select([id_col, *top]).rename({c: f"{name}__{c}" for c in top})

    joined: pl.DataFrame | None = None
    for df in trimmed.values():
        joined = df if joined is None else joined.join(df, on=id_col, how="inner")
    assert joined is not None

    feats = feature_cols(joined, id_col)
    X = joined.select(feats).to_numpy()
    corr = np.corrcoef(X, rowvar=False)

    rows = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            rows.append((feats[i], feats[j], float(corr[i, j])))
    return pl.DataFrame(rows, schema=["feature_a", "feature_b", "correlation"], orient="row").sort(
        pl.col("correlation").abs(), descending=True
    )
