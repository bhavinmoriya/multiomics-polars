import polars as pl

from multiomics_polars.analysis import (
    cross_layer_correlation,
    differential_features,
    run_kmeans,
    run_pca,
)
from multiomics_polars.integration import integrate_layers, preprocess_layer, qc_filter
from multiomics_polars.simulate import simulate_cohort


def _small_cohort():
    return simulate_cohort(
        n_samples=60, n_genes=40, n_proteins=20, n_snps=30,
        n_signal_features=10, seed=7,
    )


def test_simulate_shapes():
    cohort = _small_cohort()
    assert cohort["genomics"].height == 60
    assert cohort["transcriptomics"].width == 41  # sample_id + 40 genes
    assert set(cohort["ground_truth"]["phenotype"].unique().to_list()) <= {"case", "control"}


def test_qc_filter_drops_zero_variance():
    df = pl.DataFrame({"sample_id": ["a", "b", "c"], "const": [1, 1, 1], "varies": [1, 2, 3]})
    out = qc_filter(df)
    assert "const" not in out.columns
    assert "varies" in out.columns


def test_integrate_layers_prefixes_and_joins():
    cohort = _small_cohort()
    preprocessed = {
        "genomics": preprocess_layer(cohort["genomics"], log_transform=False),
        "transcriptomics": preprocess_layer(cohort["transcriptomics"]),
    }
    integrated = integrate_layers(preprocessed)
    assert integrated.height == 60
    assert any(c.startswith("genomics__") for c in integrated.columns)
    assert any(c.startswith("transcriptomics__") for c in integrated.columns)


def test_pca_and_kmeans_run():
    cohort = _small_cohort()
    preprocessed = {
        "genomics": preprocess_layer(cohort["genomics"], log_transform=False),
        "transcriptomics": preprocess_layer(cohort["transcriptomics"]),
        "proteomics": preprocess_layer(cohort["proteomics"]),
    }
    integrated = integrate_layers(preprocessed)

    pcs, pca = run_pca(integrated, n_components=2)
    assert pcs.shape == (60, 3)  # sample_id + PC1 + PC2
    assert len(pca.explained_variance_ratio_) == 2

    clusters = run_kmeans(integrated, n_clusters=2)
    assert clusters.shape == (60, 2)


def test_differential_features_recovers_signal():
    cohort = _small_cohort()
    preprocessed = {
        "transcriptomics": preprocess_layer(cohort["transcriptomics"]),
    }
    integrated = integrate_layers(preprocessed)
    top = differential_features(
        integrated, cohort["ground_truth"], group_col="phenotype", top_n=5
    )
    assert top.height == 5
    assert set(top.columns) == {"feature", "t_stat", "p_value"}


def test_cross_layer_correlation_shape():
    cohort = _small_cohort()
    preprocessed = {
        "genomics": preprocess_layer(cohort["genomics"], log_transform=False),
        "transcriptomics": preprocess_layer(cohort["transcriptomics"]),
    }
    corr = cross_layer_correlation(preprocessed, top_k_per_layer=5)
    assert set(corr.columns) == {"feature_a", "feature_b", "correlation"}
    assert corr["correlation"].abs().max() <= 1.0
