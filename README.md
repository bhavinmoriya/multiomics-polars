# multiomics-polars

A lightweight, Polars-native toolkit for multi-omics data integration and
exploratory analysis: QC filtering, normalization, PCA, clustering,
differential-feature testing, and cross-layer correlation — with an
interactive Gradio dashboard on top.

Ships with a synthetic multi-omics cohort simulator (genomics / SNP
genotypes, transcriptomics / RNA-seq-like counts, proteomics, and clinical
metadata) so the full pipeline runs end-to-end with no external data
dependency, and doubles as a template for plugging in real cohort data
(e.g. TCGA-style tables) later.

## Why Polars

Omics matrices are wide (thousands of features) and QC / normalization is
applied per-feature across all samples. Expressing that as vectorized Polars
expressions (`pl.all().exclude("sample_id")`-style column operations)
instead of per-column Python loops keeps the pipeline fast and scales
cleanly to real-sized data, while staying easy to read.

## Project layout

```
src/multiomics_polars/
    simulate.py     # synthetic multi-omics cohort generator
    integration.py  # QC filtering, imputation, normalization, layer joining
    analysis.py      # PCA, KMeans, differential features, cross-layer correlation
    app.py           # Gradio dashboard
tests/
    test_pipeline.py
```

## Setup

```bash
uv sync
```

## Run the dashboard

```bash
uv run python -m multiomics_polars.app
```

## Run the pipeline from Python

```python
from multiomics_polars.simulate import simulate_cohort
from multiomics_polars.integration import preprocess_layer, integrate_layers
from multiomics_polars.analysis import run_pca, run_kmeans, differential_features

cohort = simulate_cohort(n_samples=200)

preprocessed = {
    "genomics": preprocess_layer(cohort["genomics"], log_transform=False),
    "transcriptomics": preprocess_layer(cohort["transcriptomics"]),
    "proteomics": preprocess_layer(cohort["proteomics"]),
}
integrated = integrate_layers(preprocessed)

pcs, pca = run_pca(integrated, n_components=2)
clusters = run_kmeans(integrated, n_clusters=2)
top_features = differential_features(
    integrated, cohort["ground_truth"], group_col="phenotype", top_n=20
)
```

## Tests

```bash
uv run pytest
```

## Notes on real data

To use real cohort data, replace `simulate_cohort()` with Polars readers for
your source files (`pl.read_csv`, `pl.read_parquet`, etc.), producing one
DataFrame per omics layer with a shared `sample_id` column — everything
downstream (`integration.py`, `analysis.py`, `app.py`) works unchanged.
