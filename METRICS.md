# Metrics used in each evaluation dimension

The benchmark scores every algorithm on five dimensions: fidelity, diversity, privacy, utility and speed.
Each dimension is measured by modality-specific metrics. Arrows give the direction of the score:
↑ higher is better, ↓ lower is better, →1 closer to 1 is better. Time series and graphs have no privacy metric;
time series have no diversity metric.

Every metric cites the paper it comes from. `-` marks a metric for which no defining paper was found: searches on the
web, in Crossref, arXiv, OpenAlex, Semantic Scholar, Papers With Code and Consensus (2026-12-07 and 2026-12-08) found
none for that exact definition, so it is a measure defined by this benchmark. No reference is guessed.

Code: `evaluate_metrics.py`, `bench/privacy.py`, `evaluate_utility.py` (tabular), `modalities/ts/metrics.py`
(time series), `modalities/graph/metrics.py` (graphs); directions in `assistant/kb/metrics_spec.py`.

## Tabular

### Fidelity (14)

| Metric | Meaning | Source |
|---|---|---|
| KL ↓ | Kullback–Leibler divergence between real and synthetic marginals, averaged over attributes | Kullback and Leibler, Ann. Math. Stat. 1951 |
| JS ↓ | Jensen–Shannon divergence between marginals, averaged over attributes | Lin, IEEE Trans. Inf. Theory 1991 |
| KS ↓ | Two-sample Kolmogorov–Smirnov statistic, averaged over attributes | Kolmogorov 1933; Smirnov 1948 |
| Chi2 ↓ | Chi-squared statistic between marginals, averaged over attributes | Pearson, Phil. Mag. 1900 |
| WD_mean ↓ | Mean Wasserstein distance between marginals | Du and Li, arXiv:2402.06806, 2024 (Wasserstein-based fidelity for tabular data) |
| PCA_WD_mean ↓ | Wasserstein distance on the leading principal components | - |
| MAD_mean ↓ | Normalised mean absolute difference between real and synthetic data | - |
| MMD ↓ | Maximum mean discrepancy with a multi-scale RBF kernel | Gretton et al., JMLR 2012 |
| pMSE ↓ | Propensity mean squared error: how well a classifier tells real from synthetic rows | Snoke et al., JRSS A 2018 (`snoke2018general`) |
| Q_multi_attr_sim ↑ | Multi-attribute cosine similarity to the closest real record | - |
| Moment_mean_diff, Moment_var_diff, Moment_skew_diff, Moment_kurt_diff ↓ | Differences between the first four moments of real and synthetic data | - |

### Diversity (8 scored)

| Metric | Meaning | Source |
|---|---|---|
| Precision ↑, Recall ↑, Density ↑, Coverage ↑ | k-NN based precision, recall, density and coverage of the real manifold (PRDC) | Naeem et al., ICML 2020 (`naeem2020reliable`) |
| Coverage_div ↑ | Fraction of real quantiles covered by synthetic data | - |
| Silhouette ↓ | Silhouette with real/synthetic labels: how separable the two sets are | Rousseeuw, J. Comput. Appl. Math. 1987 |
| Davies-Bouldin ↑ | Davies–Bouldin index with real/synthetic labels: higher means less overlap between clusters | Davies and Bouldin, IEEE TPAMI 1979 |
| FE_ratio_mean →1 | Mean ratio between synthetic and real feature entropy | - |

Computed and reported but not scored (no direction): `Compactness_cls_k` (intra-class compactness),
`mDCR` (mean distance to the closest real record), `DBI_div` (Davies–Bouldin index on the synthetic data).

### Privacy (6 scored)

| Metric | Meaning | Source |
|---|---|---|
| DCR_p5 ↑, DCR_median ↑ | Distance from each synthetic row to the closest training record (5th percentile and median) | Park et al., PVLDB 2018, doi:10.14778/3231751.3231757; percentile variant reviewed in Lautrup et al., SynthEval, Data Min. Knowl. Discov. 2024, doi:10.1007/s10618-024-01081-4; Trudslev et al., review of privacy metrics, arXiv:2507.11324, 2025 |
| DCR_ratio →1 | Median DCR divided by the same distance for unseen real test records | Platzer and Reutterer, Front. Big Data 2021, doi:10.3389/fdata.2021.679939 (holdout-based assessment) |
| exact_copy_rate ↓ | Share of synthetic rows at distance < 1e-8 from a training record | - |
| closer_than_holdout_share ↓ | Share of synthetic rows closer to the training set than held-out real records | Platzer and Reutterer, Front. Big Data 2021, doi:10.3389/fdata.2021.679939 (holdout-based assessment) |
| NNDR_mean ↑ | Mean ratio of first to second nearest-neighbour distance to the training set | Reviewed in Lautrup et al., SynthEval, Data Min. Knowl. Discov. 2024, doi:10.1007/s10618-024-01081-4; Trudslev et al., review of privacy metrics, arXiv:2507.11324, 2025 (original paper not identified) | |

`DCR_holdout_p5` is a reference value (unseen real data) and is not scored.

### Utility (3)

| Metric | Meaning | Source |
|---|---|---|
| F1 ↑, balanced accuracy ↑, PR-AUC ↑ | Minority-class F1, balanced accuracy and PR-AUC of classifiers trained on real plus synthetic data (gain over real only) and on synthetic data alone, tested on real data | Train-on-synthetic, test-on-real protocol: Esteban, Hyland and Rätsch, Real-valued (Medical) Time Series Generation with Recurrent Conditional GANs, arXiv:1706.02633, 2017 |

## Time series

### Fidelity (8)

| Metric | Meaning | Source |
|---|---|---|
| MDD ↓ | Distance between marginal histograms per time step and channel | Ang et al., PVLDB 2023 (`ang2023tsgbench`) |
| ACD ↓ | Difference between autocorrelations | Ang et al., PVLDB 2023 |
| SD ↓, KD ↓ | Absolute difference of skewness and kurtosis | Ang et al., PVLDB 2023 |
| ED ↓, DTW ↓ | Euclidean and dynamic-time-warping distance from each synthetic series to its nearest real series (nearest-neighbour variant of the TSGBench measures) | Ang et al., PVLDB 2023 |
| FD_feat ↓ | Fréchet distance on simple features (mean, std, lag-1 autocorrelation, slope); not the C-FID of TSGBench | - (adapted from the Fréchet distance of FID, Heusel et al., NeurIPS 2017) |
| DS ↓ | Discriminative score: abs(accuracy − 0.5) of a GRU separating real from synthetic series | Yoon et al., NeurIPS 2019 (`yoon2019timegan`) |

### Utility (2)

| Metric | Meaning | Source |
|---|---|---|
| PS ↓ | Predictive score: MAE of a GRU trained on synthetic data to predict the next step on real data | Yoon et al., NeurIPS 2019 (`yoon2019timegan`) |
| clf_acc_delta ↑ | Change in classifier accuracy when synthetic series are added (labelled data only) | - |

## Graphs

### Fidelity (5)

| Metric | Meaning | Source |
|---|---|---|
| struct_deg_mmd ↓, struct_clust_w1 ↓ | MMD between degree histograms and Wasserstein-1 between clustering-coefficient distributions | You et al., ICML 2018 (`you2018graphrnn`) |
| struct_deg_w1 ↓ | Wasserstein-1 between degree distributions | You et al., ICML 2018 (`you2018graphrnn`), which uses the first Wasserstein distance between degree distributions inside its MMD |
| struct_spec_mmd ↓, struct_spec_w1 ↓ | MMD and Wasserstein-1 between Laplacian spectra | Liao et al., NeurIPS 2019, arXiv:1910.00760 (MMD on degree, clustering, orbit and Laplacian spectrum; the Wasserstein-1 variant is ours) |

### Diversity (4)

| Metric | Meaning | Source |
|---|---|---|
| div_syn_uniqueness ↑, div_syn_novelty ↑ | Distinct and unseen synthetic graphs (Weisfeiler–Lehman hash) | Isomorphism-based definition: Guo and Zhao, A Systematic Survey on Deep Generative Models for Graph Generation, IEEE TPAMI 2023, doi:10.1109/tpami.2022.3214832; the WL hash is our cheaper proxy |
| div_syn_pairwise_dist ↑ | Mean distance between structural descriptors of synthetic graphs | - |
| div_syn_feat_dup_frac ↓ | Share of duplicated node features (node level) | - |

### Utility (3)

| Metric | Meaning | Source |
|---|---|---|
| delta_macro_f1 ↑, delta_accuracy ↑, delta_auc ↑ | Gain of a GIN (graph level) or GCN (node level) classifier trained with synthetic data | Zhao et al., AAAI 2021 (`zhao2021gaug`); Han et al., ICML 2022 (`han2022gmixup`) |

## Speed (all modalities)

| Metric | Meaning | Source |
|---|---|---|
| time_s ↓ | Wall-clock time of the generation run, in seconds | Not a published metric (measured by the benchmark) |
