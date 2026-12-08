# Third-party code and data

AugPilot orchestrates algorithms written by other people. **This repository does not contain their code**:
`scripts/fetch_algorithms.py` clones each repository at a pinned commit (`scripts/algorithms_manifest.json`) into
`Algorithms/`, which is git-ignored. Each cloned repository stays under its own licence, and you are responsible for
respecting it. Licences were read from the `LICENSE` files and source headers of the clones used in the benchmark;
this is a summary, not legal advice.

| Licence of the clone | Repositories |
|---|---|
| MIT | GOGGLE, CasTGAN, TabFairGAN, CUTS, TabDiff, tab-ddpm and its CTGAN, timeVAE, diffusion-ts, TimeVQVAE, GraphENS, GraphCL, FLAG, GRAND, DropEdge, GAug, RGAN |
| Apache-2.0 | Fair-SMOTE, CTAB-GAN, TabSyn, Kamino, synthetic-tabular-LLM, tsgm, TSDiff, SimPSI, time_series_augmentation, TimeGAN, PyGCL |
| No licence file found | SMOTE-CDNN, PreFair, CTAB-GAN-Plus, OCTree, HARMONIC, KoVAE, Conditional-Sig-Wasserstein-GANs (SigCWGAN), GraphSmote, g-mixup |
| Restricted | DIG (GPL-3.0, copyleft), GraphAug (research evaluation only), ImagenTime (files under NVIDIA CC BY-NC-SA 4.0) |
| Not public | SyRFDRes (no public URL: ask its authors) |

Without a licence file, all rights stay with the authors of that repository: use it only for the research evaluation
it was published for, or ask the authors.

`scripts/patches/` holds our changes to MIT and Apache-2.0 repositories (CasTGAN, GOGGLE, TabFairGAN, TabDiff,
TabSyn); they keep the licence of the code they modify. Our changes to repositories without a licence file
(SMOTE-CDNN, tab-ddpm/CTAB-GAN-Plus) are not published, so `fetch_algorithms.py` does not download those two repositories:
it lists them as manual steps with their links, and INSTALL.md says where to put them. The affected methods may need the
unpatched code to be adapted by hand.

The 86 `sv-*` oversamplers come from the `smote_variants` library (MIT, https://github.com/analyticalmindsltd/smote_variants,
version 1.0.1). It is not cloned: it is installed from PyPI with `pip install --no-deps smote-variants==1.0.1 minisom
metric-learn` (its own dependency list pulls in heavy packages). Each class cites the paper it implements; the
references we show come from the library's docstrings and are listed in `Algorithms/Algorithms.md`.

The 12 `ov-*` oversamplers, the 7 `gx-*` generative models, and the 4 `tsaug-*` transforms were added later and are installed
from PyPI or, for two of them, cloned (`scripts/algorithms_manifest.json`). Licences were read from the `LICENSE` file of
the repository or of the wheel; where sources disagree, the file is named:

| Licence | Packages and repositories |
|---|---|
| MIT | imbalanced-learn (SVMSMOTE), mgs-grf (MGS), knnor, arfpy (ARF), ForestDiffusion (the wheel carries the file, the repository root does not), TabFairGDT (text in the GitHub repository, none in the wheel), simplicial-smote-kdd2025 (clone), LEO-CVAE (clone) |
| Apache-2.0 | imbalanced-learn-extra (Geometric SMOTE, G-SOMO; the `LICENSE` file says Apache-2.0 while the package metadata says MIT), sagemaker-scikit-learn-extension (TAEI), synthcity (ADS-GAN, NFlow, Bayesian network, PrivBayes plugins), tsaug |
| BSD-3-Clause | pyloras (LoRAS and ProWRAS; a third-party port, not the authors' code), NetworkX (`double_edge_swap`) |
| Mixed | DTO-SMOTE (`dtosmote` on PyPI): MIT in the code header and on PyPI, BSD-3-Clause in the repository `LICENSE`, no licence file in the package |

The random-walk edge addition of `nl_rwedgeadd` and `gl_rwedgeadd` is a copy of `add_random_walk_edge` from
EdisonLeeeee/mooon (MIT), with a pure-torch walk.

`pip` dependencies keep their own licences (see `envs_lock/`).

Datasets are not redistributed. Each comes from its original source (UCI, KEEL, TUDataset and others; see
`catalog_info/datasets_*.json` for the notes we kept) with its own terms, which we have not audited.
