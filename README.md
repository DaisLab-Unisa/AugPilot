# AugPilot: An Agent-Based Tool for Executing Ready-to-Use Data Augmentation Algorithms

**Raffaele Aurucci** [<img src="docs/orcid.svg" width="16" height="16" alt="ORCID">](https://orcid.org/0009-0009-9257-9710), **Stefano Cirillo** [<img src="docs/orcid.svg" width="16" height="16" alt="ORCID">](https://orcid.org/0000-0003-0201-2753), **Giuseppe Polese** [<img src="docs/orcid.svg" width="16" height="16" alt="ORCID">](https://orcid.org/0000-0002-8496-2658), **Giandomenico Solimando** [<img src="docs/orcid.svg" width="16" height="16" alt="ORCID">](https://orcid.org/0009-0000-6627-8820)

Department of Computer Science, University of Salerno, Fisciano (SA), Italy

## Architecture

![Overview of the main modules of AugPilot](docs/architecture.png)

*Overview of the main modules of AugPilot (Fig. 1 of the paper).*

## Abstract

Practitioners face dozens of data augmentation algorithms spread across incompatible codebases, evaluated with different
protocols, and with little guidance on which one suits a given dataset. AugPilot is an agent-based tool that helps users
select and execute augmentation algorithms for tables, time series, and graphs. It offers a catalogue of 210 published
algorithms that run in isolated environments through a single interface, and stores their measured quality and cost on
benchmark datasets in a knowledge base. For a new dataset, a meta-learning recommender ranks the algorithms from the
results measured on the most similar datasets, according to the user's priorities. A configurable AI agent orchestrates
the workflow: it sets up the execution environments, monitors the runs, and explains each recommendation from the
measured results.

## Project structure

| Folder | Content |
|---|---|
| `web_ui/` | Flask interface: Guided path, AI assistant, Catalog, Benchmarking, Control room (with Machines) |
| `assistant/` | agent loop, tools, recommender, score decomposition, knowledge base (`kb/`) |
| `modalities/` | catalogues, wrappers, and metrics for time series and graphs |
| `workers/`, `algorithms_runner.py`, `main.py` | tabular wrappers and runner |
| `evaluate_metrics.py`, `evaluate_utility.py`, `bench/privacy.py` | fidelity, diversity, utility, privacy |
| `bench/` | job runners with resume and coverage; the raw run results are not included, the knowledge base built from them is (`assistant/kb/`) |
| `distributed/` | remote-machine registry used by the Machines page |
| `scripts/` | environment setup, algorithm download, patches |
| `catalog_info/` | dataset and algorithm descriptions |
| `docs/` | algorithm and dataset lists, figures of this README |

Not included: the code of the algorithms (`Algorithms/`), which belongs to its authors and has its own licences
(`scripts/fetch_algorithms.py` downloads it; read [THIRD_PARTY.md](THIRD_PARTY.md) first); the datasets, which keep the
terms of their sources (only a 912-byte Iris fragment, `datasets/iris0_min.csv`, is included as a test fixture); and
model weights, since benchmark jobs store only the synthetic samples, which are not included either.

## Documentation

| Document | Content |
|---|---|
| [docs/ALGORITHMS.md](docs/ALGORITHMS.md) | the 210 algorithms of the catalogue, with paper and code links |
| [docs/DATASETS.md](docs/DATASETS.md) | the datasets, with their sources; the benchmark datasets are marked |
| [assistant/kb/PROFILE_WEIGHTS.md](assistant/kb/PROFILE_WEIGHTS.md) | weights of the priority profiles (balanced, utility, fidelity, diversity, privacy, speed) for each modality |
| [METRICS.md](METRICS.md) | the quality and cost metrics, with their sources |
| [INSTALL.md](INSTALL.md) | full installation instructions |
| [THIRD_PARTY.md](THIRD_PARTY.md) | licences of third-party code and data |
| [bench/COVERAGE.md](bench/COVERAGE.md) | benchmark coverage: runs per algorithm, dataset and status |

## Algorithms and benchmark

| Modality | Algorithms in the catalogue | Executable (at least one completed run) |
|---|---|---|
| Tables | 122 (17 + 86 oversamplers of smote-variants + 12 further oversamplers + 7 generative models) | 122 |
| Time series | 43 (39 + 4 augmentation transforms) | 43 |
| Graphs | 45 (41 + 4 rewiring methods) | 45 |

The benchmark behind the knowledge base covers 12 tabular, 6 time-series, and 8 graph datasets, every executable
algorithm, and seeds 0, 1, and 2: 5688 planned combinations, of which 5528 succeeded, 36 (all Kamino, a
reimplementation) completed as fallbacks, 119 failed (78 of them runs of smote-variants oversamplers in which the
library returned no comparable synthetic rows, 22 of six newer tabular methods, 18 of two class-conditional time-series
generators on datasets without labels, and one SigCWGAN run that exceeded the two-hour limit), and 5 were not run
([bench/COVERAGE.md](bench/COVERAGE.md)).

## Requirements

| | |
|---|---|
| Operating system | Windows 11 (Linux and macOS were not tested) |
| Software | Python 3.10 or later, `git`, PowerShell |
| GPU | NVIDIA with CUDA 12.4 drivers, for the generative algorithms (the classical ones run on CPU) |
| Assistant (optional) | a local [Ollama](https://ollama.com) server, an Ollama Cloud key, or an Anthropic API key |

## Installation

Full instructions are in [INSTALL.md](INSTALL.md). In short:

```powershell
git clone https://github.com/DaisLab-Unisa/AugPilot.git
cd AugPilot
powershell -ExecutionPolicy Bypass -File scripts\install.ps1     # interface, environments, algorithm code, check
.venv\Scripts\python -m web_ui.app                              # http://127.0.0.1:5005
```

The language-model assistant is optional: set `ASSISTANT_ENABLED=0` to run without it, or use a local
[Ollama](https://ollama.com) server (`gpt-oss:20b` or `gpt-oss:120b`) to run with it. Six algorithms need a manual download
(table in INSTALL.md). Datasets are not included: see [docs/DATASETS.md](docs/DATASETS.md).

The interface is available in English (default), Italian, French, German, Spanish, Chinese, and Arabic: use the language selector in the
navigation bar. The translations in `web_ui/static/i18n/` were produced with DeepL and have not been reviewed by a native speaker.
They cover the interface text, the algorithm and dataset descriptions of the catalogue, and messages with numbers or names (for example "0 selected of 36"). Not translated: the paper citations in the catalogue, the data of the Machines page, texts that the server generates at run time (recommender warnings and explanations), and the answers of the assistant, which are always in English. Manual corrections of single translations are in `scripts/i18n_overrides.json`. Regenerate with `python scripts/i18n_extract.py` and
`python scripts/i18n_translate.py` (DeepL key in `DEEPL_API_KEY`).

## Usage

```powershell
envs\tabular\Scripts\python main.py --algorithms smote --datasets iris0_min      # tables (122 in the catalogue; "all" does not include the oversamplers; the 90 `sv-*` oversamplers are requested by name or with `--algorithms oversamplers`)
python run_modality.py --list                                                    # time-series and graph algorithms
python run_modality.py --modality ts --algorithms jitter --datasets sine_small --epochs 5
python -m assistant.cli tools                                                    # the agent's tools, from the shell
```

Reproduce the benchmark (one job per GPU; each combination is written as soon as it finishes and skipped on restart):

```powershell
envs\tabular\Scripts\python -m bench.run_tab_job --datasets pima yeast1 --algorithms all --seeds 0 1 2 --epochs 1000 --results-file bench\results\my_tab.jsonl
envs\ts\Scripts\python -m bench.run_mod_job --modality ts --datasets sine_small cbf --algorithms all --seeds 0 1 2 --epochs 50 --results-file bench\results\my_ts.jsonl
python -m assistant.kb.build_kb        # rebuild the knowledge base from your own bench/results/**/*.jsonl
python -m bench.coverage_table         # coverage table, written to bench/COVERAGE.md
```

## Security of user algorithms

Algorithms you add yourself (a folder or a .zip with `augment.py`) run your code, so every step asks for your confirmation.

- **Intake.** Reading the archive runs nothing. Archives larger than 200 MB once extracted, with more than 2,000 files,
  symbolic links, absolute or `..` paths, or `.pth` files are refused. The card stores the SHA-256 of the archive and lists
  calls worth a look (`os.system`, `subprocess`, `socket`, `requests`, `eval`, `exec`): a warning, not a guarantee.
- **Environment.** If the algorithm has a `requirements.txt`, `prepare_algorithm_env` creates `kb_user/envs/<key>` and installs
  binary wheels only (`pip install --only-binary=:all:`, so no `setup.py` runs).
- **Runs.** With Docker, in a container without network (`--network none`, memory and CPU limits, read-only file system,
  algorithm and data mounted read-only). Without Docker the run is **not sandboxed**: it is a normal process on your
  computer. It gets only the environment variables Python needs (no API keys), works in a temporary folder and is stopped
  beyond 4 GB of memory, its CPU-time limit, 900 s of wall time or 512 MB of output. Run only code you trust.

## Video Demo

The video demonstration can be accessed via the following link: [https://youtu.be/YjcpwslGRI8](https://youtu.be/YjcpwslGRI8)

## How to cite

By using this code, you agree to cite the following article (fill in the final bibliographic details once available):

```bibtex
@inproceedings{aurucci2027augpilot,
  title={AugPilot: An Agent-Based Tool for Executing Ready-to-Use Data Augmentation Algorithms},
  author={Aurucci, Raffaele and Cirillo, Stefano and Polese, Giuseppe and Solimando, Giandomenico},
  booktitle={},
  year={2027},
  note={Submitted}
}
```

## Licence

The code in this repository is released under the MIT licence (`LICENSE`). Third-party code and data keep their own
terms: see [THIRD_PARTY.md](THIRD_PARTY.md).
