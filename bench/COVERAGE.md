# Benchmark coverage

Source: `assistant/kb` (KB built with `python -m assistant.kb.build_kb`). 5688 combinations expected (datasets x algorithms x 3 seeds).

| Modality | Level | Expected | SUCCESS | FALLBACK | FAILED | Missing |
|---|---|---|---|---|---|---|
| graph | graph | 378 | 378 | 0 | 0 | 0 |
| graph | node | 144 | 144 | 0 | 0 | 0 |
| tabular | - | 4392 | 4253 | 36 | 100 | 3 |
| ts | - | 774 | 753 | 0 | 19 | 2 |
| **total** | | 5688 | 5528 | 36 | 119 | 5 |

## Known exceptions (to be declared in the paper)

- ts / sigcwgan / energy: over the 2-hour limit per combination (s0 FAILED by timeout; s1, s2 not run). Outcomes: MISSING 2, FAILED 1.
- tabular / prefair / vowel0: over the 2-hour limit per combination (stopped on the 3 seeds, no rows). Outcomes: MISSING 3.
- ts / tsgm-cgan / energy: not applicable: dataset without labels. Outcomes: FAILED 3.
- ts / tsgm-cbetavae / energy: not applicable: dataset without labels. Outcomes: FAILED 3.
- ts / tsgm-cgan / stock: not applicable: dataset without labels. Outcomes: FAILED 3.
- ts / tsgm-cbetavae / stock: not applicable: dataset without labels. Outcomes: FAILED 3.
- ts / tsgm-cgan / tv_air: not applicable: dataset without labels. Outcomes: FAILED 3.
- ts / tsgm-cbetavae / tv_air: not applicable: dataset without labels. Outcomes: FAILED 3.

## smote_variants oversamplers without synthetic rows (78 FAILED runs)

FAILED = the library did not produce synthetic rows comparable with the input (no new rows, data returned unchanged or filtered, or internal dimensionality reduction). Per algorithm (FAILED out of expected runs):

- sv-ans: 9 of 36
- sv-asmobd: 2 of 36
- sv-borderline-smote1: 3 of 36
- sv-borderline-smote2: 3 of 36
- sv-kerneladasyn: 3 of 36
- sv-nrsboundary-smote: 3 of 36
- sv-sl-graph-smote: 3 of 36
- sv-smobd: 15 of 36
- sv-soi-cj: 10 of 36
- sv-somo: 17 of 36
- sv-stefanowski: 3 of 36
- sv-symprod: 1 of 36
- sv-vis-rst: 6 of 36

Without any successful run (not executable in the sense of the paper): none

## FAILED and missing outside the exceptions (22)

| Modality | Level | Dataset | Algorithm | Seed | Outcome |
|---|---|---|---|---|---|
| tabular | - | cleveland-0_vs_4 | gx-adsgan | 0 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-adsgan | 1 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-adsgan | 2 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-nflow | 0 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-nflow | 1 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-nflow | 2 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-privbayes | 0 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-privbayes | 1 | FAILED |
| tabular | - | cleveland-0_vs_4 | gx-privbayes | 2 | FAILED |
| tabular | - | iris0 | ov-g-somo | 1 | FAILED |
| tabular | - | new-thyroid1 | ov-g-somo | 0 | FAILED |
| tabular | - | page-blocks-1-3_vs_4 | ov-dto-smote | 0 | FAILED |
| tabular | - | page-blocks-1-3_vs_4 | ov-dto-smote | 1 | FAILED |
| tabular | - | page-blocks-1-3_vs_4 | ov-dto-smote | 2 | FAILED |
| tabular | - | page-blocks-1-3_vs_4 | ov-leo-cvae | 0 | FAILED |
| tabular | - | page-blocks-1-3_vs_4 | ov-leo-cvae | 1 | FAILED |
| tabular | - | page-blocks-1-3_vs_4 | ov-leo-cvae | 2 | FAILED |
| tabular | - | vowel0 | gx-privbayes | 0 | FAILED |
| tabular | - | vowel0 | gx-privbayes | 1 | FAILED |
| tabular | - | vowel0 | gx-privbayes | 2 | FAILED |
| tabular | - | vowel0 | ov-g-somo | 0 | FAILED |
| tabular | - | vowel0 | ov-g-somo | 1 | FAILED |

## FALLBACK (declared reimplementations)

- tabular / kamino: 36 combinations

## KB rows outside the expected subset (0)

Test runs or datasets outside the subset: not counted.
