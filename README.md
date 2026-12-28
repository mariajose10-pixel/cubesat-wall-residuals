# Neural residual learning with adaptive finite element verification for structural optimization of CubeSat walls

**Maria Cortez-Huaycho, Chen Shenyan and Huang Hai**  
School of Astronautics, Beihang University

[Open the executed Jupyter notebook](CubeSat_wall_optimization.ipynb) · [Analysis and data](study/) · [Data dictionary and replay guide](study/README.txt)

This repository accompanies the submitted study. The notebook reconstructs Tables 1–5 from archived finite element responses and compares three verification rules. It separates the matched 1U, 3U and 6U comparisons from the independent 6U test.

## Run the notebook

Download this repository with **Code → Download ZIP** and extract it, or clone it with Git. From the repository root in a fresh Python 3.14 environment, run

```sh
python -m pip install -r requirements-notebook.txt
python -m jupyter lab CubeSat_wall_optimization.ipynb
```

Choose **Run → Run All Cells**. Expect **PASS | Five tables and paired decision checks**. The notebook verifies all 201 files against the release manifest before using a temporary copy. Set `EXPORT_TABLES = True` in the final cell to save the five CSV files. You can also run the notebook beside an original copy of `ESM_2.zip` with the same dependencies. It automatically uses the local study directory when both inputs are present.

## Reproduce the results without Jupyter

Run in a writable copy of the repository. The script writes generated tables to subdirectories, including `study/article_tables/`. The last line should be **PASS**.

```sh
cd study
python -m pip install -r requirements.txt
python -B replay.py
```

The tested environment used Windows, Python 3.14.3, NumPy 2.4.3 and SciPy 1.17.1. Keep assertions enabled. Do not resave input CSV files in a spreadsheet. The replay refits the models, checks decision summaries with an absolute tolerance of 1e-6 and compares the manuscript tables at their printed precision. If a numerical check fails, inspect the environment and the reported discrepancy before interpreting the result.

## Scope of replication

| Question | Study sample | Reproduced output |
| --- | --- | --- |
| Which walls meet the nominal constraints? | 12 matched designs per size plus six further 3U designs | Reference properties, feasible selections and structural mass saved |
| Does improved prediction change selection? | 17 perforated 3U training designs and 36 matched test designs | Frequency and energy errors, missed savings and checks |
| Which decisions survive mesh refinement? | Four 6U designs, two attachments and three paired mesh sizes | Frequency margins and energy ratios |
| Does updating help beyond reopening? | 18 separate 6U designs in three libraries with two attachments | Fixed, Reopen and Adaptive decisions, costs and sensitivity to requirement grid resolution |

The matched selections save **4.68%, 5.19% and 5.41%** of reference structural mass at nominal resolution. For the load network in the independent 6U test, mean missed saving falls from **1.920 g** with a fixed list to **0.038 g** when the list can reopen and **0.032 g** with adaptive updating on the primary grid. Reopening explains most of this change. The incremental ordering reverses on the finer requirement grid.

The 12,000 primary settings per model and rule are quadrature points evaluated on a finite set of geometries. They share the same recorded responses. Times are reconstructed analysis costs under the assumptions in the study. No new ANSYS solve or network connection is required after setup. The normalized loads and numerical checks do not establish flight qualification.

## Files and provenance

- [replay.py](study/replay.py) runs the full numerical analysis. [article.py](study/article.py) constructs and checks the tables.
- [scale](study/scale/) contains training, prediction and design selection across sizes. [integrated](study/integrated/) evaluates alternative model representations.
- [core](study/core/) contains the independent verification study, mesh comparisons and cost analyses. [records](study/records/) and [expected](study/expected/) hold reference outputs for verification.
- [MANIFEST.sha256](study/MANIFEST.sha256) lists file checksums. The source scripts, inputs and results match Online Resource 2 byte for byte. The public README omits the contact block, and its checksum has been updated. The original supplement ZIP has SHA-256 `bb75a05846f5f60d2b3446f2e99a25964d5b4a097fd0f68b5bda95d30b89112b`.
- Online Resource 1 describes the finite element formulation and verification protocol. Native solver files, proprietary software and the manuscript are outside this distribution.

## Earlier benchmark

The [earlier benchmark](README_legacy.md) and its original scripts remain at the repository root for existing users. Its `reproduce.py` and root `requirements.txt` belong to that earlier analysis. Use the notebook above or `study/replay.py` for the submitted results.
