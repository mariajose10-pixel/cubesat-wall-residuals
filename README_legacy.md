# CubeSat wall selection across load cases

This repository reproduces the statistical and design comparisons from **recorded** finite element responses. The data comprise 56 nominal assemblies, with one solid reference per size, 17 source designs in 3U, and six calibration plus twelve held out designs in each of 1U and 6U. The two openings of one layout form a cluster. No spacecraft qualification or measured launch loads are implied.

## Quick start

Use Python 3.11 or later with assertions enabled. The package versions in requirements.txt record the tested Python 3.14 environment. To reproduce it, run the following commands from the extracted directory.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py --plots
```

Omit --plots for the numerical comparison alone. No ANSYS installation or network connection is needed after dependencies are installed. The script regenerates CSV files and tables/ in place. Plots are written as PDF and PNG to figures/. Keep the input files byte identical for the method checksum. On a different numerical stack a nonlinear fit can change. Inspect any failed tolerance check before interpreting results.

## Data and scope

* features.json holds the opening fraction, structural mass (kg), STEP digest, frequency (Hz), 17 solid strain energies (J), time (s) and simulation metadata. It excludes the Mechanical test labels. outcomes.json supplies these after prediction. The source and calibration rows have both fidelities. Each size starts with FULL.
* Load order is force X, Y, Z (1 N), moment X, Y, Z (0.1 N m), base acceleration X, Y, Z (1 m/s²), four local wall probes and four distributed wall probes (each 1 N). Divide each response by its own FULL value before taking the maximum R. F is the first frequency divided by its FULL value. The nominal study requires F ≥ 0.90 and R ≤ 1.50.
* walls.json contains plot outlines in mm for the independent side walls. numerical_audit.csv and refinement.csv contain recorded audit data. The latter summarizes four additional native solves, the selected design and its solid reference at each target size.
* This is the response dataset and analysis code. The commercial solver, full project trees, solid CAD and mesh files are outside this repository. Replaying the data cannot establish experimental validity.
* method.json and design_lock.json preserve the primary estimator specification and its original checksum. The scripts are portable extracts. Historical acquisition programs are excluded. This package supports computational replay, not independent certification of the chronology.

## Outputs and checks

1. models.py, forecast.py, gate.py and probes.py fit the networks, baselines and secondary models. The target frequency is shared in the comparisons between individual load models. Reference predictions are never inputs to training.
2. assessment.py and diagnostics.py reconstruct decisions, timing and paired errors. The script checks five quantities in each of 74 recorded endpoint rows in reference.csv. The 64 subsets per target are sensitivity analyses of the same six calibration cases.
3. stresscheck.py, matched.py and comparison.py are retrospective. The first checks simple slopes and offsets. The second holds hidden features fixed and checks 12 results against matched_reference.csv. The last varies requirements on a 41 × 51 grid, with verification of up to two candidates and a conditional third check after two failed checks. The additional checks use recorded outcomes. They do not simulate new hardware.
4. tables/assemblies.csv, energy.csv, per_layout.csv, endpoints.csv, sensitivity.csv, paired.csv, governing.csv, matched.csv and requirements.csv cover the main quantitative claims. In the last file the mean gap includes a zero saving when no inspected candidate passes. A successful recovery permits 1 mg in mass ties. These grid fractions are descriptive and do not estimate reliability.
5. Figures 01–09 carry descriptive filenames. Their numbering follows the script history. The method named neural corrects the maximum directly. The method named probeNN corrects each response first. A value of n = 0 always includes the target FULL reference.

## Interpretation

For six local examples the individual load correction reduces mean envelope error in both sizes. A simpler correction can recover the same best nominal mass. The largest missed saving under changed requirements occurs near a binding energy constraint. These results concern a finite library and idealized supports.
