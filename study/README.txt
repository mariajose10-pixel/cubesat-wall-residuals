Neural residual learning with adaptive finite element verification for structural optimization of CubeSat walls
Structural and Multidisciplinary Optimization
Public copy of Online Resource 2
Finite element responses, neural model fitting and replay of design verification

Purpose
This archive reproduces the five main tables and the selection analyses using
recorded finite element responses. It does not launch a solver. The benchmark
contains numerical evaluations of idealized assemblies under normalized probes.
It is not a qualification dataset. Online Resource 1 describes the geometry,
attachment conventions and paired refinement cases.

Quick start
Extract the entire ZIP to a short writable folder. In a clean Python 3.14
environment, from the directory containing this file, run

    python -m pip install -r requirements.txt
    python -B replay.py

The numerical replay was tested on Windows with NumPy 2.4.3 and SciPy 1.17.1.
Use the indicated dependency versions. Do not use Python's -O flag, as the
numerical checks use assertions. Do not edit or resave input files in a
spreadsheet, since the code checks their byte digests. No network connection
is used by the replay. Results are written to new subfolders. Rerunning the
script replaces the generated tables, leaving records and expected unchanged.

What to expect
The last line should read PASS. The article_tables folder will contain five
CSVs at manuscript precision. The source records retain unrounded values.
The script also compares the selected numeric fields in 35 rows of nominal
decisions, 35 rows of integrated results and 27 policy averages to within
1e-6 absolute difference. Refitting tolerances of 1e-7 apply to the selected
predictions. Optimizer versions or floating point libraries can affect fits.
Investigate a failed check before using any regenerated outputs.

Data and code
scale/blind.json contains the source records and preliminary responses.
scale/observed.json holds the detailed results. The candidates in common
are the 36 matched geometries. The extension is the six additional 3U
geometries. The combined set is their union with the matched 3U library.
A suffix indicating a finer mesh denotes a repeated geometrical design.
scale/scores21.py refits the source models and scores the decisions.
integrated/paired.py evaluates fixed representations. The CAD manifests
record channel geometry and dimensional checks for the associated designs.

core/journal/data contains supporting numerical records, including the N
library with 24 geometries. The N error sample precedes the T test.
core/confirm_inputs.json, history.csv and the locked forecasts define the
18 new T designs, two payload attachments and model assumptions. Cases in
core/cases.json record the detailed solutions. The replay recomputes the
conditional second choices from the inspected response. core/audit19.py
refits models and checks the decision records. core/mesh19.py reconstructs
the paired mesh comparison. The time adjustment for the interrupted T14
rail job is documented in core/timing.py and Online Resource 1.
The scripts reproduce the analysis from portable data. Original collection
helpers referenced in the research scripts are not required by replay.py.
Use only replay.py as the entry point. Hash records for prior runs refer to
their respective versions and are distinct from the distribution manifest.

File and variable conventions
records/Scale and records/Core contain the reference tables, including the
two additional 3U rail calculations. Some tables identify original solver
output files by digest for provenance. Raw solver binaries, CAD solids and
native screenshots are not required for replay and are not distributed here.
The FEM specification and verification checks are in Online Resource 1.
expected contains transcriptions of the five manuscript table layouts for
comparison. article.py constructs the tables from the replayed data.
All input files in this distribution are listed in MANIFEST.sha256.

Table 1   scale/tables/models.csv, reference rows
Table 2   scale/tables/decisions.csv and models.csv, common rows
Table 3   scale/tables/decisions.csv, EF and ER for all seven methods
Table 4   core/tables/mesh.csv, three layers at 4.4, 4.1 and 4.0 mm
Table 5   core/tables/primary.csv, grid 1, three models and three rules

FULL denotes the solid reference. F is the first frequency divided by its
reference and R is the maximum of the 17 strain energy ratios. Fp and Rp
are predictions. EF and ER denote mean absolute log errors in percent.
Upper holes and rail patches are identified as top and rack. The rule codes
locked, static2 and adaptive mean fixed list, reconsideration without an
error update and adaptive verification. Grid 0 is nominal. Grid 1 is the
40 by 50 midpoint grid and grid 2 is the 80 by 100 sensitivity grid.
The requirement pairs are integration points, not independent experiments.
The 108000 checked records are computational decisions, not solver runs.
Mass and missed saving are in g, frequency in Hz, time in s unless labelled
min, dimensions in mm and strain energy in J. Openings q are fractions.
Online Resource 1 provides further definitions and interpretation.
