# CORAL-2 IPMPI Benchmarking Project

MPI communication profiling of CORAL-2 benchmark applications using a custom
IPMPI wrapper (based on Prof. Preeti's reference implementation, PAPI removed).

## Setup: this is Part 1 of 2
After extracting both this zip and Part 2, merge Part 2's trace_files/<app>/
subfolders into this trace_files/ folder (different apps, no overlap) before
pushing to git.

## Folder structure

- **trace_files/<app>/<run_folder>/** — raw MPI trace data, grouped by application
  (AMG, BDAS, HavoqGT, HPCG, Kripke, LAMMPS, Nekbone, Quicksilver — 60 runs each:
  3 sizes x 4 process counts x 5 repetitions)

- **extracted_data/** — mpi_summary_wide.csv, mpi_summary_long.csv, plot_summary.csv

- **plots/** — execution time, exec-vs-MPI-time, and per-function breakdown visualizations

- **scripts/** — extraction script and IPMPI wrapper source (incl. Fortran-bindings variant)

## Known deviations
- AMG: "large" size at np=16 uses a reduced problem size (OOM-safe)
- HavoqGT: BFS runtime does not reach the 1-2 min target at any tested/safe scale
- Kripke: "large" size exceeds the 1-2 min target at all process counts — documented, not re-run
