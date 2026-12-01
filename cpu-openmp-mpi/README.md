# Assignment 1 — Parallel and Distributed KNN

Implementations: `threaded.cpp` (POSIX threads), `openmp.cpp` (OpenMP), `mpi.cpp` (MPI).
All three keep the serial algorithm's exact per-query logic, so accuracy is identical
to `serial.cpp` on every dataset and worker count. `k` is a command-line parameter.

## 1. Build and sanity-check (maple.cs.vcu.edu)

```bash
make all
./serial   datasets/small-train.arff datasets/small-test.arff 3
./threaded datasets/small-train.arff datasets/small-test.arff 3 8
./openmp   datasets/small-train.arff datasets/small-test.arff 3 8
mpirun --oversubscribe -np 8 ./mpi datasets/small-train.arff datasets/small-test.arff 3
```

All four must print the same accuracy (85.00 on small, 27.57 on medium, 99.48 on large, k=3).

## 2. Full experiments on maple

```bash
bash scripts/run_maple.sh                                        # ~all configs x 3 reps
python3 scripts/parse_results.py logs/maple_run.log results_maple.csv
```

## 3. Full experiments on Athena (Slurm)

Copy the project to Athena, then:

```bash
make all
bash scripts/athena/submit_all.sh      # submits every job (serial, threads, openmp, mpi 1-node + multi-node)
squeue -u $USER                        # wait for all jobs to finish
cat logs/*.out > logs/athena_run.log
python3 scripts/parse_results.py logs/athena_run.log results_athena.csv
```

If `sbatch` rejects the jobs, Athena probably requires a partition/account:
check `sinfo` and add `--partition=...` (and `--account=...`) inside
`scripts/athena/submit_all.sh`, `threads.slurm`, and `mpi.slurm`.
If `module load gcc`/`openmpi` fails, run `module avail` and adjust the module names.

## 4. Figures, tables, and the report

Back on your own machine (or anywhere with Python + pandas/matplotlib/python-docx):

```bash
python3 scripts/make_figures.py results_maple.csv maple
python3 scripts/make_figures.py results_athena.csv athena
python3 scripts/build_report.py        # writes report.docx with all results filled in
```

## 5. Package for Canvas

```bash
bash scripts/package.sh                # creates Assignment1_submission.zip
```
