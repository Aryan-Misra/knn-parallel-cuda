#!/bin/bash
# Packages the submission zip for Canvas: code, datasets, Makefile, Slurm
# scripts, and the report.
cd "$(dirname "$0")/.."
zip -r Assignment1_submission.zip \
    serial.cpp threaded.cpp openmp.cpp mpi.cpp \
    Makefile README.md report.docx \
    libarff datasets scripts \
    results_maple.csv results_athena.csv figures tables \
    -x "*.o" -x "*.exe" 2>/dev/null
echo "Created Assignment1_submission.zip"
