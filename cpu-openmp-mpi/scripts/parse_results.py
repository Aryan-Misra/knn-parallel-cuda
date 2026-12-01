# Parses experiment logs into a CSV of runtimes.
# Usage: python3 scripts/parse_results.py logs/maple_run.log results_maple.csv
#
# The run scripts print a "RUN version=... dataset=... workers=... rep=..." line
# before each execution; the program itself prints the "... required N ms ..."
# line. This script pairs them up.

import csv
import re
import sys

def main(log_path, csv_path):
    context = None
    rows = []

    run_re = re.compile(r'RUN version=(\S+) dataset=(\S+) workers=(\d+) rep=(\d+)')
    out_re = re.compile(r'required (\d+) ms CPU time.*Accuracy was ([\d.]+)')

    with open(log_path) as fh:
        for line in fh:
            m = run_re.search(line)
            if m:
                context = m.groups()
                continue
            m = out_re.search(line)
            if m and context:
                version, dataset, workers, rep = context
                rows.append([version, dataset, int(workers), int(rep),
                             int(m.group(1)), float(m.group(2))])
                context = None

    with open(csv_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['version', 'dataset', 'workers', 'rep', 'ms', 'accuracy'])
        w.writerows(rows)

    print('wrote %d rows to %s' % (len(rows), csv_path))

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python3 parse_results.py <log file> <output csv>')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
