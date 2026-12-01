# Parses experiment logs into CSV files.
# Usage: python3 scripts/parse_results.py <log file> <output csv>
#
# Every run in the logs is preceded by a line
#   RUN machine=... version=... dataset=... workers=... rep=... [nodes=...]
# followed by the program's own output ("... required X ms ... Accuracy was Y%" and, for
# GPU runs, "GPU breakdown: h2d A ms, kernel B ms, d2h C ms"). Correctness checks are
# "VERIFYRUN ..." lines followed by "VERIFY: N mismatches out of M ...".
# Writes <output csv> with one row per run, and <output>_verify.csv with the checks.
import csv
import re
import sys

RUN_RE = re.compile(r'^RUN (.*)$')
OUT_RE = re.compile(r'required ([\d.]+) ms.*?(?: on (.+?))?\. Accuracy was ([\d.]+)')
BRK_RE = re.compile(r'GPU breakdown: h2d ([\d.]+) ms, kernel ([\d.]+) ms, d2h ([\d.]+) ms')
VRUN_RE = re.compile(r'^VERIFYRUN (.*)$')
VER_RE = re.compile(r'VERIFY: (\d+) mismatches out of (\d+) predictions.*CPU accuracy ([\d.]+)')
ENV_RE = re.compile(r'^ENV host=(\S*) .*gpu=(.*)$')


def fields(text):
    return dict(kv.split('=', 1) for kv in text.split() if '=' in kv)


def main(log_path, csv_path):
    rows, checks = [], []
    ctx, vctx, last, gpu_env, host = None, None, None, '', ''
    with open(log_path, errors='replace') as fh:
        for line in fh:
            line = line.rstrip('\n')
            m = ENV_RE.match(line)
            if m:
                # each job log starts with the node and GPU it ran on
                host, gpu_env = m.group(1).strip(), m.group(2).strip()
                ctx, vctx, last = None, None, None       # a new job: forget any unfinished run
                continue
            if line.startswith(('SMOKE TEST', 'TRY LAUNCHER', 'LAUNCHER OK', 'COMPUTE MODE', 'GPUS ', 'LIBS ',
                                'NO WORKING', 'BUILD FAILED')):
                ctx, last = None, None                   # set-up output is not an experiment run
                continue
            m = RUN_RE.match(line)
            if m:
                ctx, last = fields(m.group(1)), None
                continue
            m = VRUN_RE.match(line)
            if m:
                vctx = fields(m.group(1))
                continue
            m = VER_RE.search(line)
            if m and vctx:
                checks.append({**vctx, 'node_gpu': gpu_env, 'mismatches': int(m.group(1)),
                               'predictions': int(m.group(2)), 'cpu_accuracy': float(m.group(3))})
                vctx = None
                continue
            m = BRK_RE.search(line)
            if m and last is not None:
                last.update(h2d_ms=float(m.group(1)), kernel_ms=float(m.group(2)), d2h_ms=float(m.group(3)))
                continue
            m = OUT_RE.search(line)
            if m and ctx:
                gpu = m.group(2) or (gpu_env if 'cuda' in ctx.get('version', '') else '')
                last = {'machine': ctx.get('machine', ''), 'version': ctx.get('version', ''),
                        'dataset': ctx.get('dataset', ''), 'workers': int(ctx.get('workers', 1)),
                        'rep': int(ctx.get('rep', 1)), 'nodes': int(ctx.get('nodes', 1)),
                        'tpb': ctx.get('tpb', ctx.get('workers', '') if ctx.get('version', '').startswith('cuda-') else ''),
                        'gpu': gpu, 'node': host, 'node_gpu': gpu_env,
                        'ms': float(m.group(1)), 'accuracy': float(m.group(3)),
                        'h2d_ms': '', 'kernel_ms': '', 'd2h_ms': ''}
                rows.append(last)
                ctx = None

    cols = ['machine', 'node', 'node_gpu', 'version', 'dataset', 'workers', 'nodes', 'tpb', 'rep', 'gpu',
            'ms', 'kernel_ms', 'h2d_ms', 'd2h_ms', 'accuracy']
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    vpath = csv_path[:-4] + '_verify.csv' if csv_path.endswith('.csv') else csv_path + '_verify.csv'
    with open(vpath, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['machine', 'node_gpu', 'dataset', 'version', 'mismatches',
                                           'predictions', 'cpu_accuracy'], extrasaction='ignore')
        w.writeheader()
        w.writerows(checks)
    bad = [c for c in checks if c['mismatches'] != 0]
    print('wrote %d runs to %s and %d correctness checks to %s (%d with mismatches)'
          % (len(rows), csv_path, len(checks), vpath, len(bad)))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python3 scripts/parse_results.py <log file> <output csv>')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
