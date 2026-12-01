# Computes average runtimes, speedups, parallel efficiency, and an Amdahl's-law
# estimate of the parallel fraction from a results CSV, and renders the figures
# used in the report.
#
# Usage: python3 scripts/make_figures.py results_maple.csv maple
#        python3 scripts/make_figures.py results_athena.csv athena
# Output: figures/<label>_*.png and tables/<label>_*.csv

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(csv_path, label):
    os.makedirs('figures', exist_ok=True)
    os.makedirs('tables', exist_ok=True)

    df = pd.read_csv(csv_path)

    # Average the repetitions
    avg = (df.groupby(['version', 'dataset', 'workers'])['ms']
             .mean().reset_index().rename(columns={'ms': 'avg_ms'}))
    avg.to_csv(f'tables/{label}_avg_runtimes.csv', index=False)

    # Serial baseline per dataset (used for speedup)
    serial = avg[avg.version == 'serial'].set_index('dataset')['avg_ms']

    rows = []
    for _, r in avg.iterrows():
        if r.version == 'serial':
            continue
        base = serial.get(r.dataset)
        if base is None:  # fall back to the version's own 1-worker time
            base = avg[(avg.version == r.version) & (avg.dataset == r.dataset)
                       & (avg.workers == 1)].avg_ms.iloc[0]
        speedup = base / r.avg_ms if r.avg_ms > 0 and base > 0 else float('nan')
        efficiency = speedup / r.workers
        # Amdahl: S(p) = 1 / ((1-f) + f/p)  =>  f = (1 - 1/S) / (1 - 1/p)
        f = (1 - 1/speedup) / (1 - 1/r.workers) if r.workers > 1 and speedup > 0 else float('nan')
        rows.append([r.version, r.dataset, r.workers, round(r.avg_ms, 1),
                     round(speedup, 2), round(efficiency, 2),
                     round(f, 3) if f == f else ''])

    res = pd.DataFrame(rows, columns=['version', 'dataset', 'workers',
                                      'avg_ms', 'speedup', 'efficiency',
                                      'amdahl_parallel_fraction'])
    res.to_csv(f'tables/{label}_speedups.csv', index=False)
    print(res.to_string(index=False))

    # Figures: runtime and speedup vs workers, one panel per dataset
    for metric, ylabel, fname in [('avg_ms', 'Average runtime (ms)', 'runtime'),
                                  ('speedup', 'Speedup vs serial', 'speedup')]:
        datasets = sorted(res.dataset.unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.5))
        if len(datasets) == 1:
            axes = [axes]
        for ax, ds in zip(axes, datasets):
            sub = res[res.dataset == ds]
            for version in sorted(sub.version.unique()):
                vs = sub[sub.version == version].sort_values('workers')
                ax.plot(vs.workers, vs[metric], marker='o', label=version)
            if metric == 'speedup':
                w = sorted(sub.workers.unique())
                ax.plot(w, w, 'k--', lw=1, label='ideal (linear)')
            ax.set_xscale('log', base=2)
            if metric == 'avg_ms':
                ax.set_yscale('log')
            ax.set_xlabel('threads / processes')
            ax.set_ylabel(ylabel)
            ax.set_title(f'{ds} dataset ({label})')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.4)
        fig.tight_layout()
        fig.savefig(f'figures/{label}_{fname}.png', dpi=150)
        plt.close(fig)
        print(f'saved figures/{label}_{fname}.png')

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python3 make_figures.py <results csv> <label>')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
