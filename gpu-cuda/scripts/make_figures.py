# Renders the report figures from the parsed results.
# Usage: python3 scripts/make_figures.py <gpu results csv> [<more gpu csvs> ...]
# Writes figures/*.png
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analysis_data as A

# Color-blind-safe categorical palette (Okabe-Ito), one fixed color per series
KCOL = {'cuda-global': '#0072B2', 'cuda-shared': '#E69F00', 'cuda-warp': '#009E73', 'cuda-warp_shared': '#CC79A7'}
GCOL = {'GTX 1080 Ti': '#009E73', 'V100S': '#0072B2', 'RTX 3060': '#56B4E9', 'A100': '#E69F00', 'H100': '#D55E00'}
INK, MUTED, GRID = '#222222', '#666666', '#dddddd'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'font.family': 'DejaVu Sans'})


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plain_log_labels(ax):
    """Log axis labelled with plain numbers (0.3, 1, 10) instead of 3x10^-1."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fmt = FuncFormatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_major_formatter(fmt)
    lo, hi = ax.get_ylim()
    # label the minor ticks too: all of them on a very short axis, otherwise only 2, 3 and 5
    lead = lambda v: int(round(v / 10 ** np.floor(np.log10(v))))
    some = FuncFormatter(lambda v, _: f'{v:g}' if lead(v) in (2, 3, 5) else '')
    span = hi / lo
    ax.yaxis.set_minor_formatter(fmt if span < 3 else some if span < 200 else NullFormatter())


def fig_sweep(gpu, model, out):
    """Kernel time vs threads per block for the 4 kernels, one panel per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, ds in zip(axes, A.DATASETS):
        for k in A.KERNELS:
            ys = [A.sweep_mean(gpu, model, k, ds, t, 'kernel_ms') for t in A.TPBS]
            ax.plot(range(len(A.TPBS)), ys, marker='o', ms=3.5, lw=1.6, color=KCOL[k], label=A.KERNEL_LABEL[k])
        ax.set_yscale('log')
        plain_log_labels(ax)
        ax.set_xticks(range(len(A.TPBS)))
        ax.set_xticklabels(A.TPBS)
        ax.set_xlabel('threads per block')
        ax.set_title(f'{ds} dataset', fontsize=8.5, loc='left')
        style(ax)
    axes[0].set_ylabel('kernel time (ms, log scale)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_cpu_vs_gpu(gpu, cpu, models, out):
    """Best time per implementation, log scale, one group per dataset."""
    # CPU implementations in shades of gray, GPUs in color
    series = [('CPU serial', '#4D4D4D'), ('CPU Pthreads best', '#7F7F7F'), ('CPU OpenMP best', '#A6A6A6'),
              ('CPU MPI best', '#CCCCCC')]
    for m in models:
        series.append((f'{m} (best kernel)', GCOL.get(m, '#000000')))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    width = 0.8 / len(series)
    for i, ds in enumerate(A.DATASETS):
        vals = [A.cpu_best(cpu, ds, 'serial')[1]]
        for vs in [['threaded'], ['openmp'], ['mpi-1node', 'mpi-multinode']]:
            b = A.cpu_best_any(cpu, ds, vs)
            vals.append(b[2] if b else np.nan)
        for m in models:
            b = A.best_config(gpu, m, ds)
            vals.append(b[2] if b else np.nan)
        for j, ((label, color), v) in enumerate(zip(series, vals)):
            x = i + (j - (len(series) - 1) / 2) * width
            ax.bar(x, v, width * 0.92, color=color, label=label if i == 0 else None)
    ax.set_yscale('log')
    plain_log_labels(ax)
    ax.set_xticks(range(len(A.DATASETS)))
    ax.set_xticklabels([f'{d} dataset' for d in A.DATASETS])
    ax.set_ylabel('time (ms, log scale)')
    style(ax)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_multi_gpu(gpu, model, out):
    """MPI+CUDA kernel time (slowest GPU) vs number of GPUs (1 node unless marked), per dataset."""
    mg = A.multi_gpu(gpu)
    mg = mg[mg.gpu_model == model]
    if not len(mg):
        return False
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, ds in zip(axes, A.DATASETS):
        for k in ['shared', 'warp', 'warp_shared']:
            sel = mg[(mg.dataset == ds) & (mg.kernel == k)].sort_values(['workers', 'nodes'])
            if not len(sel):
                continue
            one = sel[sel.nodes == 1]
            ax.plot(one.workers, one.kernel_ms, marker='o', ms=3.5, lw=1.6, color=KCOL['cuda-' + k], label=k)
            multi = sel[sel.nodes > 1]
            ax.scatter(multi.workers, multi.kernel_ms, marker='^', s=28, color=KCOL['cuda-' + k],
                       edgecolor='white', linewidth=0.6, zorder=3)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        plain_log_labels(ax)
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlabel('GPUs (one MPI rank each)')
        ax.set_title(f'{ds} dataset', fontsize=8.5, loc='left')
        style(ax)
    axes[0].set_ylabel('kernel time (ms, log scale)')
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker='^', ls='', color=MUTED, label='2 nodes'))
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return True


def fig_breakdown(gpu, model, out):
    """Where the time goes for the best configuration: copies to GPU, kernel, copy back."""
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    labels, h2d, ker, d2h, other = [], [], [], [], []
    for ds in A.DATASETS:
        b = A.best_config(gpu, model, ds)
        sel = gpu[(gpu.gpu_model == model) & (gpu.version == b[0]) & (gpu.dataset == ds) & (gpu.tpb == b[1])]
        labels.append(f'{ds}\n{A.KERNEL_LABEL[b[0]]}, {b[1]} thr/blk')
        h2d.append(sel.h2d_ms.mean())
        ker.append(sel.kernel_ms.mean())
        d2h.append(sel.d2h_ms.mean())
        other.append(max(sel.ms.mean() - h2d[-1] - ker[-1] - d2h[-1], 0))
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for vals, name, color in [(h2d, 'copy to GPU', '#56B4E9'), (ker, 'kernel', '#E69F00'),
                              (d2h, 'copy back', '#009E73'), (other, 'allocation and other', '#BBBBBB')]:
        tot = np.array(h2d) + np.array(ker) + np.array(d2h) + np.array(other)
        ax.barh(y, np.array(vals) / tot * 100, left=left, color=color, height=0.55, label=name,
                edgecolor='white', linewidth=1)
        left += np.array(vals) / tot * 100
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f'share of total time on {model} (%)')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_generations(gpu, models, out):
    """Best kernel time per GPU model, per dataset."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        vals = []
        for ds in A.DATASETS:
            b = A.best_config(gpu, m, ds)
            sel = gpu[(gpu.gpu_model == m) & (gpu.version == b[0]) & (gpu.dataset == ds) & (gpu.tpb == b[1])]
            vals.append(sel.kernel_ms.mean())
        xs = np.arange(len(A.DATASETS)) + (j - (len(models) - 1) / 2) * width
        ax.bar(xs, vals, width * 0.92, color=GCOL.get(m, '#000000'), label=m)
    ax.set_yscale('log')
    plain_log_labels(ax)
    ax.set_xticks(range(len(A.DATASETS)))
    ax.set_xticklabels([f'{d} dataset' for d in A.DATASETS])
    ax.set_ylabel('best kernel time (ms, log scale)')
    style(ax)
    ax.legend(ncol=len(models), fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(gpu_csvs, cpu_csv='results_cpu_assignment1.csv', primary=None):
    os.makedirs('figures', exist_ok=True)
    gpu, cpu, _ = A.load(gpu_csvs, cpu_csv)
    models = A.cuda_models(gpu)
    primary = primary or A.primary_model(gpu)
    for m in models:
        fig_sweep(gpu, m, f'figures/sweep_{m.replace(" ", "_")}.png')
    fig_cpu_vs_gpu(gpu, cpu, models, 'figures/cpu_vs_gpu.png')
    fig_generations(gpu, models, 'figures/gpu_generations.png')
    fig_breakdown(gpu, primary, 'figures/time_breakdown.png')
    # multi-GPU figure for the GPU model with the most multi-GPU configurations
    mg = A.multi_gpu(gpu)
    if len(mg):
        mg_model = mg.groupby('gpu_model').apply(lambda d: len(d[['workers', 'nodes']].drop_duplicates())).idxmax()
        fig_multi_gpu(gpu, mg_model, 'figures/multi_gpu.png')
    print('figures written for GPUs:', ', '.join(models), '| primary:', primary)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python3 scripts/make_figures.py <gpu results csv> [...]')
        sys.exit(1)
    sys.path.insert(0, os.path.dirname(__file__))
    main(sys.argv[1:])
