# Loads and summarizes the experiment results (shared by make_figures / make_excel / make_report).
import os
import pandas as pd

DATASETS = ['small', 'medium', 'large']
KERNELS = ['cuda-global', 'cuda-shared', 'cuda-warp', 'cuda-warp_shared']
KERNEL_LABEL = {'cuda-global': 'global', 'cuda-shared': 'shared', 'cuda-warp': 'warp',
                'cuda-warp_shared': 'warp_shared'}
TPBS = [32, 64, 128, 256, 512, 1024]
# GPU models in order of release (oldest first)
GPU_ORDER = ['GTX 1080 Ti', 'V100S', 'RTX 3060', 'A100', 'H100']
GPU_INFO = {
    'GTX 1080 Ti': ('maple', 'Pascal, 2017, 28 SMs, 11 GB'),
    'V100S': ('Athena gpu-v100', 'Volta, 2019, 80 SMs, 32 GB'),
    'RTX 3060': ('local workstation', 'Ampere, 2021, 28 SMs, 12 GB'),
    'A100': ('Athena gpu-a100', 'Ampere, 2020, 108 SMs, 40/80 GB'),
    'H100': ('Athena gpu-h100', 'Hopper, 2022, 132 SMs, 80 GB'),
}
CPU_VERSIONS = ['serial', 'threaded', 'openmp', 'mpi-1node', 'mpi-multinode']
CPU_LABEL = {'serial': 'Serial', 'threaded': 'Pthreads', 'openmp': 'OpenMP',
             'mpi-1node': 'MPI (1 node)', 'mpi-multinode': 'MPI (multi-node)'}


def short_gpu(name):
    n = str(name or '')
    if 'A100' in n:
        return 'A100'
    if 'H100' in n:
        return 'H100'
    if 'V100' in n:
        return 'V100S' if 'V100S' in n else 'V100'
    if '1080 Ti' in n:
        return 'GTX 1080 Ti'
    if '3060' in n:
        return 'RTX 3060'
    return n


def load(gpu_csvs, cpu_csv):
    """Returns (gpu runs, CPU runs from Assignment 1, correctness checks)."""
    frames, checks = [], []
    for path in gpu_csvs:
        if not os.path.exists(path):
            continue
        frames.append(pd.read_csv(path))
        vpath = path[:-4] + '_verify.csv'
        if os.path.exists(vpath):
            checks.append(pd.read_csv(vpath))
    gpu = pd.concat(frames, ignore_index=True)
    gpu['gpu_model'] = gpu['node_gpu'].map(short_gpu)
    gpu['tpb'] = pd.to_numeric(gpu['tpb'], errors='coerce')
    for c in ['kernel_ms', 'h2d_ms', 'd2h_ms']:
        gpu[c] = pd.to_numeric(gpu[c], errors='coerce')
    verify = pd.concat(checks, ignore_index=True) if checks else pd.DataFrame()
    if len(verify):
        verify['gpu_model'] = verify['node_gpu'].map(short_gpu)
    cpu = pd.read_csv(cpu_csv)
    return gpu, cpu, verify


def gpus_present(gpu):
    present = [g for g in GPU_ORDER if g in set(gpu['gpu_model'])]
    others = sorted(set(gpu['gpu_model']) - set(present))
    return present + others


def cuda_models(gpu):
    """GPU models that have single-GPU CUDA runs (in release order)."""
    return [m for m in gpus_present(gpu) if (gpu[gpu.gpu_model == m].version.isin(KERNELS)).any()]


def primary_model(gpu):
    """GPU used for the main comparisons: the A100 if it has results, else the newest one."""
    models = cuda_models(gpu)
    return 'A100' if 'A100' in models else models[-1]


def sweep_mean(gpu, model, kernel, dataset, tpb, metric='ms'):
    sel = gpu[(gpu.gpu_model == model) & (gpu.version == kernel) & (gpu.dataset == dataset) & (gpu.tpb == tpb)]
    return sel[metric].mean() if len(sel) else None


def best_config(gpu, model, dataset):
    """Kernel and block size with the lowest average total time on this GPU and dataset."""
    sel = gpu[(gpu.gpu_model == model) & (gpu.version.isin(KERNELS)) & (gpu.dataset == dataset)]
    if not len(sel):
        return None
    g = sel.groupby(['version', 'tpb'])['ms'].mean()
    (version, tpb), ms = g.idxmin(), g.min()
    return version, int(tpb), ms


def serial_on_node(gpu, model, dataset, version='serial'):
    sel = gpu[(gpu.gpu_model == model) & (gpu.version == version) & (gpu.dataset == dataset)]
    return sel['ms'].mean() if len(sel) else None


def cpu_table(cpu, dataset):
    """Average CPU time (Assignment 1, Athena CPU nodes) per version x workers."""
    sel = cpu[cpu.dataset == dataset]
    return sel.groupby(['version', 'workers'])['ms'].mean().unstack(0)


def cpu_best(cpu, dataset, version):
    t = cpu_table(cpu, dataset)
    if version not in t:
        return None
    col = t[version].dropna()
    return int(col.idxmin()), col.min()


def cpu_best_any(cpu, dataset, versions):
    """Best (version, workers, ms) over several CPU versions, e.g. both MPI placements."""
    best = None
    for v in versions:
        b = cpu_best(cpu, dataset, v)
        if b and (best is None or b[1] < best[2]):
            best = (v, b[0], b[1])
    return best


def multi_gpu(gpu):
    """Average times of the MPI+CUDA runs, one row per (gpu_model, dataset, kernel, GPUs, nodes)."""
    sel = gpu[gpu.version.str.startswith('mpi-cuda-')].copy()
    if not len(sel):
        return pd.DataFrame()
    sel['kernel'] = sel.version.str.replace('mpi-cuda-', '', regex=False)
    g = sel.groupby(['gpu_model', 'dataset', 'kernel', 'tpb', 'workers', 'nodes']).agg(
        ms=('ms', 'mean'), kernel_ms=('kernel_ms', 'mean'), reps=('ms', 'size')).reset_index()
    return g
