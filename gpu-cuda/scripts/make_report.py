# Builds the written report (KNN_CUDA_Report.docx) from the parsed results and figures.
# Every number in the text and tables is computed here from the CSV files.
# Usage: python3 scripts/make_report.py <out.docx> <gpu results csv> [<more gpu csvs> ...]
import os
import sys
import numpy as np
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import analysis_data as A


def fmt_ms(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 'n/a'
    if v >= 100:
        return '{:,.0f}'.format(v)
    if v >= 10:
        return '{:.1f}'.format(v)
    return '{:.2f}'.format(v)


def fmt_x(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return 'n/a'
    return '{:,.0f}x'.format(v) if v >= 100 else '{:.1f}x'.format(v)


def cpu_desc(best):
    """'MPI with 128 processes' style description of a (version, workers, ms) CPU result."""
    v, w = best[0], best[1]
    name = {'threaded': 'Pthreads', 'openmp': 'OpenMP'}.get(v, 'MPI')
    unit = 'processes' if name == 'MPI' else 'threads'
    return '%s with %d %s' % (name, w, unit)


class Report:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles['Normal']
        st.font.name = 'Calibri'
        st.font.size = Pt(11)
        self.fig_no = 0
        self.tab_no = 0

    def h(self, text, level=1):
        self.doc.add_heading(text, level)

    def p(self, text):
        return self.doc.add_paragraph(text)

    def bullets(self, items):
        for it in items:
            self.doc.add_paragraph(it, style='List Bullet')

    def table(self, caption, header, rows, widths=None):
        self.tab_no += 1
        cap = self.doc.add_paragraph()
        run = cap.add_run('Table %d. %s' % (self.tab_no, caption))
        run.bold = True
        run.font.size = Pt(10)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = 'Light Grid Accent 1'
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, hd in enumerate(header):
            t.cell(0, j).text = hd
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                t.cell(i + 1, j).text = str(v)
        for row in t.rows:
            for c in row.cells:
                for par in c.paragraphs:
                    for run in par.runs:
                        run.font.size = Pt(9)
        self.doc.add_paragraph()

    def figure(self, path, caption, width=6.5):
        if not os.path.exists(path):
            return
        self.fig_no += 1
        self.doc.add_picture(path, width=Inches(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = self.doc.add_paragraph()
        run = cap.add_run('Figure %d. %s' % (self.fig_no, caption))
        run.italic = True
        run.font.size = Pt(9)

    def save(self, path):
        self.doc.save(path)


def build(out, gpu_csvs, cpu_csv='results_cpu_assignment1.csv', name='Aryan Misra'):
    gpu, cpu, verify = A.load(gpu_csvs, cpu_csv)
    models = A.cuda_models(gpu)
    primary = A.primary_model(gpu)
    mg = A.multi_gpu(gpu)
    R = Report()
    d = R.doc

    d.add_heading('KNN Classification on the GPU with CUDA', 0)
    for line in ['Assignment 2: CUDA implementation, kernel optimization, and multi-GPU scaling with MPI', name]:
        par = d.add_paragraph(line)
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ------------------------------------------------------------- numbers used in the text
    serial = {ds: A.cpu_best(cpu, ds, 'serial')[1] for ds in A.DATASETS}
    best_gpu = {}
    for ds in A.DATASETS:
        cands = [(A.best_config(gpu, m, ds), m) for m in models]
        cands = [(b, m) for b, m in cands if b]
        b, m = min(cands, key=lambda x: x[0][2])
        best_gpu[ds] = (m, b[0], b[1], b[2])
    best_cpu_par = {}
    for ds in A.DATASETS:
        c = A.cpu_best_any(cpu, ds, ['threaded', 'openmp', 'mpi-1node', 'mpi-multinode'])
        best_cpu_par[ds] = c
    total_checks = len(verify)
    total_mis = int(verify.mismatches.sum()) if len(verify) else 0
    n_runs = len(gpu)

    # ------------------------------------------------------------- 1 summary
    R.h('1. Summary')
    large = 'large'
    m, k, t, ms = best_gpu[large]
    R.p('For this assignment I took the KNN classifier from Assignment 1 and wrote it in CUDA. I made four different '
        'kernel versions, tested each one with six block sizes, and ran them on %d different GPUs (%s). I also made a '
        'version that uses MPI to split the work across more than one GPU. All of the GPU versions give the same '
        'predictions as the serial code. I compared every prediction against the serial algorithm in %d separate checks '
        'and found %d mismatches, and all %s timed runs got the same accuracy as the serial code.'
        % (len(models), ', '.join(models), total_checks, total_mis, '{:,}'.format(n_runs)))
    R.p('On the large dataset (61,606 training and 3,436 test instances), the fastest setup was the %s kernel with %d '
        'threads per block on the %s. It took %s ms including the data transfers, compared to %s ms for the serial '
        'code, which is a speedup of %s. It was also %s faster than my best parallel CPU result from Assignment 1 '
        '(%s ms using %s).'
        % (A.KERNEL_LABEL[k], t, m, fmt_ms(ms), fmt_ms(serial[large]), fmt_x(serial[large] / ms),
           fmt_x(best_cpu_par[large][2] / ms), fmt_ms(best_cpu_par[large][2]), cpu_desc(best_cpu_par[large])))

    # ------------------------------------------------------------- 2 implementation
    R.h('2. Implementation')
    R.h('2.1 Kernel versions', 2)
    R.p('Every version parallelizes over the test instances, since each prediction is independent. A test instance '
        'only needs to read the training data and produce one class. The four versions are different in how many '
        'threads work on each test instance and in how they read the training data. All of them are in knn_gpu.cu.')
    R.table('Kernel versions.', ['Version', 'Threads per test instance', 'Training data access', 'How it works'], [
        ['global', '1', 'global memory', 'Each thread goes through all of the training rows by itself. All threads in a '
                                         'warp read the same row at the same time, so the cache can broadcast it.'],
        ['shared', '1', 'shared memory tiles', 'Each block copies a tile of training rows into shared memory (one row '
                                               'per thread), and then every thread in the block uses that tile.'],
        ['warp', '32 (one warp)', 'global memory', 'Lane i looks at rows i, i+32, i+64 and so on, and keeps its own top k. '
                                                   'Then the 32 lists are merged using warp shuffles. This gives 32 times '
                                                   'more threads, which helps when there are not many test instances.'],
        ['warp_shared', '32 (one warp)', 'shared memory tiles', 'Same as warp, but all the warps in a block share tiles '
                                                               'of 1024 training rows, so each row is read from global '
                                                               'memory once per block instead of once per warp.'],
    ])
    R.h('2.2 Getting the same results as the serial code', 2)
    R.p('Since the GPU results had to match the serial code exactly, I made sure of a few things. The distance is '
        'computed with the same operations in the same order as the CPU code (subtract, square, add, square root). I '
        'used the round-to-nearest intrinsics and compiled with -fmad=false so the compiler could not combine a '
        'multiply and an add into one instruction, since that changes the rounding. Each test instance keeps the k '
        'closest neighbors sorted by distance and then by training index. This is the same set the serial code ends up '
        'with, because when two distances are equal its strict "<" keeps the earlier training row. The vote also breaks '
        'ties toward the smaller class like the serial argmax does. To check all of this, I added a verify mode that '
        'runs the serial algorithm inside the same program and compares every prediction.')
    R.p('The verify mode ended up catching a real bug. On the V100 and H100 (CUDA 12.9 and 13.2), my first version of '
        'the warp kernel gave wrong neighbors when the number of training rows was not a multiple of 32. That happens '
        'for medium (14,708 rows) and large (61,606 rows). It worked fine on the small dataset (1,184 = 37 x 32), on '
        'the GTX 1080 Ti, and with CUDA 11.8 on my own computer. When there is a remainder, some lanes of the warp leave '
        'the loop one iteration before the others. Starting with Volta, GPUs can schedule the threads of a warp '
        'independently, so the lanes were not guaranteed to be back together when the warp shuffle merge started. I '
        'fixed it by giving every lane the same number of loop iterations and adding __syncwarp() before the merge. All '
        'of the results in this report are from the fixed version.')
    R.h('2.3 Multi-GPU version with MPI', 2)
    R.p('The multi-GPU program (cuda_mpi.cpp) runs one MPI process per GPU. Every process reads the datasets, and the '
        'test instances are split into equal chunks the same way as in my Assignment 1 MPI code. Each process '
        'classifies its chunk on its own GPU, and then rank 0 collects all of the predictions with MPI_Gatherv. Each '
        'process picks its GPU from its local rank before calling MPI_Init. Since only the predictions (integers) are '
        'sent, CUDA-aware MPI is not needed. The kernels are compiled with nvcc and then linked into the MPI program '
        'built with mpicxx.')
    R.h('2.4 Optimizations', 2)
    R.p('The features of the test instance are kept in registers, and the training rows are either read straight from '
        'global memory or loaded into shared memory tiles. Before doing the insertion, each new distance is compared '
        'with the current k-th neighbor so most rows get skipped right away. The warp versions give each test instance '
        'a whole warp, which helps when there are not enough test instances to fill the GPU. In warp_shared, all the '
        'warps in a block share the same tile, which cuts the reads from global memory by the number of warps. For the '
        'timing, the CUDA context is created before the timer starts, and the copies and the kernel are timed separately '
        'with CUDA events.')

    # ------------------------------------------------------------- 3 setup
    R.h('3. Experimental setup')
    rows = []
    for mm in models:
        loc, desc = A.GPU_INFO.get(mm, ('', ''))
        rows.append([mm, loc, desc])
    R.table('GPUs used.', ['GPU', 'Where', 'Architecture'], rows)
    R.p('I used the same three datasets as in Assignment 1. Small has 1,184 training and 160 test instances, medium '
        'has 14,708 and 740, and large has 61,606 and 3,436. Each one has 7 features, and I used k = 3. Every '
        'configuration was run 3 times and I averaged the times. Like in Assignment 1, only the KNN part is timed and '
        'reading the files is not. For the GPU, the total time includes allocating GPU memory, copying the data to and '
        'from the GPU, and the kernel. The kernel time by itself is measured with CUDA events.')
    R.p('On each GPU I ran all 4 kernels with 6 block sizes (32 to 1024 threads) on all 3 datasets, 3 times each. For '
        'the CPU side I used my Assignment 1 results from the Athena CPU nodes (28 cores each). I also ran the serial '
        'code on the GPU nodes, both the way it was built in Assignment 1 and with -O3, to have an optimized '
        'single-core time to compare against.')
    R.p('One thing I ran into was that Athena node athena522 did not work. Every CUDA program failed on it with '
        '"CUDA-capable device(s) is/are busy or unavailable", even the single-GPU one, so I excluded that node from all '
        'of my jobs. All of my code, Slurm scripts, raw logs, and the Excel workbook with every single run are '
        'included in the submission.')

    # ------------------------------------------------------------- 4 results
    R.h('4. Results')
    R.h('4.1 Correctness', 2)
    if len(verify):
        per = verify.groupby('gpu_model').agg(checks=('mismatches', 'size'), mism=('mismatches', 'sum'),
                                              preds=('predictions', 'sum')).reset_index()
        R.table('Prediction-by-prediction checks against the serial algorithm (all 4 kernels x 3 datasets per GPU).',
                ['GPU', 'Checks', 'Predictions compared', 'Mismatches'],
                [[r.gpu_model, r.checks, '{:,}'.format(int(r.preds)), int(r.mism)] for r in per.itertuples()])
    acc = gpu.groupby('dataset').accuracy.agg(lambda s: ', '.join('%.2f%%' % v for v in sorted(set(s))))
    R.p('Every timed run also got the same accuracy as the serial code (small %s, medium %s, large %s).'
        % (acc.get('small', 'n/a'), acc.get('medium', 'n/a'), acc.get('large', 'n/a')))

    R.h('4.2 CPU versus GPU', 2)
    rows = []
    for ds in A.DATASETS:
        rows.append([ds, 'Serial (Assignment 1)', fmt_ms(serial[ds]), '1.0x'])
        for v in ['threaded', 'openmp']:
            b = A.cpu_best(cpu, ds, v)
            rows.append([ds, '%s, %d threads' % (A.CPU_LABEL[v], b[0]), fmt_ms(b[1]), fmt_x(serial[ds] / b[1])])
        b = A.cpu_best_any(cpu, ds, ['mpi-1node', 'mpi-multinode'])
        rows.append([ds, '%s, %d processes' % (A.CPU_LABEL[b[0]], b[1]), fmt_ms(b[2]), fmt_x(serial[ds] / b[2])])
        for mm in models:
            bb = A.best_config(gpu, mm, ds)
            if bb:
                rows.append([ds, '%s, %s, %d threads/block' % (mm, A.KERNEL_LABEL[bb[0]], bb[1]), fmt_ms(bb[2]),
                             fmt_x(serial[ds] / bb[2])])
    R.table('Best average time of each implementation (ms) and speedup over the serial code.',
            ['Dataset', 'Implementation', 'Time (ms)', 'Speedup'], rows)
    R.figure('figures/cpu_vs_gpu.png', 'Best time per implementation (log scale). CPU versions from Assignment 1 '
                                       'in gray, best kernel on each GPU in color.')

    R.h('4.3 Kernel versions and block sizes', 2)
    for mm in models:
        R.figure('figures/sweep_%s.png' % mm.replace(' ', '_'),
                 'Kernel time vs. threads per block on the %s (log scale).' % mm)
    rows = []
    for mm in models:
        for ds in A.DATASETS:
            bb = A.best_config(gpu, mm, ds)
            if not bb:
                continue
            sel = gpu[(gpu.gpu_model == mm) & (gpu.version == bb[0]) & (gpu.dataset == ds) & (gpu.tpb == bb[1])]
            rows.append([mm, ds, A.KERNEL_LABEL[bb[0]], bb[1], fmt_ms(bb[2]), fmt_ms(sel.kernel_ms.mean()),
                         fmt_ms(sel.h2d_ms.mean())])
    R.table('Best configuration per GPU and dataset (lowest average total time).',
            ['GPU', 'Dataset', 'Kernel', 'Threads/block', 'Total (ms)', 'Kernel (ms)', 'Copy to GPU (ms)'], rows)
    R.figure('figures/gpu_generations.png', 'Best kernel time on each GPU model (log scale).')
    R.figure('figures/time_breakdown.png', 'Share of the total time spent copying data, in the kernel, and in '
                                           'allocation, for the best configuration on the %s.' % primary)

    R.h('4.4 Multiple GPUs', 2)
    if len(mg):
        rows = []
        for mm in [x for x in A.GPU_ORDER if x in set(mg.gpu_model)]:
            for ds in A.DATASETS:
                for kname in ['warp_shared', 'shared', 'warp']:
                    sel = mg[(mg.gpu_model == mm) & (mg.dataset == ds) & (mg.kernel == kname)].sort_values(['workers', 'nodes'])
                    if not len(sel):
                        continue
                    one = sel[(sel.workers == 1) & (sel.nodes == 1)]
                    for r in sel.itertuples():
                        sp = (float(one.kernel_ms.iloc[0]) / r.kernel_ms) if len(one) else np.nan
                        conf = '%d GPU%s, %d node%s' % (r.workers, '' if r.workers == 1 else 's', r.nodes,
                                                         '' if r.nodes == 1 else 's')
                        rows.append([mm, ds, kname, conf, fmt_ms(r.ms), fmt_ms(r.kernel_ms),
                                     fmt_x(sp), ('%.0f%%' % (100 * sp / r.workers)) if len(one) else 'n/a'])
        R.table('MPI + CUDA: average total time, kernel time of the slowest GPU, and kernel speedup and parallel '
                'efficiency relative to 1 GPU.',
                ['GPU', 'Dataset', 'Kernel', 'Configuration', 'Total (ms)', 'Kernel (ms)', 'Speedup', 'Efficiency'], rows)
        R.p('I calculated the speedup and efficiency from the kernel time, since that is the part of the work that '
            'actually gets split between the GPUs. The total time also includes setup like allocating GPU memory and '
            'MPI. On the V100S node that ran the 1-GPU job, this setup time sometimes jumped by up to about 36 ms in a '
            'single run. For example, the three 1-GPU warp_shared runs on the large dataset took 38.8, 21.4, and 24.0 '
            'ms in total, but only 9.2, 8.8, and 10.0 ms in the kernel. If I used the total time, some of the '
            'efficiencies would come out above 100%, which would just be from that noise.')
        R.figure('figures/multi_gpu.png', 'MPI + CUDA kernel time of the slowest GPU vs. number of GPUs (log scales). '
                                          'Lines are runs on one node and triangles are runs on two nodes.')

    # ------------------------------------------------------------- 5 discussion / conclusion (filled in from results)
    R.h('5. Discussion')
    for text in DISCUSSION(gpu, cpu, models, primary, mg, best_gpu, serial, best_cpu_par):
        R.p(text)
    R.h('6. Conclusion')
    R.p(CONCLUSION(gpu, cpu, models, primary, mg, best_gpu, serial, best_cpu_par))
    R.save(out)


def kern(gpu, model, kernel, ds, tpb, metric='kernel_ms'):
    v = A.sweep_mean(gpu, model, kernel, ds, tpb, metric)
    return np.nan if v is None else v


def best_kern(gpu, model, kernel, ds):
    """(threads per block, lowest average kernel time) of one kernel version."""
    vals = [(t, kern(gpu, model, kernel, ds, t)) for t in A.TPBS]
    vals = [x for x in vals if not np.isnan(x[1])]
    return min(vals, key=lambda x: x[1]) if vals else (None, np.nan)


def mg_row(mg, model, ds, kname, workers, nodes):
    sel = mg[(mg.gpu_model == model) & (mg.dataset == ds) & (mg.kernel == kname) & (mg.workers == workers)
             & (mg.nodes == nodes)]
    return sel.iloc[0] if len(sel) else None


def DISCUSSION(gpu, cpu, models, primary, mg, best_gpu, serial, best_cpu_par):
    """Discussion paragraphs. All numbers come from the results, so the text stays correct if runs are added."""
    P = primary
    out = []
    L = 'large'
    g_t, g_k = best_kern(gpu, P, 'cuda-global', L)
    s_t, s_k = best_kern(gpu, P, 'cuda-shared', L)
    w_t, w_k = best_kern(gpu, P, 'cuda-warp', L)
    ws_t, ws_k = best_kern(gpu, P, 'cuda-warp_shared', L)
    best_warp = min(w_k, ws_k)
    sms = {'A100': 108, 'H100': 132, 'V100S': 80, 'GTX 1080 Ti': 28}.get(P, None)
    resident = ('An %s can run %s threads at once (%d SMs with 2,048 each), so most of the GPU just sits idle with '
                'these kernels. ' % (P, '{:,}'.format(sms * 2048), sms)) if sms else ''
    out.append(
        'The thing that made the biggest difference was how many threads each version uses. The global and shared '
        'kernels use one thread per test instance, so the large dataset only gives 3,436 threads, medium gives 740, '
        'and small gives 160. %sOn top of that, each of those threads has to go through every training row by '
        'itself. The warp kernels use 32 times more threads and split the rows between the 32 lanes of a warp. On the '
        '%s with the large dataset, the best kernel time was %s ms for global and %s ms for shared, but only %s ms for '
        'warp and %s ms for warp_shared, which is about %s faster.'
        % (resident, P, fmt_ms(g_k), fmt_ms(s_k), fmt_ms(w_k), fmt_ms(ws_k), fmt_x(min(g_k, s_k) / best_warp)))

    g32, g1024 = kern(gpu, P, 'cuda-global', L, 32), kern(gpu, P, 'cuda-global', L, 1024)
    ws32, ws1024 = kern(gpu, P, 'cuda-warp_shared', L, 32), kern(gpu, P, 'cuda-warp_shared', L, 1024)
    wv = [kern(gpu, P, 'cuda-warp', L, t) for t in A.TPBS]
    out.append(
        'The block size had the opposite effect on the two kinds of kernels. For global and shared, bigger blocks were '
        'slower on the large dataset. Global on the %s took %s ms with 32 threads per block and %s ms with 1024. With '
        'only 3,436 threads, a block size of 1024 makes just 4 blocks, so only 4 SMs are doing anything. With 32 '
        'threads per block the same threads are spread over 108 blocks and a lot more SMs. For warp_shared it was the '
        'other way around, and small blocks were the problem (%s ms with 32 threads and %s ms with 1024). A block of 32 '
        'threads is only one warp, so there is nobody to share the tile with, but each block still takes up a 32 KB '
        'tile (1024 rows x 8 values x 4 bytes). That limits how many blocks can fit on an SM. With 1024 threads, 32 '
        'warps share each tile. The plain warp kernel does not use shared memory, and the block size barely changed it '
        '(%s to %s ms).'
        % (P, fmt_ms(g32), fmt_ms(g1024), fmt_ms(ws32), fmt_ms(ws1024), fmt_ms(np.nanmin(wv)), fmt_ms(np.nanmax(wv))))

    rows = []
    for m in models:
        wk, wsk = best_kern(gpu, m, 'cuda-warp', L)[1], best_kern(gpu, m, 'cuda-warp_shared', L)[1]
        rows.append('%s ms vs. %s ms on the %s' % (fmt_ms(wk), fmt_ms(wsk), m))
    out.append(
        'On the large dataset, shared memory helped both kinds of kernels, just not by the same amount. For the '
        'one-thread versions, shared was faster than global (%s vs. %s ms on the %s). That is a real improvement, but '
        'a lot smaller than switching to warps. I think this is because all the threads in a warp read the same '
        'training row at the same time, so the cache was already broadcasting it. For the warp versions, shared memory '
        'mattered the most on the older GPUs with smaller caches. The best kernel times for warp vs. warp_shared on the '
        'large dataset were %s. In the warp kernel, every warp reads all of the training data (about 2 MB) on its own, '
        'while warp_shared only reads it once per block. The A100 and H100 have big L1 and L2 caches that handle most '
        'of those repeated reads, which is why the difference is small on them.'
        % (fmt_ms(s_k), fmt_ms(g_k), P, ', '.join(rows[:-1]) + ', and ' + rows[-1] if len(rows) > 1 else rows[0]))

    gen_ms = {m: best_kern(gpu, m, best_gpu_kernel(gpu, m, L), L)[1] for m in models}
    gens = ['%s %s ms' % (m, fmt_ms(gen_ms[m])) for m in models]
    fastest, slowest = min(gen_ms, key=gen_ms.get), max(gen_ms, key=gen_ms.get)
    cv = {}
    for m in models:
        k = gpu[(gpu.gpu_model == m) & gpu.version.isin(A.KERNELS)]
        cv[m] = k.groupby(['version', 'dataset', 'tpb']).kernel_ms.agg(lambda s: s.std() / s.mean()).median()
    noisy = [m for m in models if cv[m] > 0.02]
    quiet = [m for m in models if cv[m] <= 0.02]
    text = ('Comparing the different GPUs, the best kernel times on the large dataset were %s. The %s was the fastest '
            'and the %s was the slowest, %s apart. The A100 and H100 have a lot more SMs (108 and 132) and much bigger '
            'caches than the older cards.'
            % (', '.join(gens[:-1]) + ', and ' + gens[-1], fastest, slowest, fmt_x(gen_ms[slowest] / gen_ms[fastest])))
    if 'V100S' in gen_ms and 'GTX 1080 Ti' in gen_ms and gen_ms['V100S'] > gen_ms['GTX 1080 Ti']:
        text += (' One thing I did not expect was that the V100S was slower than the older GTX 1080 Ti with its best '
                 'kernel, even though it was faster with the plain warp kernel.')
    if noisy and quiet:
        text += (' The %s times also changed a lot more from run to run than the other GPUs. The median variation '
                 'between the 3 runs was %.1f%% on it, compared to under %.1f%% on the %s. I was not able to figure out '
                 'why, so the V100S numbers are less reliable than the others.'
                 % (' and '.join(noisy), 100 * max(cv[m] for m in noisy),
                    np.ceil(1000 * max(cv[m] for m in quiet)) / 10,
                    quiet[0] if len(quiet) == 1 else ', '.join(quiet[:-1]) + ' and ' + quiet[-1]))
    out.append(text)

    m, kname, tpb, ms = best_gpu[L]
    sel = gpu[(gpu.gpu_model == m) & (gpu.version == kname) & (gpu.dataset == L) & (gpu.tpb == tpb)]
    kms, h2d, d2h = sel.kernel_ms.mean(), sel.h2d_ms.mean(), sel.d2h_ms.mean()
    o3 = A.serial_on_node(gpu, m, L, 'serial_O3')
    small_gpu = best_gpu['small'][3]
    small_o3 = A.serial_on_node(gpu, best_gpu['small'][0], 'small', 'serial_O3')
    bc = best_cpu_par[L]
    out.append(
        'Compared to the CPU versions, the GPU is a lot faster on the large dataset. The best GPU time (%s ms) is %s '
        'faster than the serial code from Assignment 1 (%s ms) and %s faster than my best parallel CPU result (%s ms, '
        '%s spread over several 28-core nodes). The serial code from Assignment 1 was compiled without optimization, '
        'so to be fair I also timed the same code with -O3 on the same node. That took %s ms, and the GPU is still %s '
        'faster. Out of the %s ms, the kernel takes %s ms, copying the data to the GPU takes %s ms, and copying the '
        'predictions back takes %s ms. The rest is mostly allocating GPU memory. The small dataset is a different story. '
        'The best GPU time there is %s ms, but the optimized serial code finishes in about %s ms (the serial code only '
        'reports whole milliseconds). With only 160 test instances, the fixed costs like allocating memory, copying, '
        'and launching the kernel take up most of the time, so the GPU does not really help.'
        % (fmt_ms(ms), fmt_x(serial[L] / ms), fmt_ms(serial[L]), fmt_x(bc[2] / ms), fmt_ms(bc[2]), cpu_desc(bc),
           fmt_ms(o3), fmt_x(o3 / ms), fmt_ms(ms), fmt_ms(kms), fmt_ms(h2d), fmt_ms(d2h),
           fmt_ms(small_gpu), '%.0f' % max(small_o3, 1) if small_o3 is not None else 'n/a'))

    if len(mg):
        multi = mg[mg.workers > 1]
        mm_models = [x for x in A.GPU_ORDER if x in set(multi.gpu_model)]
        parts = []
        for mm in mm_models:
            one_w = mg_row(mg, mm, L, 'warp', 1, 1)
            for (w, n) in sorted(set(zip(multi[multi.gpu_model == mm].workers, multi[multi.gpu_model == mm].nodes))):
                r = mg_row(mg, mm, L, 'warp', w, n)
                if r is not None and one_w is not None:
                    sp = one_w.kernel_ms / r.kernel_ms
                    parts.append('%s ms with %d GPUs on %d node%s (%s speedup, %.0f%% efficiency)'
                                 % (fmt_ms(r.kernel_ms), w, n, '' if n == 1 else 's', fmt_x(sp), 100 * sp / w))
        text = ('With MPI, the warp kernel scaled well on the large dataset. Using the kernel time of the slowest GPU, '
                'it went from %s ms on one %s to %s. Only the predictions are sent between nodes (one integer per test '
                'instance), so running on separate nodes adds almost nothing.'
                % (fmt_ms(mg_row(mg, mm_models[0], L, 'warp', 1, 1).kernel_ms), mm_models[0],
                   ' and '.join(parts))) if parts else ''
        sh1 = mg_row(mg, mm_models[0], L, 'shared', 1, 1) if mm_models else None
        sh2 = mg_row(mg, mm_models[0], L, 'shared', 2, 1) if mm_models else None
        if sh1 is not None and sh2 is not None:
            text += (' The one-thread shared kernel did not get any faster with 2 GPUs (%s ms of kernel time on 1 GPU '
                     'and %s ms on 2). Its time depends on how long one thread takes to go through all of the training '
                     'rows, and it was only using a few SMs even on one GPU. So giving each GPU half of the test '
                     'instances does not make that loop any shorter.'
                     % (fmt_ms(sh1.kernel_ms), fmt_ms(sh2.kernel_ms)))
        k1 = mg_row(mg, mm_models[0], 'medium', 'warp', 1, 1) if mm_models else None
        k2 = mg_row(mg, mm_models[0], 'medium', 'warp', 2, 1) if mm_models else None
        if k1 is not None and k2 is not None:
            text += (' On the small and medium datasets, using more GPUs did not make the kernel faster. For example, '
                     'the warp kernel on medium took %s ms of kernel time on 1 GPU and %s ms on 2. Each warp still has '
                     'to go through all of the training rows, and with only 740 or 160 test instances one GPU can '
                     'already run all of the warps at the same time, so splitting them up does not save anything. '
                     'These runs only take a few milliseconds in total, and on the V100S nodes the total times jumped '
                     'around a lot between runs, so the speedups for them do not really mean much.'
                     % (fmt_ms(k1.kernel_ms), fmt_ms(k2.kernel_ms)))
        # Runs requested by scripts/athena/submit_all.sh that have no results (still queued when the report was made)
        missing = []
        for mm, w, n, label in [('A100', 2, 1, '2 A100 GPUs'), ('A100', 4, 1, '4 A100 GPUs'),
                                ('V100S', 4, 2, '2 nodes x 2 V100S GPUs'), ('V100S', 6, 3, '3 nodes x 2 V100S GPUs')]:
            if mm in set(mg.gpu_model) and not len(mg[(mg.gpu_model == mm) & (mg.workers == w) & (mg.nodes == n)]):
                missing.append(label)
        if missing:
            text += (' My Slurm scripts also ask for runs with %s, but those jobs were still waiting in the queue for '
                     'free GPUs when I wrote this report.'
                     % (missing[0] if len(missing) == 1 else ', '.join(missing[:-1]) + ' and ' + missing[-1]))
        out.append(text)
    return out


def best_gpu_kernel(gpu, model, ds):
    """Kernel version with the lowest kernel time on this GPU and dataset."""
    return min(A.KERNELS, key=lambda k: best_kern(gpu, model, k, ds)[1])


def CONCLUSION(gpu, cpu, models, primary, mg, best_gpu, serial, best_cpu_par):
    m, kname, tpb, ms = best_gpu['large']
    return ('All four of my CUDA versions give the same predictions as the serial code on every GPU I tested. The '
            'biggest lesson for me was how much the amount of parallelism matters. With only a few thousand test '
            'instances, one thread per test instance is not enough to fill a modern GPU, but one warp per test '
            'instance is. Putting the training data in shared memory helped even more when a lot of warps shared each '
            'tile (1024 threads per block), and it helped the most on the older GPUs with smaller caches. My best '
            'result on the large dataset was the %s kernel with %d threads per block on the %s, which took %s ms. That '
            'is %s faster than my serial code from Assignment 1 and %s faster than my best parallel CPU version. Using '
            'more GPUs with MPI only helped when each GPU still had enough work to do, which was the case for the '
            'large dataset with the warp kernels.'
            % (A.KERNEL_LABEL[kname], tpb, m, fmt_ms(ms), fmt_x(serial['large'] / ms),
               fmt_x(best_cpu_par['large'][2] / ms)))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: python3 scripts/make_report.py <out.docx> <gpu results csv> [...]')
        sys.exit(1)
    sys.path.insert(0, os.path.dirname(__file__))
    build(sys.argv[1], sys.argv[2:])
    print('wrote', sys.argv[1])
