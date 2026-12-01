# Builds the Excel report (KNN_CUDA_Report.xlsx) from the parsed results.
#
# Every derived number (averages, best configurations, speedups, efficiencies) is an Excel
# formula over the raw data sheets, so the workbook recalculates if the data change. Each
# formula is written together with its value (computed independently here with pandas), so
# the numbers also display in viewers that do not recalculate; scripts/verify_excel.py
# re-evaluates every formula and checks it against that value.
#
# Usage: python3 scripts/make_excel.py <out.xlsx> <gpu results csv> [<more gpu csvs> ...]
import os
import sys
import numpy as np
import xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell as cell, xl_col_to_name as colname
import analysis_data as A

GPU_SHEET, CPU_SHEET = 'GPU Data', 'CPU A1 Data'


def q(sheet):
    """Sheet name as used in a formula: quoted unless it is a plain identifier (Excel needs quotes for
    names with spaces or punctuation such as 'Multi-GPU')."""
    return sheet if sheet.replace('_', '').isalnum() else "'%s'" % sheet


class Book:
    def __init__(self, path):
        self.wb = xlsxwriter.Workbook(path, {'default_format_properties': {'font_name': 'Arial', 'font_size': 10}})
        f = self.wb.add_format
        self.f = {
            'title': f({'bold': True, 'font_size': 14, 'font_name': 'Arial'}),
            'sub': f({'italic': True, 'font_color': '#555555', 'font_name': 'Arial'}),
            'h': f({'bold': True, 'bg_color': '#DDEBF7', 'border': 1, 'font_name': 'Arial', 'text_wrap': True,
                    'valign': 'top'}),
            'sec': f({'bold': True, 'font_size': 11, 'font_name': 'Arial'}),
            'txt': f({'border': 1, 'font_name': 'Arial'}),
            'wrap': f({'text_wrap': True, 'valign': 'top', 'font_name': 'Arial'}),
            'ms': f({'num_format': '#,##0.000', 'border': 1, 'font_name': 'Arial'}),
            'ms2': f({'num_format': '#,##0.00', 'border': 1, 'font_name': 'Arial'}),
            'x': f({'num_format': '#,##0.0"x"', 'border': 1, 'font_name': 'Arial'}),
            'pct': f({'num_format': '0.0%', 'border': 1, 'font_name': 'Arial'}),
            'acc': f({'num_format': '0.00', 'border': 1, 'font_name': 'Arial'}),
            'int': f({'num_format': '0', 'border': 1, 'font_name': 'Arial'}),
            'best': f({'num_format': '#,##0.000', 'border': 1, 'bold': True, 'bg_color': '#E2EFDA',
                       'font_name': 'Arial'}),
            'note': f({'italic': True, 'font_color': '#555555', 'text_wrap': True, 'valign': 'top',
                       'font_name': 'Arial'}),
        }

    def formula(self, ws, r, c, formula, value, fmt):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            raise ValueError('no value for formula %s at %s!%s' % (formula, ws.name, cell(r, c)))
        ws.write_formula(r, c, formula, self.f[fmt], value)


def build(out, gpu_csvs, cpu_csv='results_cpu_assignment1.csv'):
    gpu, cpu, verify = A.load(gpu_csvs, cpu_csv)
    gpu = gpu.sort_values(['machine', 'gpu_model', 'version', 'dataset', 'nodes', 'workers', 'tpb', 'rep'])
    gpu = gpu.reset_index(drop=True)
    cuda_models = A.cuda_models(gpu)
    primary = A.primary_model(gpu)
    B = Book(out)
    wb, F = B.wb, B.f

    # sheets in display order
    ws_sum = wb.add_worksheet('Summary')
    ws_meth = wb.add_worksheet('Methodology')
    ws_cvg = wb.add_worksheet('CPU vs GPU')
    ws_sw = wb.add_worksheet('Kernel Sweep')
    ws_best = wb.add_worksheet('Best Config')
    ws_mg = wb.add_worksheet('Multi-GPU')
    ws_cor = wb.add_worksheet('Correctness')
    ws_cpus = wb.add_worksheet('CPU A1 Summary')
    ws_fig = wb.add_worksheet('Figures')
    ws_gd = wb.add_worksheet(GPU_SHEET)
    ws_cd = wb.add_worksheet(CPU_SHEET)

    # ------------------------------------------------------------------ raw data sheets
    gcols = [('machine', 'Machine'), ('gpu_model', 'GPU (node)'), ('version', 'Version'), ('dataset', 'Dataset'),
             ('workers', 'Workers (threads/block for cuda-*, GPUs for mpi-cuda-*)'), ('nodes', 'Nodes'),
             ('tpb', 'Threads per block'), ('rep', 'Repetition'), ('ms', 'Total time (ms)'),
             ('kernel_ms', 'Kernel time (ms)'), ('h2d_ms', 'Copy to GPU (ms)'), ('d2h_ms', 'Copy back (ms)'),
             ('accuracy', 'Accuracy (%)'), ('node', 'Node')]
    ng = len(gpu)
    for j, (_, h) in enumerate(gcols):
        ws_gd.write(0, j, h, F['h'])
    for i, row in enumerate(gpu.itertuples(index=False)):
        rec = row._asdict()
        for j, (k, _) in enumerate(gcols):
            v = rec[k]
            if v is None or (isinstance(v, float) and np.isnan(v)) or v == '':
                continue
            if k in ('workers', 'nodes', 'tpb', 'rep'):
                ws_gd.write_number(i + 1, j, int(v))
            elif isinstance(v, (int, float, np.integer, np.floating)):
                ws_gd.write_number(i + 1, j, float(v))
            else:
                ws_gd.write_string(i + 1, j, str(v))
    ws_gd.set_column(0, 0, 9); ws_gd.set_column(1, 1, 12); ws_gd.set_column(2, 2, 20)
    ws_gd.set_column(3, 13, 12); ws_gd.freeze_panes(1, 0)
    ws_gd.autofilter(0, 0, ng, len(gcols) - 1)
    GC = {k: colname(j) for j, (k, _) in enumerate(gcols)}

    def grng(k):
        return "%s!$%s$2:$%s$%d" % (q(GPU_SHEET), GC[k], GC[k], ng + 1)

    ccols = [('version', 'Version'), ('dataset', 'Dataset'), ('workers', 'Workers'), ('rep', 'Repetition'),
             ('ms', 'Time (ms)'), ('accuracy', 'Accuracy (%)')]
    nc = len(cpu)
    for j, (_, h) in enumerate(ccols):
        ws_cd.write(0, j, h, F['h'])
    for i, row in enumerate(cpu.itertuples(index=False)):
        rec = row._asdict()
        for j, (k, _) in enumerate(ccols):
            v = rec[k]
            if isinstance(v, str):
                ws_cd.write_string(i + 1, j, v)
            else:
                ws_cd.write_number(i + 1, j, float(v))
    ws_cd.set_column(0, 5, 14); ws_cd.freeze_panes(1, 0)
    CC = {k: colname(j) for j, (k, _) in enumerate(ccols)}

    def crng(k):
        return "%s!$%s$2:$%s$%d" % (q(CPU_SHEET), CC[k], CC[k], nc + 1)

    def gavg(metric, **crit):
        """AVERAGEIFS formula over GPU Data and its pandas value. crit values: str, number, or ('ref', cell)."""
        parts, sel = [], gpu
        for k, v in crit.items():
            if isinstance(v, tuple):
                parts.append('%s,%s' % (grng(k), v[1]))
                v = v[2]
            elif isinstance(v, str):
                parts.append('%s,"%s"' % (grng(k), v))
            else:
                parts.append('%s,%s' % (grng(k), v))
            sel = sel[sel[k] == v]
        return '=AVERAGEIFS(%s,%s)' % (grng(metric), ','.join(parts)), sel[metric].mean()

    # ------------------------------------------------------------------ CPU A1 Summary
    ws = ws_cpus
    ws.write(0, 0, 'Assignment 1 CPU results on Athena CPU nodes (average of 3 runs), used as the CPU baselines', F['title'])
    ws.set_column(0, 0, 12); ws.set_column(1, 5, 15)
    cpu_best_cell, cpu_bestw_cell = {}, {}
    r = 2
    for ds in A.DATASETS:
        ws.write(r, 0, '%s dataset: average time (ms)' % ds, F['sec']); r += 1
        hdr = r
        ws.write(r, 0, 'Workers', F['h'])
        for j, v in enumerate(A.CPU_VERSIONS):
            ws.write(r, j + 1, A.CPU_LABEL[v], F['h'])
        workers = sorted(cpu[cpu.dataset == ds].workers.unique())
        first = r + 1
        for i, w in enumerate(workers):
            rr = first + i
            ws.write_number(rr, 0, int(w), F['int'])
            for j, v in enumerate(A.CPU_VERSIONS):
                sel = cpu[(cpu.dataset == ds) & (cpu.version == v) & (cpu.workers == w)]
                if not len(sel):
                    ws.write_blank(rr, j + 1, None, F['txt'])
                    continue
                fml = '=AVERAGEIFS(%s,%s,"%s",%s,"%s",%s,%s)' % (crng('ms'), crng('version'), v, crng('dataset'), ds,
                                                                 crng('workers'), cell(rr, 0, True, True))
                B.formula(ws, rr, j + 1, fml, sel.ms.mean(), 'ms2')
        last = first + len(workers) - 1
        rb, rw = last + 1, last + 2
        ws.write(rb, 0, 'Best (ms)', F['h']); ws.write(rw, 0, 'Best workers', F['h'])
        for j, v in enumerate(A.CPU_VERSIONS):
            col = j + 1
            colr = '%s:%s' % (cell(first, col), cell(last, col))
            b = A.cpu_best(cpu, ds, v)
            if not b:
                continue
            B.formula(ws, rb, col, '=MIN(%s)' % colr, b[1], 'best')
            wr = '%s:%s' % (cell(first, 0, True, True), cell(last, 0, True, True))
            B.formula(ws, rw, col, '=INDEX(%s,MATCH(%s,%s,0))' % (wr, cell(rb, col), colr), b[0], 'int')
            cpu_best_cell[(ds, v)] = "%s!%s" % (q(ws.name), cell(rb, col, True, True))
            cpu_bestw_cell[(ds, v)] = "%s!%s" % (q(ws.name), cell(rw, col, True, True))
        r = rw + 2

    # ------------------------------------------------------------------ Kernel Sweep
    ws = ws_sw
    ws.write(0, 0, 'Kernel sweep: average over 3 runs for each kernel version and threads per block', F['title'])
    ws.write(1, 0, 'Total time = full KNN call (memory allocation, copies to and from the GPU, kernel). '
                   'Kernel time = CUDA-event timing of the kernel alone. Best value per row highlighted by the '
                   'Best column.', F['sub'])
    ws.set_column(0, 0, 16); ws.set_column(1, 6, 11); ws.set_column(7, 8, 13)
    total_cell, kern_cell, block_rng = {}, {}, {}
    r = 3
    for m in cuda_models:
        for ds in A.DATASETS:
            kernels = [k for k in A.KERNELS if ((gpu.gpu_model == m) & (gpu.version == k) & (gpu.dataset == ds)).any()]
            if not kernels:
                continue
            for metric, label in [('ms', 'total time'), ('kernel_ms', 'kernel time')]:
                ws.write(r, 0, '%s: %s dataset, average %s (ms)' % (m, ds, label), F['sec']); r += 1
                hdr = r
                ws.write(r, 0, 'Kernel', F['h'])
                for j, t in enumerate(A.TPBS):
                    ws.write_number(r, j + 1, t, F['h'])
                ws.write(r, 7, 'Best (ms)', F['h']); ws.write(r, 8, 'Best threads/block', F['h'])
                first = r + 1
                for i, k in enumerate(kernels):
                    rr = first + i
                    ws.write(rr, 0, A.KERNEL_LABEL[k], F['txt'])
                    for j, t in enumerate(A.TPBS):
                        fml, val = gavg(metric, gpu_model=m, version=k, dataset=ds,
                                        tpb=('ref', cell(hdr, j + 1, True, True), t))
                        B.formula(ws, rr, j + 1, fml, val, 'ms')
                        key = (m, ds, k, t)
                        (total_cell if metric == 'ms' else kern_cell)[key] = "%s!%s" % (q(ws.name), cell(rr, j + 1, True, True))
                    rowr = '%s:%s' % (cell(rr, 1), cell(rr, 6))
                    vals = [A.sweep_mean(gpu, m, k, ds, t, metric) for t in A.TPBS]
                    B.formula(ws, rr, 7, '=MIN(%s)' % rowr, min(vals), 'best')
                    hr = '%s:%s' % (cell(hdr, 1, True, True), cell(hdr, 6, True, True))
                    B.formula(ws, rr, 8, '=INDEX(%s,MATCH(%s,%s,0))' % (hr, cell(rr, 7), rowr),
                              A.TPBS[int(np.argmin(vals))], 'int')
                if metric == 'ms':
                    block_rng[(m, ds)] = "%s!%s:%s" % (q(ws.name), cell(first, 1, True, True),
                                                       cell(first + len(kernels) - 1, 6, True, True))
                r = first + len(kernels) + 1

    # ------------------------------------------------------------------ Best Config
    ws = ws_best
    ws.write(0, 0, 'Best single-GPU configuration per GPU and dataset (lowest average total time in the Kernel Sweep)',
             F['title'])
    heads = ['GPU', 'Dataset', 'Best kernel', 'Threads per block', 'Avg total (ms)', 'Lowest total in sweep (check)',
             'Avg kernel (ms)', 'Copy to GPU (ms)', 'Copy back (ms)', 'Serial -O0 on this node (ms)',
             'Speedup vs serial -O0', 'Serial -O3 on this node (ms)', 'Speedup vs serial -O3']
    for j, h in enumerate(heads):
        ws.write(2, j, h, F['h'])
    ws.set_column(0, 1, 12); ws.set_column(2, 2, 13); ws.set_column(3, 12, 14); ws.set_row(2, 42)
    best_total_cell, best_label = {}, {}
    r = 3
    for m in cuda_models:
        for ds in A.DATASETS:
            b = A.best_config(gpu, m, ds)
            if not b:
                continue
            k, t, ms = b
            ws.write(r, 0, m, F['txt']); ws.write(r, 1, ds, F['txt'])
            ws.write(r, 2, A.KERNEL_LABEL[k], F['txt']); ws.write_number(r, 3, t, F['int'])
            B.formula(ws, r, 4, '=' + total_cell[(m, ds, k, t)], ms, 'best')
            B.formula(ws, r, 5, '=MIN(%s)' % block_rng[(m, ds)], ms, 'ms')
            B.formula(ws, r, 6, '=' + kern_cell[(m, ds, k, t)], A.sweep_mean(gpu, m, k, ds, t, 'kernel_ms'), 'ms')
            for c, metric in [(7, 'h2d_ms'), (8, 'd2h_ms')]:
                fml, val = gavg(metric, gpu_model=m, version=k, dataset=ds, tpb=t)
                B.formula(ws, r, c, fml, val, 'ms')
            for c, sv in [(9, 'serial'), (11, 'serial_O3')]:
                if ((gpu.gpu_model == m) & (gpu.version == sv) & (gpu.dataset == ds)).any():
                    fml, val = gavg('ms', gpu_model=m, version=sv, dataset=ds)
                    B.formula(ws, r, c, fml, val, 'ms2')
                    # serial.cpp reports whole milliseconds: 0 means "under 1 ms", no speedup can be computed
                    B.formula(ws, r, c + 1, '=IF(%s=0,"n/a",%s/%s)' % (cell(r, c), cell(r, c), cell(r, 4)),
                              'n/a' if val == 0 else val / ms, 'x')
            best_total_cell[(m, ds)] = "%s!%s" % (q(ws.name), cell(r, 4, True, True))
            best_label[(m, ds)] = ("%s!%s" % (q(ws.name), cell(r, 2, True, True)),
                                   "%s!%s" % (q(ws.name), cell(r, 3, True, True)), '%s, %d threads/block' % (A.KERNEL_LABEL[k], t))
            r += 1
    ws.write(r + 1, 0, 'The best kernel and block size are selected as the lowest value in the Kernel Sweep total-time '
                       'table; the "check" column recomputes that minimum directly. serial.cpp reports whole '
                       'milliseconds, so a serial time of 0 means under 1 ms (speedup shown as n/a).', F['note'])

    # ------------------------------------------------------------------ Multi-GPU
    ws = ws_mg
    mg = A.multi_gpu(gpu)
    ws.write(0, 0, 'Multi-GPU (MPI + CUDA, one MPI rank per GPU): average total time over 3 runs', F['title'])
    ws.write(1, 0, 'Speedup and efficiency compare the kernel time (slowest GPU) with the same kernel on 1 GPU of the same '
                   'model. Total times also include setup outside the GPU work, which on the V100S nodes sometimes jumped '
                   'by up to about 36 ms in single runs, so they are not used for speedups.', F['sub'])
    ws.set_column(0, 3, 11); ws.set_column(4, 7, 14)
    mg_rng = {}
    r = 3
    for m in [x for x in A.GPU_ORDER if x in set(mg.gpu_model)] if len(mg) else []:
        for ds in A.DATASETS:
            for kname in ['warp_shared', 'shared', 'warp']:
                sel = mg[(mg.gpu_model == m) & (mg.dataset == ds) & (mg.kernel == kname)].sort_values(['workers', 'nodes'])
                if not len(sel):
                    continue
                tpb = int(sel.tpb.iloc[0])
                ws.write(r, 0, '%s: %s dataset, %s kernel, %d threads per block' % (m, ds, kname, tpb), F['sec']); r += 1
                for j, h in enumerate(['GPUs', 'Nodes', 'GPUs per node', 'Avg total (ms)', 'Avg kernel (ms)',
                                       'Kernel speedup vs 1 GPU', 'Parallel efficiency']):
                    ws.write(r, j, h, F['h'])
                first = r + 1
                one = sel[(sel.workers == 1) & (sel.nodes == 1)]
                one_row = None
                for i, row in enumerate(sel.itertuples(index=False)):
                    rr = first + i
                    ws.write_number(rr, 0, int(row.workers), F['int'])
                    ws.write_number(rr, 1, int(row.nodes), F['int'])
                    B.formula(ws, rr, 2, '=%s/%s' % (cell(rr, 0), cell(rr, 1)), row.workers / row.nodes, 'int')
                    crit = dict(gpu_model=m, version='mpi-cuda-' + kname, dataset=ds,
                                workers=('ref', cell(rr, 0, True, True), row.workers),
                                nodes=('ref', cell(rr, 1, True, True), row.nodes))
                    fml, val = gavg('ms', **crit)
                    B.formula(ws, rr, 3, fml, val, 'ms')
                    fml, valk = gavg('kernel_ms', **crit)
                    B.formula(ws, rr, 4, fml, valk, 'ms')
                    if row.workers == 1 and row.nodes == 1:
                        one_row = rr
                if one_row is not None:
                    base = float(one.kernel_ms.iloc[0])
                    for i, row in enumerate(sel.itertuples(index=False)):
                        rr = first + i
                        sp = base / row.kernel_ms
                        B.formula(ws, rr, 5, '=%s/%s' % (cell(one_row, 4, True, True), cell(rr, 4)), sp, 'x')
                        B.formula(ws, rr, 6, '=%s/%s' % (cell(rr, 5), cell(rr, 0)), sp / row.workers, 'pct')
                mg_rng.setdefault((m, ds), []).append(
                    ("%s!%s:%s" % (q(ws.name), cell(first, 3, True, True), cell(first + len(sel) - 1, 3, True, True)), sel))
                r = first + len(sel) + 1

    # ------------------------------------------------------------------ CPU vs GPU
    ws = ws_cvg
    ws.write(0, 0, 'CPU implementations (Assignment 1) vs. GPU implementations: best average time per dataset',
             F['title'])
    ws.write(1, 0, 'Speedup = serial time (Assignment 1, Athena CPU node) / time of the implementation.', F['sub'])
    ws.set_column(0, 0, 44); ws.set_column(1, 1, 30); ws.set_column(2, 2, 34); ws.set_column(3, 4, 15)
    cvg = {}
    r = 3
    for ds in A.DATASETS:
        ws.write(r, 0, '%s dataset' % ds, F['sec']); r += 1
        for j, h in enumerate(['Implementation', 'Hardware', 'Configuration', 'Avg time (ms)', 'Speedup vs serial']):
            ws.write(r, j, h, F['h'])
        r += 1
        serial_row = r
        rows = {}
        # serial
        sb = A.cpu_best(cpu, ds, 'serial')
        ws.write(r, 0, 'Serial (Assignment 1)', F['txt']); ws.write(r, 1, 'Athena CPU node', F['txt'])
        ws.write(r, 2, '1 thread, g++ default optimization', F['txt'])
        B.formula(ws, r, 3, '=' + cpu_best_cell[(ds, 'serial')], sb[1], 'ms2')
        rows['serial'] = r; r += 1
        for v, label in [('threaded', 'Pthreads (Assignment 1), best'), ('openmp', 'OpenMP (Assignment 1), best')]:
            b = A.cpu_best(cpu, ds, v)
            ws.write(r, 0, label, F['txt']); ws.write(r, 1, 'Athena CPU node (28 cores)', F['txt'])
            B.formula(ws, r, 2, '=TEXT(%s,"0")&" threads"' % cpu_bestw_cell[(ds, v)], '%d threads' % b[0], 'txt')
            B.formula(ws, r, 3, '=' + cpu_best_cell[(ds, v)], b[1], 'ms2')
            rows[v] = r; r += 1
        b1, b2 = A.cpu_best(cpu, ds, 'mpi-1node'), A.cpu_best(cpu, ds, 'mpi-multinode')
        c1, c2 = cpu_best_cell[(ds, 'mpi-1node')], cpu_best_cell[(ds, 'mpi-multinode')]
        w1, w2 = cpu_bestw_cell[(ds, 'mpi-1node')], cpu_bestw_cell[(ds, 'mpi-multinode')]
        ws.write(r, 0, 'MPI (Assignment 1), best of 1-node and multi-node', F['txt'])
        ws.write(r, 1, 'Athena CPU nodes (28 cores each)', F['txt'])
        lab = ('%d processes, 1 node' % b1[0]) if b1[1] <= b2[1] else ('%d processes, multi-node' % b2[0])
        B.formula(ws, r, 2, '=IF(%s<=%s,TEXT(%s,"0")&" processes, 1 node",TEXT(%s,"0")&" processes, multi-node")'
                  % (c1, c2, w1, w2), lab, 'txt')
        B.formula(ws, r, 3, '=MIN(%s,%s)' % (c1, c2), min(b1[1], b2[1]), 'ms2')
        rows['mpi'] = r; r += 1
        if ((gpu.gpu_model == primary) & (gpu.version == 'serial_O3') & (gpu.dataset == ds)).any():
            ws.write(r, 0, 'Serial, same code built with -O3', F['txt'])
            ws.write(r, 1, '%s GPU node (CPU only)' % primary, F['txt'])
            ws.write(r, 2, '1 thread, g++ -O3', F['txt'])
            fml, val = gavg('ms', gpu_model=primary, version='serial_O3', dataset=ds)
            B.formula(ws, r, 3, fml, val, 'ms2')
            rows['serial_O3'] = r; r += 1
        gpu_rows = []
        for m in cuda_models:
            if (m, ds) not in best_total_cell:
                continue
            kc, tc, lab = best_label[(m, ds)]
            ws.write(r, 0, 'CUDA, single GPU, best kernel', F['txt'])
            ws.write(r, 1, '%s (%s)' % (m, A.GPU_INFO.get(m, ('', ''))[0]), F['txt'])
            B.formula(ws, r, 2, '=%s&", "&TEXT(%s,"0")&" threads/block"' % (kc, tc), lab, 'txt')
            B.formula(ws, r, 3, '=' + best_total_cell[(m, ds)], A.best_config(gpu, m, ds)[2], 'ms')
            gpu_rows.append(r); r += 1
        mg_rows = []
        for m in [x for x in A.GPU_ORDER if (x, ds) in mg_rng]:
            parts = mg_rng[(m, ds)]
            allsel = mg[(mg.gpu_model == m) & (mg.dataset == ds)]
            bi = allsel.ms.idxmin()
            brow = allsel.loc[bi]
            ws.write(r, 0, 'MPI + CUDA, multiple GPUs, best', F['txt'])
            ws.write(r, 1, '%s (%s)' % (m, A.GPU_INFO.get(m, ('', ''))[0]), F['txt'])
            ws.write(r, 2, '%d GPU(s) on %d node(s), %s kernel' % (brow.workers, brow.nodes, brow.kernel), F['txt'])
            B.formula(ws, r, 3, '=MIN(%s)' % ','.join(p for p, _ in parts), float(brow.ms), 'ms')
            mg_rows.append(r); r += 1
        cvg[ds] = dict(rows=rows, gpu_rows=gpu_rows, mg_rows=mg_rows, serial_row=serial_row, end=r)
        r += 1
    # speedup column = serial time / time of the row (values from pandas)
    for ds in A.DATASETS:
        info = cvg[ds]
        sval = A.cpu_best(cpu, ds, 'serial')[1]
        vals = {}
        vals[info['rows']['serial']] = sval
        vals[info['rows']['threaded']] = A.cpu_best(cpu, ds, 'threaded')[1]
        vals[info['rows']['openmp']] = A.cpu_best(cpu, ds, 'openmp')[1]
        b1, b2 = A.cpu_best(cpu, ds, 'mpi-1node'), A.cpu_best(cpu, ds, 'mpi-multinode')
        vals[info['rows']['mpi']] = min(b1[1], b2[1])
        if 'serial_O3' in info['rows']:
            vals[info['rows']['serial_O3']] = gpu[(gpu.gpu_model == primary) & (gpu.version == 'serial_O3') &
                                                  (gpu.dataset == ds)].ms.mean()
        gi = 0
        for m in cuda_models:
            if (m, ds) in best_total_cell:
                vals[info['gpu_rows'][gi]] = A.best_config(gpu, m, ds)[2]; gi += 1
        mi = 0
        for m in [x for x in A.GPU_ORDER if (x, ds) in mg_rng]:
            allsel = mg[(mg.gpu_model == m) & (mg.dataset == ds)]
            vals[info['mg_rows'][mi]] = float(allsel.ms.min()); mi += 1
        for rr, v in vals.items():
            # CPU programs report whole milliseconds: a time of 0 means under 1 ms (no speedup computable)
            B.formula(ws, rr, 4, '=IF(%s=0,"n/a",%s/%s)' % (cell(rr, 3), cell(info['serial_row'], 3, True, True),
                                                             cell(rr, 3)), 'n/a' if v == 0 else sval / v, 'x')
        info['vals'] = vals
    ws.write(cvg[A.DATASETS[-1]]['end'] + 1, 0, 'The CPU programs from Assignment 1 report whole milliseconds, so a '
             'time of 0 means under 1 ms; no speedup is computed for it (n/a).', F['note'])

    # ------------------------------------------------------------------ Correctness
    ws = ws_cor
    ws.write(0, 0, 'Correctness: GPU predictions compared with the serial algorithm', F['title'])
    ws.write(1, 0, 'Verify mode runs the serial algorithm in the same program and compares every prediction. '
                   'The second table checks the accuracy of every timed run.', F['sub'])
    ws.set_column(0, 3, 14); ws.set_column(4, 6, 16)
    heads = ['Machine', 'GPU', 'Dataset', 'Kernel', 'Mismatches', 'Predictions checked', 'Serial accuracy (%)']
    for j, h in enumerate(heads):
        ws.write(3, j, h, F['h'])
    vv = verify.sort_values(['machine', 'gpu_model', 'dataset', 'version']) if len(verify) else verify
    r = 4
    for row in vv.itertuples(index=False):
        ws.write(r, 0, row.machine, F['txt']); ws.write(r, 1, row.gpu_model, F['txt']); ws.write(r, 2, row.dataset, F['txt'])
        ws.write(r, 3, A.KERNEL_LABEL.get(row.version, row.version), F['txt'])
        ws.write_number(r, 4, int(row.mismatches), F['int']); ws.write_number(r, 5, int(row.predictions), F['int'])
        ws.write_number(r, 6, float(row.cpu_accuracy), F['acc'])
        r += 1
    ws.write(r, 3, 'Total', F['h'])
    total_mis_cell = "%s!%s" % (q(ws.name), cell(r, 4, True, True))
    B.formula(ws, r, 4, '=SUM(%s:%s)' % (cell(4, 4), cell(r - 1, 4)), int(vv.mismatches.sum()) if len(vv) else 0, 'int')
    B.formula(ws, r, 5, '=SUM(%s:%s)' % (cell(4, 5), cell(r - 1, 5)), int(vv.predictions.sum()) if len(vv) else 0, 'int')
    r += 3
    for j, h in enumerate(['Dataset', 'Serial accuracy (%)', 'Timed runs', 'Runs with a different accuracy']):
        ws.write(r, j, h, F['h'])
    r += 1
    diff_cells = []
    for ds in A.DATASETS:
        # rounded to the 2 decimals the programs print (an average of many 27.57 values is 27.569999...)
        sacc = round(gpu[(gpu.version == 'serial') & (gpu.dataset == ds)].accuracy.mean(), 2)
        ws.write(r, 0, ds, F['txt'])
        B.formula(ws, r, 1, '=ROUND(AVERAGEIFS(%s,%s,"serial",%s,"%s"),2)' % (grng('accuracy'), grng('version'),
                                                                           grng('dataset'), ds), sacc, 'acc')
        n = int((gpu.dataset == ds).sum())
        B.formula(ws, r, 2, '=COUNTIFS(%s,"%s")' % (grng('dataset'), ds), n, 'int')
        nd = int(((gpu.dataset == ds) & (gpu.accuracy != sacc)).sum())
        B.formula(ws, r, 3, '=COUNTIFS(%s,"%s",%s,"<>"&%s)' % (grng('dataset'), ds, grng('accuracy'), cell(r, 1)), nd, 'int')
        diff_cells.append(cell(r, 3))
        r += 1

    # ------------------------------------------------------------------ Summary
    ws = ws_sum
    ws.write(0, 0, 'KNN classification on the GPU with CUDA: results summary', F['title'])
    ws.write(1, 0, 'k = 3; times are averages of 3 runs; all GPU versions produce exactly the serial predictions.',
             F['sub'])
    ws.set_column(0, 0, 12); ws.set_column(1, 3, 17); ws.set_column(4, 4, 34); ws.set_column(5, 6, 17)
    heads = ['Dataset', 'Serial CPU (ms)', 'Best CPU parallel (ms)', 'Best single GPU (ms)', 'Best single GPU',
             'GPU speedup vs serial', 'GPU speedup vs best CPU parallel']
    for j, h in enumerate(heads):
        ws.write(3, j, h, F['h'])
    ws.set_row(3, 30)
    r = 4
    sum_rows = []
    for ds in A.DATASETS:
        info = cvg[ds]
        S = "%s!" % q(ws_cvg.name)
        ws.write(r, 0, ds, F['txt'])
        sval = info['vals'][info['rows']['serial']]
        B.formula(ws, r, 1, '=%s%s' % (S, cell(info['rows']['serial'], 3, True, True)), sval, 'ms2')
        par = [info['rows'][k] for k in ('threaded', 'openmp', 'mpi')]
        pval = min(info['vals'][x] for x in par)
        B.formula(ws, r, 2, '=MIN(%s)' % ','.join(S + cell(x, 3, True, True) for x in par), pval, 'ms2')
        g0, g1 = info['gpu_rows'][0], info['gpu_rows'][-1]
        gval = min(info['vals'][x] for x in info['gpu_rows'])
        grange = '%s%s:%s' % (S, cell(g0, 3, True, True), cell(g1, 3, True, True))
        B.formula(ws, r, 3, '=MIN(%s)' % grange, gval, 'ms')
        best_r = [x for x in info['gpu_rows'] if info['vals'][x] == gval][0]
        hwrange = '%s%s:%s' % (S, cell(g0, 1, True, True), cell(g1, 1, True, True))
        cfgrange = '%s%s:%s' % (S, cell(g0, 2, True, True), cell(g1, 2, True, True))
        # label of the best GPU row (hardware and configuration), looked up with INDEX/MATCH
        bi = info['gpu_rows'].index(best_r)
        models_ds = [m for m in cuda_models if (m, ds) in best_total_cell]
        lab = '%s (%s): %s' % (models_ds[bi], A.GPU_INFO.get(models_ds[bi], ('', ''))[0], best_label[(models_ds[bi], ds)][2])
        B.formula(ws, r, 4, '=INDEX(%s,MATCH(%s,%s,0))&": "&INDEX(%s,MATCH(%s,%s,0))'
                  % (hwrange, cell(r, 3), grange, cfgrange, cell(r, 3), grange), lab, 'txt')
        B.formula(ws, r, 5, '=%s/%s' % (cell(r, 1), cell(r, 3)), sval / gval, 'x')
        B.formula(ws, r, 6, '=%s/%s' % (cell(r, 2), cell(r, 3)), pval / gval, 'x')
        sum_rows.append(r)
        r += 1
    r += 1
    ws.write(r, 0, 'Correctness', F['sec']); r += 1
    ws.write(r, 0, 'Prediction mismatches vs. serial (all verify checks):', F['wrap'])
    B.formula(ws, r, 4, '=' + total_mis_cell, int(vv.mismatches.sum()) if len(vv) else 0, 'int'); r += 1
    ws.write(r, 0, 'Timed runs whose accuracy differs from serial:', F['wrap'])
    ndiff = sum(int(((gpu.dataset == ds) &
                     (gpu.accuracy != round(gpu[(gpu.version == 'serial') & (gpu.dataset == ds)].accuracy.mean(), 2))).sum())
                for ds in A.DATASETS)
    B.formula(ws, r, 4, '=SUM(%s)' % ','.join("%s!%s" % (q(ws_cor.name), c) for c in diff_cells), ndiff, 'int')
    r += 2
    # native chart: serial vs best CPU parallel vs best GPU (log scale)
    ch = wb.add_chart({'type': 'column'})
    for c, name, color in [(1, 'Serial CPU', '#4D4D4D'), (2, 'Best CPU parallel', '#A6A6A6'),
                           (3, 'Best single GPU', '#E69F00')]:
        ch.add_series({'name': name, 'categories': ['Summary', sum_rows[0], 0, sum_rows[-1], 0],
                       'values': ['Summary', sum_rows[0], c, sum_rows[-1], c], 'fill': {'color': color},
                       'border': {'none': True}, 'gap': 80})
    ch.set_title({'name': 'Best time per dataset (log scale)', 'name_font': {'size': 11, 'name': 'Arial'}})
    ch.set_y_axis({'name': 'time (ms)', 'log_base': 10, 'major_gridlines': {'visible': True, 'line': {'color': '#DDDDDD'}},
                   'num_font': {'name': 'Arial'}, 'name_font': {'name': 'Arial'}})
    ch.set_x_axis({'num_font': {'name': 'Arial'}})
    ch.set_legend({'position': 'top', 'font': {'name': 'Arial'}})
    ch.set_size({'width': 720, 'height': 340})
    ws.insert_chart(r, 0, ch)

    # ------------------------------------------------------------------ Figures
    ws = ws_fig
    ws.write(0, 0, 'Figures (also in the written report)', F['title'])
    figs = [('figures/cpu_vs_gpu.png', 'CPU implementations (gray) vs. the best kernel on each GPU (color), log scale.')]
    for m in cuda_models:
        figs.append(('figures/sweep_%s.png' % m.replace(' ', '_'),
                     'Kernel time vs. threads per block for the four kernels on %s.' % m))
    figs += [('figures/gpu_generations.png', 'Best kernel time on each GPU model.'),
             ('figures/time_breakdown.png', 'Share of total time spent copying data, in the kernel, and in allocation '
                                            '(best configuration on %s).' % primary),
             ('figures/multi_gpu.png', 'MPI + CUDA: kernel time of the slowest GPU vs. number of GPUs.')]
    r = 2
    for path, cap in figs:
        if not os.path.exists(path):
            continue
        ws.write(r, 0, cap, F['sub'])
        ws.insert_image(r + 1, 0, path, {'x_scale': 0.55, 'y_scale': 0.55})
        r += 22

    # ------------------------------------------------------------------ Methodology
    ws = ws_meth
    ws.set_column(0, 0, 120)
    lines = METHODOLOGY(cuda_models, primary)
    for i, (style, text) in enumerate(lines):
        ws.write(i, 0, text, F[style])
    wb.close()
    return cuda_models, primary


def METHODOLOGY(models, primary):
    return [
        ('title', 'Methodology'),
        ('txt', ''),
        ('sec', 'Goal'),
        ('wrap', 'Implement the KNN classifier on the GPU with CUDA, compare it with the CPU single-thread, multi-thread '
                 'and MPI implementations from Assignment 1, explore kernel configurations, and scale it to multiple '
                 'GPUs with MPI, while producing exactly the same predictions (and accuracy) as the serial code.'),
        ('txt', ''),
        ('sec', 'Kernel versions (knn_gpu.cu)'),
        ('wrap', 'global: one thread per test instance; it scans all training rows from global memory. All threads of a '
                 'warp read the same training row at the same time, which the cache serves as a broadcast.'),
        ('wrap', 'shared: one thread per test instance; each block copies tiles of training rows (one row per thread) '
                 'into shared memory with coalesced loads, and all its threads reuse each tile.'),
        ('wrap', 'warp: one warp (32 threads) per test instance; lane i scans training rows i, i+32, ... and keeps its own '
                 'top-k list; the 32 lists are merged with warp shuffles (32x more parallelism than one thread per '
                 'test instance, useful when there are few test instances).'),
        ('wrap', 'warp_shared: one warp per test instance, and all the warps of a block share tiles of 1024 training rows '
                 'in shared memory, so each training row is read from global memory once per block instead of once per '
                 'warp.'),
        ('txt', ''),
        ('sec', 'Identical results to the serial code'),
        ('wrap', 'Distances use the same operations in the same order as the CPU (diff = test - train, sum += diff*diff, '
                 'sqrt) with round-to-nearest intrinsics and -fmad=false, so no fused multiply-add changes the rounding. '
                 'The k neighbors kept are the k smallest by (distance, training index), which is exactly the set the '
                 'serial insertion keeps; the vote breaks ties toward the smaller class index like the serial argmax. '
                 'A verify mode runs the serial algorithm in the same program and compares every prediction.'),
        ('wrap', 'During testing, verify mode caught a real bug: on V100 and H100 GPUs (CUDA 12.9 / 13.2) the first warp '
                 'kernel returned wrong neighbors whenever the number of training rows was not a multiple of 32, because '
                 'lanes that left the scan loop at different iterations were not reconverged before the warp-shuffle '
                 'merge (independent thread scheduling, Volta and newer). Fixed with an equal trip count for all lanes '
                 'and explicit __syncwarp() calls; all results in this workbook come from the fixed code.'),
        ('txt', ''),
        ('sec', 'Multi-GPU version (cuda_mpi.cpp)'),
        ('wrap', 'One MPI rank per GPU. Every rank reads the datasets, the test instances are split into balanced '
                 'contiguous chunks (same split as the Assignment 1 MPI code), each rank classifies its chunk on its own '
                 'GPU (device = local rank modulo GPUs on the node, selected before MPI_Init), and rank 0 gathers the '
                 'predictions with MPI_Gatherv. Only integers are exchanged, so CUDA-aware MPI is not needed.'),
        ('txt', ''),
        ('sec', 'Hardware'),
    ] + [('wrap', '%s: %s, %s' % (m, A.GPU_INFO.get(m, ('', ''))[0], A.GPU_INFO.get(m, ('', ''))[1])) for m in models] + [
        ('wrap', 'Athena node athena522 was excluded: every CUDA program, including the single-GPU one, failed there '
                 'with "CUDA-capable device(s) is/are busy or unavailable" on all of its GPUs.'),
        ('txt', ''),
        ('sec', 'Measurement'),
        ('wrap', 'Each configuration was run 3 times and averaged. As in Assignment 1, only the KNN call is timed '
                 '(dataset parsing excluded). The GPU total time includes device memory allocation, the copies to and '
                 'from the GPU and the kernel; CUDA context creation is done before the timer starts. The kernel time is '
                 'measured separately with CUDA events. CPU baselines are the Assignment 1 results on Athena CPU nodes '
                 '(built as in Assignment 1); the serial code was also timed with -O3 on the GPU node as an optimized '
                 'single-thread reference. Primary GPU for the comparisons: %s.' % primary),
        ('txt', ''),
        ('sec', 'Sheets'),
        ('wrap', 'Summary, CPU vs GPU, Kernel Sweep, Best Config, Multi-GPU, Correctness and CPU A1 Summary are formulas '
                 'over the raw data sheets GPU Data (every GPU-experiment run) and CPU A1 Data (Assignment 1 runs).'),
    ]


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: python3 scripts/make_excel.py <out.xlsx> <gpu results csv> [...]')
        sys.exit(1)
    sys.path.insert(0, os.path.dirname(__file__))
    models, primary = build(sys.argv[1], sys.argv[2:])
    print('wrote %s (GPUs: %s; primary: %s)' % (sys.argv[1], ', '.join(models), primary))
