# Re-evaluates every formula in the Excel report with an independent formula engine (pycel)
# and checks the result against the value stored in the file (computed by pandas).
# Usage: python3 scripts/verify_excel.py KNN_CUDA_Report.xlsx
import math
import sys
from openpyxl import load_workbook
from pycel import ExcelCompiler


def main(path):
    wb_f = load_workbook(path)                    # formulas
    wb_v = load_workbook(path, data_only=True)    # stored values
    xl = ExcelCompiler(filename=path)
    n, bad = 0, []
    for ws in wb_f.worksheets:
        name = "'%s'" % ws.title if ' ' in ws.title or '-' in ws.title else ws.title
        for row in ws.iter_rows():
            for c in row:
                if not (isinstance(c.value, str) and c.value.startswith('=')):
                    continue
                n += 1
                stored = wb_v[ws.title][c.coordinate].value
                try:
                    got = xl.evaluate('%s!%s' % (name, c.coordinate))
                except Exception as e:  # noqa: BLE001
                    bad.append((ws.title, c.coordinate, 'evaluation error', str(e)[:100]))
                    continue
                if isinstance(got, str) and got.startswith('#'):
                    bad.append((ws.title, c.coordinate, stored, got))
                elif isinstance(stored, (int, float)) and isinstance(got, (int, float)):
                    if not math.isclose(stored, got, rel_tol=1e-9, abs_tol=1e-9):
                        bad.append((ws.title, c.coordinate, stored, got))
                elif str(stored) != str(got):
                    bad.append((ws.title, c.coordinate, stored, got))
    print('formulas checked: %d, mismatches or errors: %d' % (n, len(bad)))
    for b in bad[:25]:
        print('  %s!%s  stored=%r  evaluated=%r' % b)
    return len(bad)


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1]) else 0)
