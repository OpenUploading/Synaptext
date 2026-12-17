"""The HB02 values of Chen et al. 2024's Source Data for Fig. 2, printed to a job log (families/intracranial/SPEC.md).

Chen et al. 2024 (Nat Mach Intell 6:467) give per-participant decoding values only in the Source Data workbook of
Fig. 2. Only participant HB02's data are public (E10.3), so only HB02's values are wanted. This prints the workbook's
sheet names, and for each sheet that names HB02: its first `--header` rows (the column labels), the rows that name
HB02, and, where HB02 labels a column in those first rows, that column. When no cell names HB02, it prints the text cells (labels,
no numbers) of each sheet instead, so that the participants' labelling can be read. Nothing else of the workbook is
printed, and nothing is written: the workbook stays on the node, and no part of it goes into the repository.

    python -I chen_source_data.py WORKBOOK.xlsx [--id HB02] [--header 3]
"""

import argparse
import sys

from openpyxl import load_workbook


def cells(row):
    return ["" if v is None else str(v) for v in row]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workbook")
    ap.add_argument("--id", default="HB02", help="the participant id to look for (default HB02)")
    ap.add_argument("--header", type=int, default=3, help="rows printed as column labels (default 3)")
    a = ap.parse_args()

    wb = load_workbook(a.workbook, read_only=True, data_only=True)
    print(f"sheets: {wb.sheetnames}")
    needle = a.id.lower()
    found = 0
    for ws in wb.worksheets:
        rows = [cells(r) for r in ws.iter_rows(values_only=True)]
        hits = [(i, j) for i, r in enumerate(rows) for j, v in enumerate(r) if needle in v.lower()]
        if not hits:
            continue
        found += 1
        print(f"== sheet {ws.title!r}: {len(rows)} rows, {a.id} in {len(hits)} cells")
        for i in range(min(a.header, len(rows))):
            print(f"  header row {i + 1}: {rows[i]}")
        for i in sorted({i for i, _ in hits if i >= a.header}):
            print(f"  row {i + 1}: {rows[i]}")
        for j in sorted({j for i, j in hits if i < a.header}):
            col = [r[j] if j < len(r) else "" for r in rows[a.header:]]
            print(f"  column {j + 1} (labelled {a.id}): {col}")
    if not found:
        # No cell names the participant: print the layout of each sheet, its size and its text cells (the labels)
        # with their coordinates, and no number, so that the participants' labelling can be read and HB02's
        # values printed by a later run with --id.
        print(f"no sheet names {a.id}; the text cells of each sheet follow (labels only, no numbers)")
        for ws in wb.worksheets:
            rows = [cells(r) for r in ws.iter_rows(values_only=True)]
            print(f"== sheet {ws.title!r}: {len(rows)} rows, {max((len(r) for r in rows), default=0)} columns")
            for i, r in enumerate(rows):
                labels = [(j + 1, v) for j, v in enumerate(r) if v and not _number(v)]
                if labels:
                    print(f"  row {i + 1}: {labels}")
    return 0


def _number(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    sys.exit(main())
