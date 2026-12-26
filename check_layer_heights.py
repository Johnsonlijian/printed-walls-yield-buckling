"""Recount the pair test using three upstream files by S. Andersen, 2025.
Source https://doi.org/10.17632/ttv58c9435.1 (CC BY 4.0).
Usage: python check_layer_heights.py PATH_TO_DIRECTORY
Obtain the files from the source, naming them layers1, layers2 and layers3
in the order of the provider file identifiers below. Source files stay local.
"""
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np

files = [('82de5758-e3ee-4740-934f-287c30c59d2e', '231859b0654baa7c4f6de1d1ea256a31dcb1e7377f26fee1539fc1b79ca159b4'), ('deb05007-3bb9-49c8-9640-95aad6571222', '1754e6e900482a19af47ab6331288aa497fc0f073d5199b800d83829bdf6acca'), ('baa7a8cd-ef06-46c2-87b1-9d5ffe2fb33a', 'd911e25256780fb267248d825418fd9d83163237796b1065bfce3b6b3ace0357')]
base = Path(sys.argv[1])
expected = Path(__file__).resolve().parent / 'results' / 'scan_age_summary.csv'
with expected.open(encoding="utf-8", newline="") as fp:
    rows = list(csv.DictReader(fp))
if len(rows) != 54:
    raise ValueError('Expected three prints and 18 settings per print')
for p, (_, digest) in enumerate(files, start=1):
    source = base / f'layers{p}'
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected file for print {p}')
    z = np.loadtxt(source)
    time = z[:, 0]
    count = (z[:, 1:] > 0).sum(axis=1)
    height = z[:, 1]
    first, last = np.triu_indices(len(z), k=1)
    compare = count[last] > count[first]
    first, last = first[compare], last[compare]
    settings = set()
    for row in rows:
        if int(row['print_id']) != p:
            continue
        depth, margin = float(row['depth_offset']), float(row['allowance'])
        zero = {'file_zero': 0, 'first_reading': time[0]}[row['clock']]
        settings.add((depth, margin, row['clock']))
        # Cross multiplication avoids division by zero at the clock origin.
        lhs = (count[last] - depth) * (time[first] - zero)
        rhs = (count[first] + margin - depth) * (time[last] - zero)
        keep = (time[first] > zero) & (lhs >= rhs)
        rises = (height[last] - height[first])[keep]
        if (len(rises), int((rises > 0).sum())) != (int(row['eligible']), int(row['rises'])):
            raise ValueError(row)
        if len(rises) and not np.isclose(rises.max(), float(row['max_rise_mm']), rtol=0, atol=1e-8):
            raise ValueError(row)
        if not len(rises) and row['max_rise_mm']:
            raise ValueError(row)
    if len(settings) != 18:
        raise ValueError(f'Missing settings for print {p}')
print("Verified all 54 comparisons. Reused readings make pairs dependent.")
