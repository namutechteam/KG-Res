#!/usr/bin/env python3
"""Download the raw HepG2 and Jurkat counts of Nadig et al. from GEO and check the full matrices.

No normalization, log transformation or filtering is done here.

Usage: python preprocessing/download_nadig_geo.py  (writes to data/raw/)
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/raw'
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/'
SERIES = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667'


def obs_values(group, key):
    obj = group[key]
    if isinstance(obj, h5py.Group):
        categories = obj['categories']
        values = categories.asstr()[:] if categories.dtype.kind in 'OSU' else categories[:]
        codes = obj['codes'][:]
        return values[codes[codes >= 0]]
    if '__categories' in group and key in group['__categories']:
        categories = group['__categories'][key]
        values = categories.asstr()[:] if categories.dtype.kind in 'OSU' else categories[:]
        codes = obj[:]
        return values[codes[codes >= 0]]
    return obj.asstr()[:] if obj.dtype.kind in 'OSU' else obj[:]


def verify(path, size):
    if path.stat().st_size != size:
        raise RuntimeError(f'File size mismatch: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(16 * 1024**2), b''):
            digest.update(block)
    with h5py.File(path, 'r') as f:
        for key in ('X', 'obs', 'var'):
            if key not in f:
                raise RuntimeError(f'Missing AnnData component: {key}, {path}')
        matrix = f['X']
        shape = matrix.shape if isinstance(matrix, h5py.Dataset) else matrix.attrs['shape']
        data = matrix if isinstance(matrix, h5py.Dataset) else matrix['data']
        # Read in chunks of about 32 MiB, for dense and sparse matrices.
        width = int(np.prod(data.shape[1:])) if data.ndim > 1 else 1
        step = max(1, 32 * 1024**2 // (width * data.dtype.itemsize))
        checked = 0
        minimum, maximum = float('inf'), float('-inf')
        for start in range(0, data.shape[0], step):
            block = data[start:start + step]
            if not np.isfinite(block).all() or (block < 0).any() or not np.equal(block, np.floor(block)).all():
                raise RuntimeError(f'Counts are not nonnegative integers: {path}, offset={start}')
            checked += block.size
            if block.size:
                minimum = min(minimum, float(block.min()))
                maximum = max(maximum, float(block.max()))
        info = {
            'shape': [int(x) for x in shape],
            'count_matrix': 'X',
            'dtype': str(data.dtype),
            'all_stored_values_finite_nonnegative_integer': True,
            'stored_values_checked': checked,
            'stored_value_min': minimum,
            'stored_value_max': maximum,
            'obs_columns': list(f['obs']),
            'var_columns': list(f['var']),
            'layers': list(f.get('layers', {})),
        }
        if 'gem_group' in f['obs']:
            info['gem_groups'] = len(np.unique(obs_values(f['obs'], 'gem_group')))
        if 'gene' in f['obs']:
            labels, counts = np.unique(obs_values(f['obs'], 'gene'), return_counts=True)
            info['gene_label_count'] = len(labels)
            info['control_label_counts'] = {
                str(label): int(count) for label, count in zip(labels, counts)
                if str(label).lower() in ('non-targeting', 'control', 'ctrl')
            }
    return dict(info, bytes=size, sha256=digest.hexdigest(),
                verified_utc=datetime.now(timezone.utc).isoformat())


def download(cell, size):
    name = f'GSE264667_{cell}_raw_singlecell_01.h5ad'
    dest = OUT / name
    part = OUT / (name + '.part')
    if not dest.exists():
        if not part.exists() or part.stat().st_size != size:
            print(f'Downloading: {cell} ({size / 1e9:.3f} GB)', flush=True)
            subprocess.run([
                'curl', '--fail', '--location', '--silent', '--show-error',
                '--retry', '8', '--retry-delay', '5', '--connect-timeout', '60',
                '--speed-limit', '1024', '--speed-time', '120',
                '--continue-at', '-', '--output', str(part), BASE + name,
            ], check=True)
        source_path = part
    else:
        source_path = dest
    print(f'Checking size, SHA256 and counts: {cell}', flush=True)
    info = verify(source_path, size)
    if source_path != dest:
        part.replace(dest)
    info.update(cell_line=cell, url=BASE + name, path=str(dest))
    (OUT / f'{cell}_verification.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    print(f'Verified: {cell}, {info["shape"]}, SHA256={info["sha256"]}', flush=True)
    return name, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'series': SERIES, 'files': {}}
    for cell in ('hepg2', 'jurkat'):
        url = BASE + f'GSE264667_{cell}_raw_singlecell_01.h5ad'
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
            size = int(response.headers['Content-Length'])
        name, info = download(cell, size)
        manifest['files'][name] = info
    (OUT / 'download_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('Nadig HepG2 and Jurkat raw counts downloaded and checked', flush=True)


if __name__ == '__main__':
    main()
