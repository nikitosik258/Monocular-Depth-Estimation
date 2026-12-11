"""Download NYU Depth V2 labeled data and the official split."""
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    'nyu_depth_v2_labeled.mat': 'http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat',
    'splits.mat': 'http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat',
}


def validate(path, name):
    """Check container and essential fields before accepting a file."""
    if name == 'nyu_depth_v2_labeled.mat':
        import h5py
        if not h5py.is_hdf5(path):
            raise ValueError('Dataset is not an HDF5 MATLAB file')
        with h5py.File(path, 'r') as data:
            required = {'images', 'depths', 'rawDepths', 'scenes', 'sceneTypes'}
            if required - set(data):
                raise ValueError(f'Missing fields: {sorted(required - set(data))}')
            for key in required:
                data[key][0]
    else:
        from scipy.io import loadmat
        data = loadmat(path)
        if not {'trainNdxs', 'testNdxs'} <= set(data):
            raise ValueError('Missing split indices')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(name, url, directory):
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / name
    partial = directory / (name + '.part')
    existed = dest.exists()
    if existed:
        validate(dest, name)
        print(f'Using validated existing file: {dest}')
    else:
        try:
            request = Request(url, headers={'User-Agent': 'NYUDepthV2-audit/1.0'})
            with urlopen(request, timeout=30) as response, partial.open('wb') as out:
                length = response.headers.get('Content-Length')
                total = int(length) if length else None
                count = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    count += len(chunk)
                    print(f'\r{name}: {count / 1048576:.1f} MiB' + (f' / {total / 1048576:.1f} MiB' if total else ''), end='', flush=True)
                print()
                if total is not None and count != total:
                    raise IOError(f'Incomplete transfer: {count}/{total} bytes')
            validate(partial, name)
            os.replace(partial, dest)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
    return {'documented_url': url, 'acquisition': 'existing local file; origin not independently verified' if existed else 'downloaded from documented URL', 'bytes': dest.stat().st_size, 'sha256': sha256(dest)}


def main():
    raw = ROOT / 'data' / 'raw'
    (ROOT / 'data' / 'processed').mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in FILES.items():
        try:
            manifest[name] = download(name, url, raw)
        except (OSError, ValueError, ImportError) as exc:
            print(f'Failed {name}: {exc}', file=sys.stderr)
            return 1
    path = ROOT / 'data' / 'manifests' / 'source.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
