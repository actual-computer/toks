#!/usr/bin/env python3
"""Run tokbench's native single-thread encode comparison on this toks checkout."""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / 'build/tokbench'
BENCH = 'b79a258b24a29d844e2fc9ed3850f834eb6dedbb'  # actual-computer/tokbench, engine/toks
PATCH = HERE / 'tokbench-hf-1.0.1.patch'
HF = 'HF tokenizers v1.0.1 @ 45b5067c'
CORPORA = 'huggingface/tokbench-corpora/resolve/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964'
TEST_DATA = 'hf-internal-testing/tokenizers-test-data/resolve/d6602dc1b50ec5ebf37c4ba0787d5e166c538222'
FILES = {name: sha for sha, name in (line.split() for line in (HERE / 'tokbench.sha256').read_text().splitlines())}
MODELS = sorted(p.split('/')[1] for p in FILES if p.startswith('models/'))
FIXTURES = sorted(Path(p).stem for p in FILES if p.startswith('fixtures/'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(cwd, *args):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def prepare_driver():
    # Keep the external code, patched lock and Cargo build separate from the toks tree.
    src = CACHE / (BENCH[:12] + '-' + digest(PATCH)[:12])
    if not src.exists():
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            git(tmp, 'init', '-q')
            git(tmp, 'fetch', '-q', '--depth=1', 'https://github.com/actual-computer/tokbench.git', BENCH)
            git(tmp, 'checkout', '-q', '--detach', BENCH)
            git(tmp, 'apply', '--index', '--unidiff-zero', str(PATCH))
            Path(tmp, '.git/patched-tree').write_text(git(tmp, 'write-tree'))
            Path(tmp).rename(src)
    if (git(src, 'rev-parse', 'HEAD') != BENCH or git(src, 'diff', '--name-only') or
            git(src, 'write-tree') != (src / '.git/patched-tree').read_text()):
        raise ValueError(f'modified tokbench cache; move {src} aside and retry')
    return src


def source(name):
    if name.startswith('models/'):
        model = name.split('/')[1]
        return TEST_DATA + '/' + (model + '.json' if model in ('bert-base-uncased', 't5-base') else name)
    if name in ('fixtures/code-mixed.txt', 'fixtures/agentic-traces.txt'):
        return TEST_DATA + '/fixtures/modalities/' + Path(name).name.replace('code-mixed', 'code_mixed')
    return CORPORA + '/' + name


def inputs(data, models, fixtures, download):
    for name in [f'models/{m}/tokenizer.json' for m in models] + [f'fixtures/{f}.txt' for f in fixtures]:
        path = data / name
        if not path.exists() and download:
            print('Downloading', name, flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                part = Path(tmp) / 'download'
                subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', part,
                                'https://huggingface.co/datasets/' + source(name)], check=True)
                if digest(part) != FILES[name]:
                    raise ValueError(f'download checksum mismatch: {name}')
                part.rename(path)
        elif digest(path) != FILES[name]:
            raise ValueError(f'checksum mismatch: {path}')


def build(src):
    # A fresh C build avoids stale objects after switching flags or checkouts.
    lib = CACHE / 'lib/libtoks.a'
    subprocess.run(['make', '-sB', '-j8', 'BUILD_DIR=build/tokbench/lib', 'build/tokbench/lib/libtoks.a'],
                   cwd=ROOT, check=True)
    rev = git(ROOT, 'rev-parse', 'HEAD')
    dirty = bool(git(ROOT, 'status', '--porcelain', '--', 'Makefile', 'include', 'src'))
    header = (ROOT / 'include/toks.h').read_text()
    parts = dict(re.findall(r'^#define TOKS_VERSION_(MAJOR|MINOR|PATCH)\s+(\d+)', header, re.M))
    version = '{MAJOR}.{MINOR}.{PATCH}'.format(**parts) + ('-dirty' if dirty else '')
    vendor = src / 'engines/toks/vendor'
    (vendor / 'lib').mkdir(parents=True, exist_ok=True)
    archive = vendor / 'lib/libtoks.a'
    sha = digest(lib)
    if not archive.exists() or digest(archive) != sha:
        shutil.copyfile(lib, archive)
    if any(not (vendor / k).exists() or (vendor / k).read_text() != v
           for k, v in [('COMMIT', rev), ('VERSION', version)]):
        (vendor / 'VERSION').write_text(version)
        (vendor / 'COMMIT').write_text(rev)  # build.rs watches COMMIT and libtoks.a
    target = CACHE / 'target'
    subprocess.run(['cargo', 'build', '--locked', '--release', '--target-dir', target,
                    '-p', 'tokbench', '--features', 'hf-tokenizers pipeline toks'], cwd=src, check=True)
    return target / 'release/tokbench', {'commit': rev, 'archive_sha256': sha, 'toks': f'{version} @ {rev[:12]}'}


def cells(path, expected, version):
    # With only two engines tokbench's `verified` field is null. Compare directly.
    result = {}
    for run in json.loads(path.read_text())['runs']:
        meta = run['dataset_metadata']
        key = (meta['model'], meta['corpus'])
        if key in result or key not in expected:
            raise ValueError(f'{path}: duplicate or unexpected cell {key}')
        engines = {e['tokenizer_name']: e for e in run['results']}
        if set(engines) != {'pipeline', 'toks'} or len(run['results']) != 2:
            raise ValueError(f'{path}: missing or duplicate engine at {key}')
        a, b = engines['toks'], engines['pipeline']
        if a['engine_version'] != version or b['engine_version'] != HF:
            raise ValueError(f'{path}: wrong engine version at {key}')
        if not a['ids_hash'] or a['ids_hash'] != b['ids_hash'] or not (a['total_tokens_produced'] == b['total_tokens_produced'] > 0):
            raise ValueError(f'{path}: token ID mismatch or empty output at {key}')
        if not all(math.isfinite(e['mbps']) and e['mbps'] > 0 for e in (a, b)):
            raise ValueError(f'{path}: invalid throughput at {key}')
        result[key] = (a['ids_hash'], a['mbps'], b['mbps'], a['mbps'] / b['mbps'])
    if expected != result.keys():
        raise ValueError(f'{path}: missing cells: {sorted(expected - result.keys())}')
    return result


def report(out, runs):
    rows = []
    for key in sorted(runs[0]):
        hashes, toks, hf, ratios = zip(*(r[key] for r in runs))
        if len(set(hashes)) != 1:
            raise ValueError(f'inconsistent ID hashes across runs: {key}')
        rows.append((*key, hashes[0], statistics.median(toks), statistics.median(hf), statistics.median(ratios), *ratios))
    rows.sort(key=lambda r: r[5])
    with (out / 'summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'corpus', 'ids_hash', 'toks_MBps', 'hf_MBps', 'ratio',
                    *(f'run{i+1}' for i in range(len(runs)))])
        w.writerows(rows)
    print(f'{sum(r[5] > 1 for r in rows)}/{len(rows)} wins vs {HF}; '
          f'median {statistics.median(r[5] for r in rows):.3f}x; all ID hashes and counts match')
    for i, row in enumerate(rows):
        if i == 0 or min(row[6:]) <= 1:
            print(f"{'Worst' if i == 0 else '     '} {row[0]}/{row[1]}: {row[5]:.3f}x "
                  f"(runs: {', '.join(f'{v:.3f}' for v in row[6:])})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, help='default: all five models')
    parser.add_argument('--corpus', choices=FIXTURES, help='default: all 26 fixtures')
    parser.add_argument('--runs', type=int, default=1, help='matrix runs, each with five timed slices')
    parser.add_argument('--data', type=Path, help='existing tokbench data directory; do not download inputs')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    models = [args.model] if args.model else MODELS
    fixtures = [args.corpus] if args.corpus else FIXTURES
    expected = set(itertools.product(models, fixtures))
    data = args.data.resolve() if args.data else CACHE / 'data'
    for tool in ['git', 'make', 'cargo'] + ([] if args.data else ['curl']):
        if not shutil.which(tool):
            parser.error(f'{tool} is required; see docs/bench/tokbench-119.md')
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs(data, models, fixtures, download=args.data is None)
        src = prepare_driver()
        exe, info = build(src)
        out = Path(tempfile.mkdtemp(prefix=time.strftime('%Y%m%d-%H%M%S-'), dir=CACHE))
        print(f"{info['toks']} vs {HF}; {len(expected)} cells; results: {out}", flush=True)
        info.update(tokbench=BENCH, pipeline=HF, tier=os.getenv('TOKS_TIER', 'auto'),
                    platform=platform.platform(), load=os.getloadavg(), runs=args.runs, models=models, corpora=fixtures)
        (out / 'run.json').write_text(json.dumps(info, indent=2) + '\n')
        cmd = [exe, 'measure', 'encode', '--engine', 'toks', '--compare-to', 'pipeline',
               '--models', data / 'models', '--corpora', data / 'fixtures']
        for flag, values in [('--model', models), ('--corpus', fixtures)]:
            for value in values:
                cmd.extend([flag, value])
        runs = []
        for i in range(args.runs):
            path = out / f'run-{i+1}.json'
            subprocess.run([*cmd, '--out', path], cwd=src, check=True)
            runs.append(cells(path, expected, info['toks']))
        report(out, runs)


if __name__ == '__main__':
    try:
        main()
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError) as err:
        sys.exit(f'tokbench: {err}')
