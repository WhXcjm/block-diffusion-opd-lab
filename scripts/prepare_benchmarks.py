"""Normalize already downloaded, content-pinned data. Does not download gated data."""
import argparse
import json
from pathlib import Path

from opd.config import load
from opd.evaluation.benchmarks import prepare_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--tasks', nargs='+', required=True)
    args = parser.parse_args(); config = load(args.config)
    for name in args.tasks:
        manifest = prepare_manifest(Path(args.data_root) / name, config['task_configs'][name])
        print(json.dumps({'task': name, 'doc_count': manifest['doc_count'],
                          'manifest_sha256': manifest['manifest_sha256'], 'passed': True}), flush=True)


if __name__ == '__main__': main()
