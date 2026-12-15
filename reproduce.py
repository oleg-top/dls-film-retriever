import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from movie_search.data import ROOT


def execute_notebooks():
    notebooks_dir = ROOT / 'notebooks'
    for path in sorted(notebooks_dir.glob('*.ipynb')):
        print(f'running {path.name}', flush=True)

        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, kernel_name='movie-search', timeout=7200).execute(cwd=str(ROOT))
        nbformat.write(notebook, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-vectors', action='store_true', help='reuse pinned document embeddings')
    args = parser.parse_args()

    if args.reuse_vectors:
        os.environ['MOVIE_REBUILD_VECTORS'] = '0'
    else:
        os.environ['MOVIE_REBUILD_VECTORS'] = '1'

    with tempfile.TemporaryDirectory() as directory:
        kernel = Path(directory) / 'kernels/movie-search'
        kernel.mkdir(parents=True)
        spec = {
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'Movie search',
            'language': 'python',
        }
        kernel_file = kernel / 'kernel.json'
        kernel_file.write_text(json.dumps(spec), encoding='utf-8')
        os.environ['JUPYTER_PATH'] = os.pathsep.join(filter(None, [directory, os.environ.get('JUPYTER_PATH')]))

        execute_notebooks()

    results_file = ROOT / 'results/comparison.csv'
    print(results_file.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
