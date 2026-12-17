"""Shared paths, labels, and figure export."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
RESULT = Path(os.environ.get('STUDY_RESULT_DIR', PROJECT / 'runs/acoustic651_20261215')).resolve()
OUTPUT = Path(os.environ.get('STUDY_FIGURE_DIR', Path(__file__).resolve().parent / 'output')).resolve()
TRIALS = RESULT / ('trials' if (RESULT / 'trials').is_dir() else 'run')
MODELS = ('cnn', 'coatnet', 'gru', 'svm')
LABELS = ('CNN', 'CoAtNet', 'GRU', 'SVM')

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white'})


def read(path):
    if str(path).startswith('run/'):
        return json.loads((TRIALS / str(path)[4:]).read_text())
    return json.loads((RESULT / path).read_text())


def save(fig, category, name):
    folder = OUTPUT / category
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + '.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f'{category}/{name}', flush=True)
