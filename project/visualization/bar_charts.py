"""Dataset distribution and partial PIN recovery figures."""
import csv
from collections import Counter
from common import plt, np, RESULT, TRIALS, MODELS, LABELS, read, save


def dataset_digit_counts():
    split = read('split.json')
    with (RESULT / 'pins_manifest_snapshot.csv').open(newline='') as handle:
        rows = {r['trial_id']: r for r in csv.DictReader(handle)}

    fig, ax = plt.subplots(figsize=(8, 4))
    for offset, (key, label) in enumerate((('fit_ids', f"Training ({len(split['fit_ids'])} PINs)"),
                                         ('validation_ids', f"Validation ({len(split['validation_ids'])} PINs)"),
                                         ('test_ids', f"Test ({len(split['test_ids'])} PINs)"))):
        count = Counter()
        for identifier in split[key]:
            count.update(rows[identifier]['pin'])
        values = [count[str(digit)] for digit in range(10)]
        positions = np.arange(10) + (offset - 1) * .25
        ax.bar(positions, values, .25, label=label)
    ax.set(xticks=range(10), xlabel='Actual digit', ylabel='Number of presses', title='Digit representation in each split')
    ax.legend()
    save(fig, 'bar_charts', 'dataset_digit_counts')


def partial_pin_recovery(seed=687):
    final = read('test_results.json')
    fig, ax = plt.subplots(figsize=(8, 4))
    histograms = []
    for name in MODELS:
        runs = [r for r in final if r['run']['model'] == name
                and r['run']['seed'] == seed]
        if not runs:
            raise ValueError(f'No {name} final predictions for seed {seed}')
        counts = np.zeros(5, dtype=int)
        for run in runs:
            with np.load(TRIALS / run['id'] / 'test_predictions.npz') as predictions:
                correct_per_pin = (predictions['labels'] == predictions['predicted']).sum(axis=1)
            histogram = np.bincount(correct_per_pin, minlength=5)
            assert int(np.dot(np.arange(5), histogram)) == run['test']['digits']
            assert int(histogram[4]) == run['test']['pins']
            assert int(histogram.sum()) == run['test']['total_pins']
            counts += histogram
        percentages = 100 * counts / counts.sum()
        histograms.append(percentages)
        print(f'{name}, seed={seed}: counts for 0..4 correct = {counts.tolist()}; '
              f'percent = {percentages.round(2).tolist()}', flush=True)
    histograms = np.array(histograms)
    bottom = np.zeros(4)
    for k, color in enumerate(('#DDDDDD', '#CCBB44', '#66CCEE', '#4477AA', '#228833')):
        ax.bar(range(4), histograms[:, k], bottom=bottom, label=f'{k} correct', color=color)
        for i, v in enumerate(histograms[:, k]):
            if v >= 5:
                ax.text(i, bottom[i] + v / 2, f'{v:.1f}%', ha='center', va='center', fontsize=8,
                        color='white' if k >= 3 else 'black')
        bottom += histograms[:, k]
    ax.set(xticks=range(4), xticklabels=[label.replace(' (', '\n(') for label in LABELS],
           ylabel='PINs (%)', ylim=(0, 100), title='Number of correctly predicted digits per test PIN')
    ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(.5, -.15), fontsize=8)
    save(fig, 'bar_charts', 'partial_pin_recovery')
