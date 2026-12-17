"""Test confusion matrices for the reported training seed."""
from common import plt, np, TRIALS, MODELS, LABELS, read, save


def heatmap(ax, values, columns, rows, title, maximum=100):
    image = ax.imshow(values, vmin=0, vmax=maximum, cmap='Blues', aspect='auto')
    ax.set(xticks=range(len(columns)), xticklabels=columns,
           yticks=range(len(rows)), yticklabels=rows, title=title)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=8,
                color='white' if value > maximum * .6 else 'black')
    return image


def test_confusion_matrices(seed=687):
    """Match the seed used in the reported results table."""
    final = read('test_results.json')
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout='constrained')
    for ax, name, label in zip(axes.flat, MODELS, LABELS):
        runs = [r for r in final if r['run']['model'] == name
                and r['run']['seed'] == seed]
        if not runs:
            raise ValueError(f'No final {name} results for seed {seed}')
        matrices = []
        for run in runs:
            with np.load(TRIALS / run['id'] / 'test_predictions.npz') as predictions:
                matrix = np.zeros((10, 10), dtype=int)
                np.add.at(matrix, (predictions['labels'].ravel(), predictions['predicted'].ravel()), 1)
            np.testing.assert_array_equal(matrix, run['test']['confusion_matrix'])
            assert int(np.trace(matrix)) == run['test']['digits']
            matrices.append(matrix)
        counts = np.sum(matrices, axis=0)
        percent = 100 * counts / counts.sum(1, keepdims=True)
        im = heatmap(ax, percent, range(10), range(10), label)
        ax.set(xlabel='Predicted digit', ylabel='Actual digit')
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Percent of actual digit occurrences')
    save(fig, 'heatmaps', 'test_confusion_matrices')
