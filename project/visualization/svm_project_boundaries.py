"""Plot a shared PCA-plane slice through the study's saved ten-digit SVMs.

No SVM is refitted or replaced. Off-plane PCA coordinates are held at zero.
Projected dots retain their actual labels; their omitted coordinates can affect
the original model's predictions, so dots need not match the background slice.
"""
import json
import sys
import joblib
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from common import PROJECT, OUTPUT, TRIALS, plt, np, read, save
sys.path.insert(0, str(PROJECT))
from audio import DATA_DIR, read_manifest
from enhanced_features import recording_features

def main():
    split = read('split.json')
    width = read('selection.json')['svm']['feature_count']
    lookup = {r['trial_id']: r for r in read_manifest()}
    rows = [lookup[t] for t in split['fit_ids']]
    runs = sorted((r for r in read('development_results.json') if r['run']['model'] == 'svm' and r['run']['feature_count'] == width), key=lambda r: (r['run']['C'], r['run']['gamma_multiplier']))
    settings = read('config.json')['models']['svm']
    assert len(runs) == len(settings['C']) * len(settings['gamma_multipliers'])
    vectors, labels = ([], [])
    for index, row in enumerate(rows):
        vectors.extend(recording_features(DATA_DIR / row['audio_path']))
        labels.extend(map(int, row['pin']))
        if (index + 1) % 64 == 0:
            print(f'Extracted {index + 1}/{len(rows)} fitting recordings', flush=True)
    x, y = (np.asarray(vectors), np.asarray(labels))
    reference = joblib.load(TRIALS / runs[0]['id'] / 'model.joblib')['classifier']
    scaled = reference.named_steps['standardscaler'].transform(x)
    pca = PCA(n_components=2, svd_solver='full').fit(scaled)
    points = pca.transform(scaled)
    low, high = np.quantile(points, [0.01, 0.99], axis=0)
    pad = 0.08 * (high - low)
    lower, upper = (low - pad, high + pad)
    resolution = 160
    xx, yy = np.meshgrid(np.linspace(lower[0], upper[0], resolution), np.linspace(lower[1], upper[1], resolution))
    plane = pca.inverse_transform(np.column_stack((xx.ravel(), yy.ravel())))
    colors = plt.get_cmap('tab10')(np.arange(10))
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 10.5), 10)
    fig, axes = plt.subplots(len(settings['C']), len(settings['gamma_multipliers']), figsize=(15, 10),
                             squeeze=False, sharex=True, sharey=True)
    metadata = []
    for ax, run in zip(axes.flat, runs):
        checkpoint = joblib.load(TRIALS / run['id'] / 'model.joblib')
        assert checkpoint['train_ids'] == split['fit_ids']
        model = checkpoint['classifier']
        scaler = model.named_steps['standardscaler']
        np.testing.assert_allclose(scaler.mean_, reference.named_steps['standardscaler'].mean_)
        np.testing.assert_allclose(scaler.scale_, reference.named_steps['standardscaler'].scale_)
        svc = model.named_steps['svc']
        predictions = np.concatenate([svc.predict(batch) for batch in np.array_split(plane, 16)])
        predictions = predictions.reshape(xx.shape)
        ax.pcolormesh(xx, yy, predictions, cmap=cmap, norm=norm, shading='nearest', alpha=0.32)
        for digit in np.unique(predictions):
            mask = predictions == digit
            if mask.any() and (not mask.all()):
                ax.contour(xx, yy, mask.astype(float), levels=[0.5], colors='#263238', linewidths=0.45, alpha=0.35)
        ax.scatter(points[:, 0], points[:, 1], c=y, cmap=cmap, norm=norm, s=10, edgecolors='white', linewidths=0.25, alpha=0.8, rasterized=True)
        actual_train = float((model.predict(x) == y).mean())
        np.testing.assert_allclose(actual_train, run['train']['digit_accuracy'], atol=1e-10)
        parameters = run['run']
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_title(f"C = {parameters['C']:g}; gamma multiplier = {parameters['gamma_multiplier']:g}", fontsize=11, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#D6DCE2')
            spine.set_linewidth(0.7)
        metadata.append({'id': run['id'], 'C': parameters['C'], 'gamma_multiplier': parameters['gamma_multiplier'], 'numeric_gamma': float(svc._gamma), 'train_digit_accuracy_verified': actual_train, 'validation_digit_accuracy': run['validation']['digit_accuracy']})
        print(f"Plotted original checkpoint {run['id']}", flush=True)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.985, bottom=0.015, hspace=0.065, wspace=0.045)
    handles = [Patch(facecolor=colors[d, :3] * 0.32 + 0.68, edgecolor='#8C939A', linewidth=0.5, label=str(d)) for d in range(10)]
    fig.legend(handles=handles, title='Digit colors: shaded region = predicted digit; dot = actual digit', loc='upper center', bbox_to_anchor=(0.5, 1), ncol=10, frameon=False, fontsize=11, title_fontsize=11, handlelength=1.5, columnspacing=1.8)
    fig.subplots_adjust(top=0.9, hspace=0.2)
    folder = OUTPUT / 'diagrams'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'svm_project_boundaries.json').write_text(json.dumps({'method': f'PCA plane through training mean; original saved SVM inference in {width}D', 'training_ids': split['fit_ids'], 'digits': list(range(10)), 'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(), 'grid_shape': list(xx.shape), 'models': metadata, 'svm_refitted': False, 'viewport_lower': lower.tolist(), 'viewport_upper': upper.tolist(), 'zoomed_to_central_98_percent': True}, indent=2))
    save(fig, 'diagrams', 'svm_project_boundaries_legend')
if __name__ == '__main__':
    main()
