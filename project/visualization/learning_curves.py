"""Training and validation digit accuracy for each neural configuration."""
from common import plt, MODELS, LABELS, read, save


def configuration_curves(name):
    results = read('development_results.json')
    config = read('config.json')
    selected = read('selection.json')[name]
    label = LABELS[MODELS.index(name)]
    settings = config['models'][name]
    rows, columns = len(settings['learning_rates']), len(settings['epochs'])
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False,
                             sharex=False, sharey=True, layout='constrained')
    for result in results:
        parameters = result['run']
        if parameters['model'] != name or parameters['stage'] != 'development':
            continue
        rate = parameters['learning_rate']
        epochs = parameters['epochs']
        row = settings['learning_rates'].index(rate)
        col = settings['epochs'].index(epochs)
        history = read(f"run/{result['id']}/history.json")
        steps = [point['epoch'] for point in history]
        training = [100 * point['train']['digit_accuracy'] for point in history]
        validation = [100 * point['validation']['digit_accuracy'] for point in history]
        ax = axes[row, col]
        ax.plot(steps, training, color='#4477AA', label='Train')
        ax.plot(steps, validation, color='#EE7733', label='Validation')
        ax.set(title=f'LR {rate:g}; {epochs} epochs', ylim=(0, 100))
        if parameters == selected:
            ax.set_title(f'LR {rate:g}; {epochs} epochs [selected]', fontsize=9)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor('#B8860B')
                spine.set_linewidth(2)
        if row == rows - 1:
            ax.set_xlabel('Epoch')
        if col == 0:
            ax.set_ylabel('Digit accuracy (%)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{label}: development learning curves — 256 training / 64 validation PINs')
    save(fig, 'learning_curves', name + '_configuration_curves')
