"""Generate exactly the eight figures retained for the report."""
import bar_charts
import diagrams
import heatmaps
import learning_curves
import svm_project_boundaries
from common import read


def main():
    seed = read('config.json')['training_seed']
    bar_charts.dataset_digit_counts()
    bar_charts.partial_pin_recovery(seed)
    heatmaps.test_confusion_matrices(seed)
    for model in ('cnn', 'coatnet', 'gru'):
        learning_curves.configuration_curves(model)
    diagrams.waveform_spectrogram()
    svm_project_boundaries.main()


if __name__ == '__main__':
    main()
