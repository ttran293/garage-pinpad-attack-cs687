"""Train CNN, CoAtNet, GRU or SVM models on keypad recordings."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import torch
from torch.nn import functional as F
import torchaudio

if __package__:
    from .audio import DATA_DIR, read_manifest, read_audio, detect_presses, make_clip
    from .enhanced_features import recording_features
    from .model import KeypadCNN, KeypadCoAtNet, KeypadGRU, make_keypad_svm
else:
    from audio import DATA_DIR, read_manifest, read_audio, detect_presses, make_clip
    from enhanced_features import recording_features
    from model import KeypadCNN, KeypadCoAtNet, KeypadGRU, make_keypad_svm


PROJECT_DIR = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def split_recordings(rows, seed=687):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    test_count = math.ceil(len(rows) * .2)
    return rows[test_count:], rows[:test_count]


def prepare_recordings(rows, data_dir=DATA_DIR):
    waves, features, labels = [], [], []
    for row in rows:
        path = Path(data_dir) / row['audio_path']
        audio = read_audio(path)
        waves.append(np.stack([make_clip(audio, t) for t in detect_presses(audio)]))
        features.append(recording_features(path))
        labels.append(list(map(int, row['pin'])))
    return {'ids': [row['trial_id'] for row in rows],
            'waves': np.asarray(waves, dtype=np.float32),
            'features': np.asarray(features, dtype=np.float32),
            'labels': np.asarray(labels, dtype=np.int64)}


def make_mel_transform(device):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=48000, n_fft=1024, hop_length=180, n_mels=64).to(device)


def log_mel(waves, mel):
    with torch.autocast(waves.device.type, enabled=False):
        return torch.log10(mel(waves.float()) + 1e-8).unsqueeze(1)


def prepare_inputs(data, model_name, device, mel=None, normalization=None):
    labels = torch.tensor(data['labels'], device=device)
    if model_name == 'gru':
        raw = torch.tensor(data['features'], device=device)
        if normalization is None:
            mean = raw.mean((0, 1), keepdim=True)
            std = raw.std((0, 1), correction=0, keepdim=True).clamp_min(.1)
        else:
            mean, std = [normalization[k].to(device) for k in ('mean', 'std')]
        inputs = (raw - mean) / std
    else:
        raw = torch.tensor(data['waves'].reshape(-1, 11520), device=device)
        inputs = torch.cat([log_mel(batch, mel) for batch in raw.split(128)])
        if normalization is None:
            mean = inputs.mean()
            std = inputs.std(correction=0).clamp_min(1e-6)
        else:
            mean, std = [normalization[k].to(device) for k in ('mean', 'std')]
        inputs = (inputs - mean) / std
        inputs = inputs.contiguous(memory_format=torch.channels_last)
        labels = labels.ravel()
    return inputs, labels, {'mean': mean, 'std': std}, raw


def score_predictions(labels, predictions, loss=None):
    labels = np.asarray(labels).reshape(-1, 4)
    predictions = np.asarray(predictions).reshape(-1, 4)
    correct = labels == predictions
    positions = correct.sum(1)
    return {
        'digits': int(correct.sum()), 'total_digits': int(correct.size),
        'digit_accuracy': float(correct.mean()),
        'pins': int((positions == 4).sum()), 'total_pins': len(labels),
        'pin_accuracy': float((positions == 4).mean()), 'loss': loss,
        'macro_f1': float(f1_score(labels.ravel(), predictions.ravel(),
                                  labels=list(range(10)), average='macro', zero_division=0)),
        'confusion_matrix': confusion_matrix(labels.ravel(), predictions.ravel(),
                                              labels=list(range(10))).tolist(),
        'per_position_digit_accuracy': correct.mean(0).tolist(),
        'correct_positions_histogram': np.bincount(positions, minlength=5).tolist(),
    }


@torch.no_grad()
def evaluate_model(model, inputs, labels, model_name):
    model.eval()
    logits = []
    mixed_precision = model_name == 'coatnet' and inputs.is_cuda
    for batch in inputs.split(32 if model_name == 'gru' else 64):
        with torch.autocast(inputs.device.type, dtype=torch.float16, enabled=mixed_precision):
            logits.append(model(batch).float().reshape(-1, 10))
    logits = torch.cat(logits)
    loss = float(F.cross_entropy(logits, labels.ravel()))
    predictions = logits.argmax(-1).reshape(-1, 4).cpu().numpy()
    probabilities = torch.softmax(logits, -1).reshape(-1, 4, 10).cpu().numpy()
    metrics = score_predictions(labels.cpu().numpy(), predictions, loss)
    return metrics, predictions, probabilities


def save_predictions(path, data, predictions, scores, score_kind):
    np.savez_compressed(path.with_suffix('.npz'), ids=np.asarray(data['ids']),
                        labels=data['labels'], predicted=predictions,
                        scores=scores, score_kind=np.asarray(score_kind))
    records = [{'trial_id': trial, 'actual': ''.join(map(str, actual)),
                'predicted': ''.join(map(str, predicted)),
                'correct_positions': int((actual == predicted).sum())}
               for trial, actual, predicted in zip(data['ids'], data['labels'], predictions)]
    write_json(path.with_suffix('.json'), {'score_kind': score_kind, 'records': records})


def train_model(fitting, validation, model_name, output_dir, *, epochs=30,
                learning_rate=None, seed=687, settings=None):
    settings = settings or {}
    schedule = settings.get('lr_schedule', 'linear' if model_name == 'coatnet' else 'constant')
    if schedule not in ('constant', 'linear'):
        raise ValueError(f'Unknown LR schedule: {schedule}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda')
    coatnet = model_name == 'coatnet'
    mel = make_mel_transform(device) if model_name != 'gru' else None
    inputs, labels, normalization, _ = prepare_inputs(fitting, model_name, device, mel)
    if validation is not None:
        val_inputs, val_labels, _, _ = prepare_inputs(validation, model_name, device, mel, normalization)
    model = {'cnn': KeypadCNN, 'coatnet': KeypadCoAtNet,
             'gru': lambda: KeypadGRU(inputs.shape[-1], dropout=settings.get('dropout', .2))}[model_name]().to(device)
    if model_name != 'gru':
        model = model.to(memory_format=torch.channels_last)
    rate = learning_rate if learning_rate is not None else (.0005 if coatnet else .001)
    optimizer_name = settings.get('optimizer', 'AdamW' if model_name == 'gru' else 'Adam')
    optimizer = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}[optimizer_name](
        model.parameters(), lr=rate,
        weight_decay=settings.get('weight_decay', .01 if model_name == 'gru' else 0))
    scheduler = (torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1., end_factor=settings.get('lr_end_factor', .01),
        total_iters=epochs) if schedule == 'linear' else None)
    scaler = torch.amp.GradScaler('cuda', enabled=coatnet)
    order_rng = torch.Generator(device=device).manual_seed(seed + 10000)
    batch_size = settings.get('batch_size', 32 if coatnet else 16)
    config = {key: value for key, value in settings.items() if key not in ('learning_rates', 'epochs')}
    config.update(model=model_name, epochs=epochs, learning_rate=rate, seed=seed,
                  batch_size=batch_size, augmentation=False)
    write_json(output_dir / 'config.json', config)
    history, epoch_log = [], []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        used_lr = optimizer.param_groups[0]['lr']
        order = torch.randperm(len(inputs), device=device, generator=order_rng)
        total_loss = torch.zeros((), device=device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch = inputs[indices]
            with torch.autocast('cuda', dtype=torch.float16, enabled=coatnet):
                logits = model(batch).reshape(-1, 10)
                loss = F.cross_entropy(logits, labels[indices].ravel())
            scaler.scale(loss).backward()
            if model_name == 'gru':
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.get('gradient_clip_norm', 2.))
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach() * len(indices)
        if scheduler:
            scheduler.step()
        entry = {'epoch': epoch, 'objective_loss': float(total_loss / len(inputs)),
                 'learning_rate': used_lr, 'seconds': time.perf_counter() - started}
        epoch_log.append(entry)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            train_metrics, _, _ = evaluate_model(model, inputs, labels, model_name)
            point = {**entry, 'train': train_metrics}
            if validation is not None:
                point['validation'] = evaluate_model(model, val_inputs, val_labels, model_name)[0]
            history.append(point)
            write_json(output_dir / 'history.json', history)
            write_json(output_dir / 'epochs.json', epoch_log)
            print(f"Epoch {epoch}/{epochs}: loss {entry['objective_loss']:.4f}")
    result = {'config': config, 'seconds': time.perf_counter() - started,
              'device': torch.cuda.get_device_name(0), 'normalization_fit_ids': fitting['ids']}
    datasets = [('train', fitting, inputs, labels)]
    if validation is not None:
        datasets.append(('validation', validation, val_inputs, val_labels))
    for name, data, x, y in datasets:
        metrics, predictions, probabilities = evaluate_model(model, x, y, model_name)
        result[name] = metrics
        save_predictions(output_dir / (name + '_predictions'), data, predictions,
                         probabilities, 'softmax_probability')
    checkpoint = {'model_type': model_name,
                  'model_state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  'mean': normalization['mean'].cpu(), 'standard_deviation': normalization['std'].cpu(),
                  'train_ids': fitting['ids'],
                  'validation_ids': validation['ids'] if validation is not None else [],
                  'seed': seed, 'epochs': epochs}
    checkpoint.update({'features': inputs.shape[-1]} if model_name == 'gru' else {'spectrogram_type': 'mel'})
    torch.save(checkpoint, output_dir / 'model.pt')
    write_json(output_dir / 'metrics.json', result)
    return model, normalization, result


def train_svm(fitting, validation, output_dir, *, C=10, gamma_multiplier=1,
              kernel='rbf'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    feature_count = fitting['features'].shape[-1]
    model = make_keypad_svm(C=C)
    features = fitting['features'].reshape(-1, feature_count)
    scaled = model.named_steps['standardscaler'].fit_transform(features)
    gamma = gamma_multiplier / (feature_count * float(scaled.var()))
    model.named_steps['svc'].set_params(gamma=gamma, kernel=kernel).fit(scaled, fitting['labels'].ravel())
    config = {'model': 'svm', 'C': C, 'gamma_multiplier': gamma_multiplier,
              'feature_count': feature_count, 'kernel': kernel}
    result = {'config': config, 'numeric_gamma': gamma, 'device': 'CPU',
              'normalization_fit_ids': fitting['ids']}
    for name, data in [('train', fitting), ('validation', validation)]:
        if data is None:
            continue
        features = data['features'].reshape(-1, feature_count)
        predictions = model.predict(features).reshape(-1, 4)
        scores = model.decision_function(features).reshape(-1, 4, 10)
        result[name] = score_predictions(data['labels'], predictions)
        save_predictions(output_dir / (name + '_predictions'), data, predictions,
                         scores, 'uncalibrated_ovr_decision')
    feature_set = 'acoustic_summary'
    joblib.dump({'classifier': model, 'feature_set': feature_set, 'feature_count': feature_count,
                 'train_ids': fitting['ids'],
                 'validation_ids': validation['ids'] if validation is not None else []},
                output_dir / 'model.joblib')
    result['seconds'] = time.perf_counter() - started
    write_json(output_dir / 'config.json', config)
    write_json(output_dir / 'metrics.json', result)
    return model, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--model', choices=['cnn', 'coatnet', 'gru', 'svm', 'both'], default='coatnet')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--seed', type=int, default=687)
    parser.add_argument('--C', type=float, default=10)
    parser.add_argument('--gamma-multiplier', type=float, default=1)
    parser.add_argument('--split', type=Path)
    parser.add_argument('--final', action='store_true', help='Fit on development_ids and evaluate test_ids from --split')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.final and not args.split:
        parser.error('--final requires --split')
    rows = read_manifest()
    if args.inspect:
        for row in rows:
            print(row['trial_id'], detect_presses(read_audio(DATA_DIR / row['audio_path'])))
        return
    if args.split:
        split = json.loads(args.split.read_text(encoding='utf-8'))
        by_id = {row['trial_id']: row for row in rows}
        fitting_rows = [by_id[i] for i in split['development_ids' if args.final else 'fit_ids']]
        validation_rows = None if args.final else [by_id[i] for i in split['validation_ids']]
    else:
        fitting_rows, validation_rows = split_recordings(rows, args.seed)
    fitting = prepare_recordings(fitting_rows)
    validation = prepare_recordings(validation_rows) if validation_rows is not None else None
    test = prepare_recordings([by_id[i] for i in split['test_ids']]) if args.final else None
    output = args.output_dir or PROJECT_DIR / 'runs' / datetime.now().strftime('training_%Y%m%d_%H%M%S')
    for name in (['cnn', 'coatnet'] if args.model == 'both' else [args.model]):
        if name == 'svm':
            model, result = train_svm(fitting, validation, output / name, C=args.C,
                                  gamma_multiplier=args.gamma_multiplier)
        else:
            model, normalization, result = train_model(fitting, validation, name, output / name,
                                      epochs=args.epochs, learning_rate=args.learning_rate,
                                      seed=args.seed)
        if test is not None:
            if name == 'svm':
                features = test['features'].reshape(-1, test['features'].shape[-1])
                predictions = model.predict(features).reshape(-1, 4)
                scores = model.decision_function(features).reshape(-1, 4, 10)
                metrics = score_predictions(test['labels'], predictions)
                score_kind = 'uncalibrated_ovr_decision'
            else:
                device = next(model.parameters()).device
                mel = make_mel_transform(device) if name != 'gru' else None
                inputs, labels, _, _ = prepare_inputs(test, name, device, mel, normalization)
                metrics, predictions, scores = evaluate_model(model, inputs, labels, name)
                score_kind = 'softmax_probability'
            save_predictions(output / name / 'test_predictions', test, predictions, scores, score_kind)
            result['test'] = metrics
            write_json(output / name / 'test_result.json', {'test': metrics})
            write_json(output / name / 'metrics.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
