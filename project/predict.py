"""Predict a four-digit PIN from a WAV and a saved checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import enhanced_features
    from .audio import read_audio, detect_presses, make_clip
    from .model import KeypadCNN, KeypadCoAtNet, KeypadGRU
    from .train import make_mel_transform, log_mel
else:
    import enhanced_features
    from audio import read_audio, detect_presses, make_clip
    from model import KeypadCNN, KeypadCoAtNet, KeypadGRU
    from train import make_mel_transform, log_mel


@torch.inference_mode()
def predict_recordings(checkpoint, wav_paths, device=None):
    checkpoint = Path(checkpoint)
    if checkpoint.suffix.lower() == ".joblib":
        # Older joblib files use the top-level scaler module name.
        sys.modules.setdefault('enhanced_features', enhanced_features)
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.append(root)
        saved = joblib.load(checkpoint)
        width = saved.get('feature_count', saved.get('config', {}).get('feature_count', 973))
        features = np.stack([enhanced_features.recording_features(path, harmonics=width == 973)
                             for path in wav_paths]).reshape(-1, width)
        if 'transform' in saved:
            features = saved['transform'].transform(features)
        digits = saved['classifier'].predict(features).reshape(-1, 4)
    else:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if 'config' in saved:
            name = saved['config']['family'].replace('coatnet_augmented', 'coatnet')
            state = saved['state_dict']
            mean, std = saved['norm']['mean'], saved['norm']['std']
        else:
            name = saved['model_type']
            state = saved['model_state']
            mean, std = saved['mean'], saved['standard_deviation']
        device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model = (KeypadGRU(saved.get('features', 651)) if name == 'gru'
                 else {'cnn': KeypadCNN, 'coatnet': KeypadCoAtNet}[name]()).to(device)
        model.load_state_dict(state)
        model.eval()
        if name == 'gru':
            features = torch.tensor(np.stack([enhanced_features.recording_features(path)
                                              for path in wav_paths]), device=device)
        else:
            waves = []
            for path in wav_paths:
                audio = read_audio(path)
                waves.extend(make_clip(audio, t) for t in detect_presses(audio))
            waves = torch.tensor(np.stack(waves), device=device)
            mel = make_mel_transform(device)
            features = torch.cat([log_mel(batch, mel) for batch in waves.split(128)])
        features = (features - mean.to(device)) / std.to(device)
        if name == 'coatnet':
            features = F.interpolate(features, (64, 64), mode='bilinear', align_corners=False)
        if name != 'gru':
            features = features.contiguous(memory_format=torch.channels_last)
            model = model.to(memory_format=torch.channels_last)
        logits = []
        for batch in features.split(32 if name == 'gru' else 64):
            with torch.autocast(device.type, dtype=torch.float16,
                                enabled=name == 'coatnet' and device.type == 'cuda'):
                logits.append(model(batch).float().reshape(-1, 10))
        digits = torch.cat(logits).argmax(-1).reshape(-1, 4).cpu().numpy()
    return [''.join(map(str, row)) for row in digits]


def predict(checkpoint, wav, device=None):
    return predict_recordings(checkpoint, [wav], device)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=['cpu', 'cuda'])
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    print(json.dumps({"predicted_pin": predict(args.checkpoint, args.wav, args.device)}))


if __name__ == "__main__":
    main()
