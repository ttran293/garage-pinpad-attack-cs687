"""Illustrative waveform and mel-spectrogram figure."""
import csv
import sys
from common import plt, np, PROJECT, RESULT, read, save


def waveform_spectrogram():
    split = read('split.json')
    sys.path.insert(0, str(PROJECT.parent))
    import torch
    from project.audio import read_audio, detect_presses, make_clip, SAMPLE_RATE
    from project.train import make_mel_transform, log_mel
    with (RESULT / 'pins_manifest_snapshot.csv').open(newline='') as handle:
        rows = {r['trial_id']: r for r in csv.DictReader(handle)}
    identifier = split['fit_ids'][0]
    row = rows[identifier]
    audio = read_audio(PROJECT.parent / 'scripts/data' / row['audio_path'])
    times = detect_presses(audio)
    clips = []
    for time in times:
        clips.append(make_clip(audio, time))
    clips = torch.from_numpy(np.stack(clips))
    mel = log_mel(clips, make_mel_transform(torch.device('cpu')))[:, 0].numpy()
    fig = plt.figure(figsize=(12, 6), layout='constrained')
    grid = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(grid[0, :])
    stride = 48
    waveform_times = np.arange(0, len(audio), stride) / SAMPLE_RATE
    ax.plot(waveform_times, audio[::stride], lw=.6, color='#4477AA')
    for i, t in enumerate(times):
        ax.axvspan(t-.10, t+.14, alpha=.18, color='#EE7733')
        ax.axvline(t, color='#EE7733', lw=.8)
        ax.text(t, .95, str(i+1), transform=ax.get_xaxis_transform(), ha='center', va='top')
    ax.set(xlabel='Time (seconds)', ylabel='Amplitude', title=f'Illustrative training recording {identifier} — PIN {row["pin"]}')
    minimum = float(mel.min())
    maximum = float(mel.max())
    for i in range(4):
        ax = fig.add_subplot(grid[1, i])
        im = ax.imshow(mel[i], origin='lower', aspect='auto', extent=(-100,140,0,64),
                       vmin=minimum, vmax=maximum, cmap='magma')
        ax.set(xlabel='Time relative to detection (ms)', ylabel='Mel band index', title=f'Position {i+1}: digit {row["pin"][i]}')
    fig.colorbar(im, ax=fig.axes[1:], label='Log10 mel power')
    fig.suptitle('Automatic segmentation example — illustration, not a segmentation-accuracy evaluation')
    save(fig, 'diagrams', 'waveform_spectrogram')
