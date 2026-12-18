import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


base = Path('.')
root = base / 'results'
metrics = json.loads((root / 'metrics.json').read_text())
labels = ['Bangunan', 'Hutan', 'Gletser', 'Gunung', 'Laut', 'Jalan']
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
for ax, name, title in zip(axes, ['cnn', 'mobilenet'], ['CNN Sederhana', 'MobileNetV2']):
    data = metrics[name]
    state = torch.load(base / f'models/{name}.pt', map_location='cpu', weights_only=True)
    assert state['classes'] == ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
    history = np.loadtxt(root / f'{name}_history.csv', delimiter=',', skiprows=1, ndmin=2)
    assert state['epoch'] == data['epoch'] == history[:, 3].argmin() + 1
    matrix = np.loadtxt(root / f'{name}_confusion.csv', delimiter=',', dtype=int)
    actual = matrix.sum(axis=1)
    assert actual.tolist() == [437, 474, 553, 525, 510, 501]
    f1 = 2 * matrix.diagonal() / (actual + matrix.sum(axis=0))
    assert np.isclose(f1.mean(), data['macro_f1'])
    assert np.isclose(matrix.trace() / matrix.sum(), data['accuracy'])
    print(title, matrix.trace(), data, history[state['epoch'] - 1], history[-1], f1)
    print(matrix)
    ax.imshow(matrix, cmap='BuGn', vmin=0, vmax=553)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha='center', va='center', color='white' if value > 350 else 'black')
    ax.set_xticks(range(6), labels, rotation=32, ha='right')
    ax.set_yticks(range(6), labels)
    ax.set(xlabel='Prediksi', ylabel='Kelas asli', title=f"{title}  /  Akurasi {data['accuracy']:.2%}")
fig.savefig(root / 'perbandingan.png', dpi=150)
