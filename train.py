import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from scenery import build_model, image_transform
from torchvision import datasets


def run_epoch(model, loader, device, optimizer=None, scaler=None, augment=None):
    model.train(optimizer is not None)
    total_loss = 0
    labels, predictions = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if augment is not None:
                images = augment(images)
            images = images.contiguous(memory_format=torch.channels_last)
            if optimizer is not None:
                optimizer.zero_grad()
            with torch.autocast(device.type, enabled=scaler is not None and scaler.is_enabled()):
                outputs = model(images)
                loss = nn.functional.cross_entropy(outputs, targets)
            if optimizer is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(targets)
            labels.extend(targets.cpu().tolist())
            predictions.extend(outputs.argmax(1).detach().cpu().tolist())
    return total_loss / len(labels), accuracy_score(labels, predictions), labels, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='dataset/data')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--model', choices=['cnn', 'mobilenet', 'both'], default='both')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 30 or args.batch_size < 1:
        parser.error('Epoch harus 1 sampai 30 dan batch harus positif')
    output = Path('.')
    results = output / 'results'
    models = output / 'models'
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.smoke and args.augmentation:
        sample = torch.arange(4 * 3 * 8 * 8, device=device).reshape(4, 3, 8, 8).float()
        transformed = apply_augmentation(sample, torch.Generator(device=device).manual_seed(42))
        if torch.equal(sample, transformed):
            raise RuntimeError('Verifikasi augmentasi gagal')
        print('Augmentasi aktif, tensor berubah pada', int((sample != transformed).any(dim=1).any(dim=1).any(dim=1).sum()), 'dari', len(sample), 'sampel', flush=True)
    print('Device:', device)
    root = Path(args.data)
    training = datasets.ImageFolder(root / 'seg_train', transform=image_transform())
    testing = datasets.ImageFolder(root / 'seg_test', transform=image_transform())
    if training.class_to_idx != testing.class_to_idx:
        raise ValueError('Train and test class mappings differ')
    train_ids, val_ids = train_test_split(
        np.arange(len(training)), test_size=0.2, random_state=42, stratify=training.targets
    )

    if args.smoke:
        train_ids, val_ids = train_ids[:args.batch_size], val_ids[:args.batch_size]
    print(len(train_ids), len(val_ids), len(testing), training.classes, flush=True)
    cache = {}
    def batches(data, ids):
        for i in range(0, len(ids), args.batch_size):
            batch = ids[i:i + args.batch_size]
            for j in batch:
                if j not in cache:
                    cache[j] = data[j][0]
            yield torch.stack([cache[j] for j in batch]), torch.tensor([data.targets[j] for j in batch])

    names = ['cnn', 'mobilenet'] if args.model == 'both' else [args.model]
    for name in names:
        torch.manual_seed(42)
        augment = torch.Generator(device=device).manual_seed(42)
        rng = np.random.default_rng(42)
        model = build_model(name, len(training.classes), pretrained=name == 'mobilenet').to(device, memory_format=torch.channels_last)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if name == 'cnn' else 0.0001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=2, threshold=0, min_lr=1e-7
        )
        stale = 0
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
        best_loss = float('inf')
        history = []
        checkpoint = models / f'{name}.pt'
        for epoch in range(1 if args.smoke else args.epochs):
            before = time.perf_counter()
            loss, acc, _, _ = run_epoch(model, batches(training, rng.permutation(train_ids)), device, optimizer, scaler)
            val_loss, val_acc, _, _ = run_epoch(model, batches(training, val_ids), device)
            history.append([epoch + 1, loss, acc, val_loss, val_acc, time.perf_counter() - before, optimizer.param_groups[0]['lr']])
            print(name, history[-1], flush=True)
            if not np.isfinite(history[-1]).all():
                raise ValueError('Metrik tidak valid')
            if args.smoke:
                continue
            models.mkdir(exist_ok=True, parents=True)
            results.mkdir(exist_ok=True)
            scheduler.step(val_loss)
            stale += 1
            if val_loss < best_loss:
                stale = 0
                best_loss = val_loss
                torch.save({'state': model.state_dict(), 'classes': training.classes, 'epoch': epoch+1}, checkpoint)
            np.savetxt(results / f'{name}_history.csv', history, delimiter=',', fmt='%.8f',
                       header='epoch,loss,accuracy,val_loss,val_accuracy,seconds,lr', comments='')
            if stale >= 5:
                print(name, 'early stopping', epoch + 1, flush=True)
                break
        if args.smoke:
            continue
        for k, metric in enumerate(['loss', 'accuracy'], 1):
            plt.figure()
            for offset, label in [(0, 'Latih'), (2, 'Validasi')]:
                plt.plot([r[0] for r in history], [r[k+offset] for r in history], 'o-', label=label)
            plt.xlabel('Epoch')
            plt.title(name + ' | ' + metric)
            plt.legend()
            plt.savefig(results / f'{name}_{metric}.png')
            plt.close()
    if args.smoke:
        return
    cache.clear()
    metrics = results / 'metrics.json'
    summary = json.loads(metrics.read_text()) if metrics.exists() else {}
    for name in names:
        checkpoint = torch.load(models / f'{name}.pt', map_location=device, weights_only=True)
        model = build_model(name, len(training.classes)).to(device)
        model.load_state_dict(checkpoint['state'])
        cache.clear()
        start = time.perf_counter()
        _, _, labels, predictions = run_epoch(model, batches(testing, range(len(testing))), device)
        elapsed = time.perf_counter() - start
        seconds = np.loadtxt(results / f'{name}_history.csv', delimiter=',', skiprows=1, ndmin=2)[:,5].sum()
        summary[name] = dict(accuracy=accuracy_score(labels, predictions), macro_f1=f1_score(labels, predictions, average='macro'), test_seconds=elapsed, train_seconds=seconds, epoch=checkpoint['epoch'])
        report = classification_report(labels, predictions, target_names=training.classes, digits=4, zero_division=0)
        (results / f'{name}_report.txt').write_text(report, encoding='utf-8')
        np.savetxt(results / f'{name}_confusion.csv', confusion_matrix(labels, predictions), delimiter=',', fmt='%d')
        metrics.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(name, summary[name])


if __name__ == '__main__':
    main()
