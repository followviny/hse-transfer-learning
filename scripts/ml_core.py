"""Checkpoint 3: fixed splits, simple models, reproducible training and evaluation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import time
import platform

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/ml'
MODELS = ROOT / 'models/ml'
CACHE = ROOT / 'data/cache/ml'
CONFIG = json.loads((ROOT / 'configs/ml.json').read_text())
FEATURES = ['mean_r', 'mean_g', 'mean_b', 'brightness', 'contrast', 'saturation',
            'sharpness', 'border_brightness', 'border_std', 'border_r', 'border_g',
            'border_b', 'dark_fraction', 'bright_fraction']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def load_data():
    manifest = pd.read_csv(ROOT / 'splits/manifest.csv', keep_default_na=False)
    expected = json.loads((ROOT / 'splits/metadata.json').read_text())['manifest_sha256']
    assert sha(ROOT / 'splits/manifest.csv') == expected
    frame = manifest[manifest.split.ne('excluded')].copy().reset_index(drop=True)
    classes = sorted(frame.loc[frame.dataset.eq('plantvillage'), 'canonical_label'].unique())
    common = json.loads((ROOT / 'splits/common_classes.json').read_text())
    if isinstance(common, dict):
        common = common['classes']
    mapping = {name: i for i, name in enumerate(classes)}
    frame['target'] = frame.canonical_label.map(mapping).astype(int)
    frame['common_primary'] = frame.common_primary.astype(str).str.lower().eq('true')
    assert len(classes) == 38 and len(common) == 23
    assert frame.groupby('group_id').split.nunique().max() == 1
    inventory = pd.read_csv(ROOT / 'data/processed/inventory.csv.gz', usecols=['image_id', *FEATURES])
    frame = frame.merge(inventory, on='image_id', how='left', validate='one_to_one')
    assert np.isfinite(frame[FEATURES].to_numpy()).all()
    return frame, classes, [mapping[x] for x in common]


def scores(y, pred, labels):
    return {'macro_f1': float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, pred)), 'n': int(len(y))}


def evaluate_predictions(frame, indices, pred, common_ids):
    part = frame.iloc[indices]
    common = part.common_primary.to_numpy()
    y = part.target.to_numpy()
    result = {'common': scores(y[common], pred[common], common_ids)}
    if part.dataset.eq('plantvillage').all():
        result['all38'] = scores(y, pred, list(range(38)))
    result['common']['outside_common_predictions'] = int((~np.isin(pred[common], common_ids)).sum())
    return result


def prepare_images(frame):
    """Aspect-preserving resize and gray padding; no crop before augmentation."""
    CACHE.mkdir(parents=True, exist_ok=True)
    size = CONFIG['image_size']
    fingerprint = {'manifest_sha256': sha(ROOT / 'splits/manifest.csv'), 'size': size,
                   'preprocess': 'RGB_EXIF_contain_bilinear_gray127_v1',
                   'ids_sha256': hashlib.sha256('\n'.join(frame.image_id).encode()).hexdigest()}
    path = CACHE / 'images.npy'
    meta = CACHE / 'images.json'
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == fingerprint:
        return np.load(path, mmap_mode='r')
    images = np.lib.format.open_memmap(path, mode='w+', dtype='uint8', shape=(len(frame), 3, size, size))
    def read(item):
        i, relpath = item
        with Image.open(ROOT / relpath) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            image = ImageOps.contain(image, (size, size), method=Image.Resampling.BILINEAR)
            canvas = Image.new('RGB', (size, size), (127, 127, 127))
            canvas.paste(image, ((size-image.width)//2, (size-image.height)//2))
            images[i] = np.asarray(canvas).transpose(2, 0, 1)
        return i
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in pool.map(read, enumerate(frame.path)):
            if (i+1) % 10000 == 0:
                print(f'Images: {i+1}/{len(frame)}', flush=True)
    images.flush()
    dump(meta, fingerprint)
    return np.load(path, mmap_mode='r')


class SmallCNN(nn.Module):
    """Three convolutional blocks and global average pooling, trained from scratch."""
    def __init__(self, num_classes=38):
        super().__init__()
        layers = []
        for cin, cout, stride in [(3, 16, 2), (16, 32, 1), (32, 64, 1)]:
            layers.extend([nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Conv2d(64, num_classes, 1),
                                        nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.classifier(self.features(x))


def augment_batch(x, mode):
    """Independent per-image transforms; input/output float RGB in [0, 1]."""
    n = len(x)
    if mode in ('flip', 'all'):
        mask = torch.rand(n, 1, 1, 1, device=x.device) < .5
        x = torch.where(mask, x.flip(-1), x)
    if mode in ('rotation', 'crop', 'all'):
        angle = torch.zeros(n, device=x.device)
        scale = torch.ones(n, device=x.device)
        tx, ty = torch.zeros_like(angle), torch.zeros_like(angle)
        if mode in ('rotation', 'all'):
            angle = (torch.rand(n, device=x.device)*2-1)*(15*np.pi/180)
        if mode in ('crop', 'all'):
            scale = (.85 + .15*torch.rand(n, device=x.device)).sqrt()
            tx = (torch.rand(n, device=x.device)*2-1)*(1-scale)
            ty = (torch.rand(n, device=x.device)*2-1)*(1-scale)
        theta = torch.zeros(n, 2, 3, device=x.device)
        theta[:, 0, 0], theta[:, 1, 1] = angle.cos()*scale, angle.cos()*scale
        theta[:, 0, 1], theta[:, 1, 0] = -angle.sin()*scale, angle.sin()*scale
        theta[:, 0, 2], theta[:, 1, 2] = tx, ty
        # Explicit coordinates avoid a batched-matmul MPS incompatibility on macOS 14.
        # Pixel centers match affine_grid(..., align_corners=False).
        height, width = x.shape[-2:]
        gx = (2*(torch.arange(width, device=x.device)+.5)/width-1)[None, None, :]
        gy = (2*(torch.arange(height, device=x.device)+.5)/height-1)[None, :, None]
        grid_x = theta[:, 0, 0, None, None]*gx + theta[:, 0, 1, None, None]*gy + tx[:, None, None]
        grid_y = theta[:, 1, 0, None, None]*gx + theta[:, 1, 1, None, None]*gy + ty[:, None, None]
        grid = torch.stack([grid_x, grid_y], dim=-1)
        x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    if mode in ('color', 'all'):
        def factor(delta):
            return 1 + (torch.rand(n, 1, 1, 1, device=x.device)*2-1)*delta
        x = x*factor(.15)
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x-mean)*factor(.15)+mean
        gray = .299*x[:, 0:1]+.587*x[:, 1:2]+.114*x[:, 2:3]
        x = (x-gray)*factor(.10)+gray
    return x.clamp(0, 1)


def nested_subsets(frame, seed):
    """Nested random groups within each class; retain whole groups and every class."""
    train = frame[frame.split.eq('train')]
    rng = np.random.default_rng(seed)
    result = {f: [] for f in CONFIG['fractions']}
    for label, rows in train.groupby('target', sort=True):
        groups = rows.groupby('group_id', sort=True).size()
        order = rng.permutation(groups.index)
        counts = groups.loc[order].to_numpy()
        total = counts.sum()
        for fraction in result:
            stop = min(len(order), np.searchsorted(np.cumsum(counts), total*fraction)+1)
            result[fraction].extend(rows.index[rows.group_id.isin(order[:stop])].tolist())
    result = {f: np.array(sorted(ids), dtype=int) for f, ids in result.items()}
    assert set(result[1.]) == set(train.index)
    for a, b in zip(CONFIG['fractions'][:-1], CONFIG['fractions'][1:]):
        assert set(result[a]) <= set(result[b])
    for ids in result.values():
        assert frame.iloc[ids].target.nunique() == 38
    return result


def tensor_batch(images, ids, device):
    return torch.from_numpy(np.array(images[ids], copy=True)).to(device).float().div_(255)


def predict_cnn(model, images, ids, device):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for offset in range(0, len(ids), CONFIG['batch_size']):
            batch = tensor_batch(images, ids[offset:offset+CONFIG['batch_size']], device)
            probabilities.append(model((batch-.5)/.5).softmax(1).cpu().numpy())
    return np.concatenate(probabilities)


def train_cnn(frame, images, common_ids, seed=42, fraction=1., augmentation='none', lr=.001, device='cpu'):
    run_id = f'cnn_s{seed}_n{int(fraction*100)}_{augmentation}_lr{lr:g}'
    folder = OUT / 'runs' / run_id
    fingerprint = {'core_sha256': sha(__file__), 'config_sha256': sha(ROOT/'configs/ml.json'),
                   'manifest_sha256': sha(ROOT/'splits/manifest.csv')}
    if (folder/'result.json').exists():
        result = json.loads((folder/'result.json').read_text())
        if result['fingerprint'] == fingerprint and (MODELS/f'{run_id}.pt').exists():
            return result
        raise RuntimeError(f'Stale run {run_id}; archive its artifacts before changing the protocol.')
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == 'mps':
        torch.mps.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    train_ids = nested_subsets(frame, seed)[fraction]
    pd.Series(frame.iloc[train_ids].image_id).to_csv(folder/'train_ids.csv', index=False, header=['image_id'])
    y = frame.target.to_numpy()
    dev_ids = frame.index[frame.split.eq('field_dev') & frame.common_primary].to_numpy()
    val_ids = frame.index[frame.split.eq('val')].to_numpy()
    model = SmallCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CONFIG['weight_decay'], foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'], eta_min=lr*.1)
    history, best, best_state = [], -1., None
    start = time.monotonic()
    for epoch in range(1, CONFIG['epochs']+1):
        model.train()
        permutation = order_rng.permutation(train_ids)
        total_loss, correct = 0., 0
        for offset in range(0, len(permutation), CONFIG['batch_size']):
            ids = permutation[offset:offset+CONFIG['batch_size']]
            x = augment_batch(tensor_batch(images, ids, device), augmentation)
            target = torch.tensor(y[ids], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model((x-.5)/.5)
            loss = F.cross_entropy(logits, target)
            loss.backward(); optimizer.step()
            total_loss += float(loss.detach().cpu())*len(ids)
            correct += int(logits.detach().argmax(1).eq(target).sum().cpu())
        scheduler.step()
        pd_prob = predict_cnn(model, images, dev_ids, device)
        pv_prob = predict_cnn(model, images, val_ids, device)
        dev_metrics = evaluate_predictions(frame, dev_ids, pd_prob.argmax(1), common_ids)['common']
        val_metrics = evaluate_predictions(frame, val_ids, pv_prob.argmax(1), common_ids)
        row = dict(epoch=epoch, train_loss=total_loss/len(train_ids), train_online_accuracy=correct/len(train_ids),
                   field_dev_macro_f1=dev_metrics['macro_f1'], val_common_macro_f1=val_metrics['common']['macro_f1'],
                   val_all38_macro_f1=val_metrics['all38']['macro_f1'], elapsed_seconds=time.monotonic()-start)
        history.append(row)
        if dev_metrics['macro_f1'] > best:
            best, best_epoch = dev_metrics['macro_f1'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            np.savez_compressed(folder/'dev_predictions.npz', field_dev_ids=dev_ids, field_dev_prob=pd_prob,
                                val_ids=val_ids, val_prob=pv_prob)
        pd.DataFrame(history).to_csv(folder/'history.csv', index=False)
        print(f'{run_id} epoch {epoch}/{CONFIG["epochs"]}: loss={row["train_loss"]:.3f} '
              f'val={row["val_common_macro_f1"]:.3f} field_dev={best:.3f} best; {row["elapsed_seconds"]:.0f}s', flush=True)
    torch.save({'state_dict': best_state, 'run_id': run_id, 'classes': sorted(frame[frame.dataset.eq('plantvillage')].canonical_label.unique())}, MODELS/f'{run_id}.pt')
    result = dict(run_id=run_id, seed=seed, fraction=fraction, augmentation=augmentation, learning_rate=lr,
                  epochs=CONFIG['epochs'], best_epoch=best_epoch, train_n=len(train_ids),
                  field_dev_macro_f1=best, seconds=time.monotonic()-start,
                  parameters=sum(p.numel() for p in model.parameters()), device=device, fingerprint=fingerprint)
    dump(folder/'result.json', result)
    return result


def train_classical(frame, common_ids):
    train_ids = frame.index[frame.split.eq('train')].to_numpy()
    dev_ids = frame.index[frame.split.eq('field_dev') & frame.common_primary].to_numpy()
    val_ids = frame.index[frame.split.eq('val')].to_numpy()
    x = frame[FEATURES].to_numpy(dtype=np.float64)
    y = frame.target.to_numpy()
    rows, selected = [], {}
    for family in ['logistic', 'knn']:
        best = -1.
        grid = ([{'C': c, 'class_weight': cw} for c in CONFIG['logistic_C'] for cw in [None, 'balanced']]
                if family == 'logistic' else [{'n_neighbors': k} for k in CONFIG['knn_k']])
        for parameters in grid:
            estimator = (LogisticRegression(**parameters, max_iter=1500, solver='lbfgs', tol=1e-4)
                         if family == 'logistic' else KNeighborsClassifier(**parameters, weights='distance', n_jobs=4))
            model = make_pipeline(StandardScaler(), estimator)
            start = time.monotonic()
            with threadpool_limits(limits=4):
                model.fit(x[train_ids], y[train_ids])
                dev_pred = model.predict(x[dev_ids])
                val_pred = model.predict(x[val_ids])
            dev = evaluate_predictions(frame, dev_ids, dev_pred, common_ids)['common']
            val = evaluate_predictions(frame, val_ids, val_pred, common_ids)
            row = dict(model=family, **parameters, field_dev_macro_f1=dev['macro_f1'],
                       val_common_macro_f1=val['common']['macro_f1'], val_all38_macro_f1=val['all38']['macro_f1'],
                       seconds=time.monotonic()-start)
            rows.append(row)
            print(f'{family} {parameters}: field_dev={dev["macro_f1"]:.3f}', flush=True)
            if dev['macro_f1'] > best:
                best = dev['macro_f1']; selected[family] = row
                joblib.dump(model, MODELS/f'{family}.joblib')
                pd.DataFrame({'image_id': frame.iloc[dev_ids].image_id, 'true': y[dev_ids], 'pred': dev_pred}).to_csv(OUT/f'{family}_field_dev.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT/'classical_search.csv', index=False)
    dump(OUT/'classical_selected.json', selected)
    return selected


def run_experiments(device=None):
    OUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    frame, classes, common_ids = load_data()
    dump(OUT/'protocol.json', dict(config=CONFIG, classes=classes, common_ids=common_ids,
         manifest_sha256=sha(ROOT/'splits/manifest.csv'), core_sha256=sha(__file__),
         python=platform.python_version(), torch=torch.__version__, platform=platform.platform(), device=device))
    classical = train_classical(frame, common_ids)
    images = prepare_images(frame)
    pilot = [train_cnn(frame, images, common_ids, lr=lr, device=device) for lr in CONFIG['learning_rates']]
    lr = max(pilot, key=lambda x:x['field_dev_macro_f1'])['learning_rate']
    rows = list(pilot)
    for augmentation in CONFIG['augmentations']:
        for seed in CONFIG['seeds']:
            rows.append(train_cnn(frame, images, common_ids, seed=seed, augmentation=augmentation, lr=lr, device=device))
    for fraction in CONFIG['fractions'][:-1]:
        for seed in CONFIG['seeds']:
            rows.append(train_cnn(frame, images, common_ids, seed=seed, fraction=fraction, lr=lr, device=device))
    results = pd.DataFrame(rows).drop_duplicates('run_id')
    results.drop(columns='fingerprint').to_csv(OUT/'experiments.csv', index=False)
    ablation = results[results.fraction.eq(1.) & results.learning_rate.eq(lr)]
    ranked = ablation.groupby('augmentation').field_dev_macro_f1.mean().reindex(CONFIG['augmentations'])
    selected_aug = ranked.idxmax()
    # Written before any test predictions: final comparison configuration is now fixed.
    selection = {'learning_rate': lr, 'augmentation': selected_aug, 'criterion': CONFIG['selection_rule'],
                 'augmentation_means_field_dev': ranked.to_dict(), 'classical': classical,
                 'run_ids': ablation[ablation.augmentation.isin(['none', selected_aug])].run_id.tolist()}
    dump(OUT/'selection.json', selection)
    print('Selection frozen:', selection['augmentation'], lr, flush=True)
    evaluate_test(frame, images, common_ids, selection, device)
    return results


def evaluate_test(frame, images, common_ids, selection, device):
    rows = []
    for run_id in selection['run_ids']:
        model = SmallCNN().to(device)
        checkpoint = torch.load(MODELS/f'{run_id}.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        config = json.loads((OUT/'runs'/run_id/'result.json').read_text())
        for split in ['test', 'field_test']:
            ids = frame.index[frame.split.eq(split) & (frame.common_primary | frame.dataset.eq('plantvillage'))].to_numpy()
            prob = predict_cnn(model, images, ids, device)
            save_predictions(frame, ids, prob, run_id, split)
            metrics = evaluate_predictions(frame, ids, prob.argmax(1), common_ids)
            for scope, values in metrics.items():
                rows.append(dict(model='cnn', run_id=run_id, seed=config['seed'], augmentation=config['augmentation'], split=split, scope=scope, **values))
    for family in ['logistic', 'knn']:
        model = joblib.load(MODELS/f'{family}.joblib')
        for split in ['test', 'field_test']:
            ids = frame.index[frame.split.eq(split) & (frame.common_primary | frame.dataset.eq('plantvillage'))].to_numpy()
            with threadpool_limits(limits=4):
                prob = model.predict_proba(frame.iloc[ids][FEATURES].to_numpy(dtype=np.float64))
            assert np.array_equal(model.classes_, np.arange(38))
            save_predictions(frame, ids, prob, family, split)
            for scope, values in evaluate_predictions(frame, ids, prob.argmax(1), common_ids).items():
                rows.append(dict(model=family, run_id=family, seed=-1, augmentation='none', split=split, scope=scope, **values))
    # Majority-class reference is fitted using train only.
    majority = int(frame.loc[frame.split.eq('train'), 'target'].mode().iloc[0])
    for split in ['test', 'field_test']:
        ids = frame.index[frame.split.eq(split) & (frame.common_primary | frame.dataset.eq('plantvillage'))].to_numpy()
        for scope, values in evaluate_predictions(frame, ids, np.full(len(ids), majority), common_ids).items():
            rows.append(dict(model='majority', run_id='majority', seed=-1, augmentation='none', split=split, scope=scope, **values))
    pd.DataFrame(rows).to_csv(OUT/'test_metrics.csv', index=False)


def save_predictions(frame, ids, probabilities, name, split):
    folder = OUT/'predictions'; folder.mkdir(exist_ok=True)
    part = frame.iloc[ids][['image_id', 'path', 'canonical_label', 'group_id', 'target', 'common_primary']].copy()
    part['pred'] = probabilities.argmax(1)
    part['confidence'] = probabilities.max(1)
    part['true_probability'] = probabilities[np.arange(len(part)), part.target.to_numpy()]
    part['nll'] = -np.log(np.clip(part.true_probability, 1e-12, 1))
    part.to_csv(folder/f'{name}_{split}.csv', index=False)


if __name__ == '__main__':
    run_experiments()
