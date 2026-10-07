"""Small explicit representations, duplicate-safe splits and matching metrics."""
import hashlib
import io
import re
import unicodedata
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.preprocessing import normalize


def clean_title(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value)).casefold()).strip()


def image_features(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as original:
        size = original.size
        image = ImageOps.exif_transpose(original).convert('RGB').resize((64, 64))
        hsv = np.asarray(image.convert('HSV'))
        hist = np.concatenate([np.histogram(hsv[:, :, c], bins=16, range=(0, 256))[0]
                               for c in range(3)]).astype('float32')
        spatial = np.asarray(image.resize((4, 4)), dtype='float32').ravel() / 255
        gray = np.asarray(image.convert('L').resize((32, 32)), dtype='float32') / 255
        frequency = dctn(gray, norm='ortho')[:8, :8].ravel()[1:]
    def unit(x):
        return x / max(float(np.linalg.norm(x)), 1e-12)
    h, s, f = unit(hist), unit(spatial), unit(frequency)
    return (h, unit(np.concatenate([h, s])), unit(np.concatenate([h, s, f])),
            hashlib.sha256(raw).hexdigest(), size)


def split_components(frame, hashes, seed=2026):
    """Keep product groups AND exact image/title duplicates within one split."""
    groups = frame.label_group.astype(str).tolist()
    parent = {g: g for g in groups}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for keys in (hashes, frame.title.map(clean_title).tolist()):
        seen = {}
        for g, key in zip(groups, keys):
            if not key:
                continue
            if key in seen:
                union(g, seen[key])
            else:
                seen[key] = g
    components = np.array([find(g) for g in groups])
    unique = np.array(sorted(set(components)))
    np.random.default_rng(seed).shuffle(unique)
    if len(unique) < 5:
        raise ValueError('Too few independent components for three splits.')
    a, b = int(.6 * len(unique)), int(.8 * len(unique))
    return {name: np.flatnonzero(np.isin(components, subset)) for name, subset in
            [('train', unique[:a]), ('validation', unique[a:b]), ('test', unique[b:])]}


def matching_metrics(predicted, truth):
    """Macro per-listing set F1 includes self; pair precision/recall exclude self."""
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    overlap = (predicted & truth).sum(axis=1)
    counts, actual = predicted.sum(axis=1), truth.sum(axis=1)
    return float(np.mean(2 * overlap / (counts + actual)))


def evaluate_blocks(score_blocks, labels, thresholds, keep_threshold=None):
    """Consume query x gallery score blocks; never build a full similarity matrix."""
    labels = np.asarray(labels)
    n = len(labels)
    totals = {float(t): np.zeros(4, dtype=np.float64) for t in thresholds}
    predictions, examples = [], {'tp': [], 'fp': [], 'fn': []}
    neighbors = []
    chosen_queries = set(np.linspace(0, n - 1, min(4, n), dtype=int))
    for start, scores in score_blocks:
        stop = start + len(scores)
        truth = labels[start:stop, None] == labels[None, :]
        diagonal = np.arange(start, stop)
        for threshold in thresholds:
            predicted = scores >= threshold
            predicted[np.arange(len(scores)), diagonal] = True
            hit = (predicted & truth).sum(1)
            count, actual = predicted.sum(1), truth.sum(1)
            totals[float(threshold)] += [np.sum(2 * hit / (count + actual)),
                                       np.sum(hit - 1), np.sum(count - 1), np.sum(actual - 1)]
            if keep_threshold is not None and threshold == keep_threshold:
                predictions.extend([np.flatnonzero(row).tolist() for row in predicted])
                nonself = np.ones_like(truth)
                nonself[np.arange(len(scores)), diagonal] = False
                for key, mask in [('tp', predicted & truth & nonself),
                                  ('fp', predicted & ~truth), ('fn', ~predicted & truth)]:
                    if len(examples[key]) < 5:
                        for i, j in zip(*np.where(mask)):
                            if start + i < j:
                                examples[key].append([int(start + i), int(j), float(scores[i, j])])
                                if len(examples[key]) >= 5:
                                    break
        for i in range(len(scores)):
            if start + i in chosen_queries:
                ranking = np.argsort(-scores[i], kind='stable')
                ranking = [int(j) for j in ranking if j != start + i][:4]
                neighbors.append({'query': start + i, 'neighbors': ranking})
    rows = []
    for threshold, (f1_sum, tp, positive, actual) in totals.items():
        precision = tp / positive if positive else 0.
        recall = tp / actual if actual else 0.
        rows.append({'threshold': threshold, 'matching_f1': f1_sum / n,
                     'pair_precision': precision, 'pair_recall': recall,
                     'pair_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.,
                     'false_positive_directed_pairs': int(positive - tp),
                     'false_negative_directed_pairs': int(actual - tp), 'listings': n})
    return rows, predictions, examples, neighbors


def cosine_blocks(features, block_size=256):
    for start in range(0, len(features) if isinstance(features, np.ndarray) else features.shape[0], block_size):
        values = features[start:start + block_size] @ features.T
        yield start, values.toarray() if hasattr(values, 'toarray') else values


def fusion_blocks(text, image, phashes, weight=.5, use_hash=False, block_size=256):
    phashes = np.asarray(phashes)
    for (start, text_score), (_, image_score) in zip(cosine_blocks(text, block_size), cosine_blocks(image, block_size)):
        scores = weight * text_score + (1 - weight) * image_score
        if use_hash:
            equal = phashes[start:start + len(scores), None] == phashes[None, :]
            equal &= phashes[start:start + len(scores), None] != ''
            scores[equal] = 1.
        yield start, scores
