"""Run fixed, CPU-sized Shopee experiments on the complete official training data."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
from matching import (clean_title, image_features, split_components, cosine_blocks,
                      fusion_blocks, evaluate_blocks)

THRESHOLDS = [.3, .4, .5, .6, .7, .8, .9, .95]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def extract(frame, folder, cache):
    if cache.exists():
        loaded = np.load(cache, allow_pickle=False)
        if loaded['images'].tolist() != frame.image.tolist():
            raise ValueError('Cached image list differs from dataset.')
        return {key: loaded[key] for key in loaded.files if key != 'images'}
    unique = {}
    for name in frame.image.unique():
        unique[name] = image_features(folder / name)
        if len(unique) % 5000 == 0:
            print('Images decoded:', len(unique), flush=True)
    values = [unique[name] for name in frame.image]
    data = {name: np.asarray([row[i] for row in values]) for i, name in
            enumerate(['color', 'spatial', 'appearance', 'sha256', 'sizes'])}
    np.savez_compressed(cache, images=frame.image.to_numpy(dtype=str), **data)
    return data


def best(rows):
    return max(rows, key=lambda r: (r['matching_f1'], r['threshold']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--artifacts-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    if args.data_dir.resolve().is_relative_to(repo) or args.artifacts_dir.resolve().is_relative_to(repo):
        parser.error('Data and model/cache artifacts must remain outside the repository.')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be new: preserve completed experiments.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train = pd.read_csv(args.data_dir / 'train.csv', keep_default_na=False)
    public = pd.read_csv(args.data_dir / 'test.csv', keep_default_na=False)
    required = {'posting_id', 'image', 'image_phash', 'title', 'label_group'}
    if set(train.columns) != required or set(public.columns) != required - {'label_group'}:
        raise ValueError('Unexpected official CSV schema.')
    if not train.posting_id.is_unique or (train.label_group.astype(str) == '').any():
        raise ValueError('Invalid posting IDs/group labels.')
    for frame, folder in [(train, 'train_images'), (public, 'test_images')]:
        missing = [name for name in frame.image.unique() if not (args.data_dir / folder / name).is_file()]
        if missing:
            raise ValueError(f'Missing {len(missing)} images: {missing[:3]}')
    visual = extract(train, args.data_dir / 'train_images', args.artifacts_dir / 'training_features.npz')
    public_visual = extract(public, args.data_dir / 'test_images', args.artifacts_dir / 'public_features.npz')
    split = split_components(train, visual['sha256'])
    groups = train.groupby('label_group').size()
    title_length = train.title.map(lambda s: len(clean_title(s).split()))
    audit = {'training_rows': len(train), 'public_test_rows': len(public), 'product_groups': len(groups),
             'unique_image_filenames': int(train.image.nunique()), 'unique_image_sha256': len(set(visual['sha256'])),
             'duplicate_title_rows': int(train.title.map(clean_title).duplicated().sum()),
             'empty_fields': {c: int((train[c].astype(str).str.strip() == '').sum()) for c in train},
             'group_size_summary': groups.describe().to_dict(), 'title_word_summary': title_length.describe().to_dict(),
             'image_dimensions_min': visual['sizes'].min(0).tolist(),
             'image_dimensions_max': visual['sizes'].max(0).tolist(),
             'splits': {s: {'rows': len(ix), 'groups': int(train.iloc[ix].label_group.nunique())} for s, ix in split.items()},
             'missing_or_corrupt_images': 0, 'split_seed': 2026,
             'split_protocol': '60/20/20 of shuffled connected components: label group plus exact image SHA256 and normalized title duplicates'}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert not set(train.iloc[split[a]].label_group) & set(train.iloc[split[b]].label_group)
        assert not set(visual['sha256'][split[a]]) & set(visual['sha256'][split[b]])
        assert not set(train.iloc[split[a]].title.map(clean_title)) & set(train.iloc[split[b]].title.map(clean_title))
    dump(args.output_dir / 'Part_A/results/data_audit.json', audit)
    table(args.output_dir / 'Part_A/results/group_sizes.csv', [{'size': int(k), 'groups': int(v)} for k, v in groups.value_counts().sort_index().items()])
    table(args.output_dir / 'Part_A/results/title_lengths.csv', [{'words': int(k), 'listings': int(v)} for k, v in title_length.value_counts().sort_index().items()])
    dump(args.artifacts_dir / 'split_posting_ids.json', {s: train.iloc[ix].posting_id.tolist() for s, ix in split.items()})
    representations = {}
    public_representations = {}
    definitions = {'word': {'analyzer': 'word', 'ngram_range': (1, 1)},
                   'word_bigram': {'analyzer': 'word', 'ngram_range': (1, 2)},
                   'character': {'analyzer': 'char_wb', 'ngram_range': (3, 5)}}
    dimensions = {}
    for name, parameters in definitions.items():
        vectorizer = TfidfVectorizer(**parameters, preprocessor=clean_title, lowercase=False,
                                     max_features=30000, min_df=2, sublinear_tf=True, dtype=np.float32)
        vectorizer.fit(train.iloc[split['train']].title)
        representations[name] = vectorizer.transform(train.title)
        public_representations[name] = vectorizer.transform(public.title)
        joblib.dump(vectorizer, args.artifacts_dir / (name + '_tfidf.joblib'))
        dimensions[name] = len(vectorizer.vocabulary_)
    for name in ['color', 'spatial', 'appearance']:
        representations[name] = visual[name]
        public_representations[name] = public_visual[name]
        dimensions[name] = visual[name].shape[1]
    print('Splits:', audit['splits'], 'dimensions:', dimensions, flush=True)
    selections, validation_rows, evaluation_rows, detailed = {}, [], [], {}
    validation = train.iloc[split['validation']]
    for name, features in representations.items():
        rows, _, _, _ = evaluate_blocks(cosine_blocks(features[split['validation']]), validation.label_group, THRESHOLDS)
        for row in rows:
            row.update(model=name, split='validation')
        validation_rows.extend(rows)
        selections[name] = best(rows)
        print('Validation', name, selections[name], flush=True)
    text_name = max(definitions, key=lambda name: selections[name]['matching_f1'])
    image_name = max(['color', 'spatial', 'appearance'], key=lambda name: selections[name]['matching_f1'])
    fusion = {'fusion_equal': (.5, False), 'fusion_text75': (.75, False), 'fusion_hash': (.5, True)}
    for name, (weight, use_hash) in fusion.items():
        rows, _, _, _ = evaluate_blocks(fusion_blocks(representations[text_name][split['validation']],
            representations[image_name][split['validation']], validation.image_phash, weight, use_hash), validation.label_group, THRESHOLDS)
        for row in rows:
            row.update(model=name, split='validation')
        validation_rows.extend(rows)
        selections[name] = best(rows)
    final_name = max(fusion, key=lambda name: selections[name]['matching_f1'])
    config = {'seed': 2026, 'text_model': text_name, 'image_model': image_name, 'final_model': final_name,
              'dimensions': dimensions, 'threshold_grid': THRESHOLDS, 'selected': selections,
              'fusion': {k: {'text_weight': w, 'phash_override': h} for k, (w, h) in fusion.items()}}
    dump(args.output_dir / 'Final/results/selection.json', config)
    # Freeze all configurations/thresholds before one final test pass per comparison.
    test = train.iloc[split['test']].reset_index(drop=True)
    for name in list(representations) + list(fusion):
        threshold = selections[name]['threshold']
        if name in fusion:
            scores = fusion_blocks(representations[text_name][split['test']], representations[image_name][split['test']],
                                   test.image_phash, *fusion[name])
        else:
            scores = cosine_blocks(representations[name][split['test']])
        rows, predicted, errors, neighbors = evaluate_blocks(scores, test.label_group, [threshold], threshold)
        rows[0].update(model=name, split='test')
        evaluation_rows.extend([selections[name], rows[0]])
        dump(args.artifacts_dir / (name + '_test_matches.json'), predicted)
        detailed[name] = {'errors': errors, 'neighbors': neighbors}
        print('Test', name, rows[0], flush=True)
    self_rows = []
    for name in ['validation', 'test']:
        frame = train.iloc[split[name]]
        size = frame.groupby('label_group').label_group.transform('size').to_numpy()
        self_rows.append({'model': 'self_only', 'split': name, 'matching_f1': float(np.mean(2 / (1 + size))),
                          'pair_precision': 0., 'pair_recall': 0., 'pair_f1': 0., 'listings': len(frame)})
    evaluation_rows += self_rows
    for part, names in [('Part_B', list(definitions)), ('Part_C', ['color', 'spatial', 'appearance']),
                        ('Final', [text_name, image_name] + list(fusion))]:
        table(args.output_dir / part / 'results/metrics.csv', [r for r in evaluation_rows if r['model'] in names + ['self_only']])
        table(args.output_dir / part / 'results/thresholds.csv', [r for r in validation_rows if r['model'] in names])
    dump(args.output_dir / 'Final/results/error_indices.json', detailed)
    dump(args.artifacts_dir / 'test_gallery.json', test.to_dict(orient='records'))
    # Public test has no labels: format-valid predictions, never claim a score.
    weight, use_hash = fusion[final_name]
    scores = list(fusion_blocks(public_representations[text_name], public_representations[image_name], public.image_phash, weight, use_hash))[0][1]
    predicted = scores >= selections[final_name]['threshold']
    np.fill_diagonal(predicted, True)
    table(args.output_dir / 'Final/results/submission.csv', [{'posting_id': p, 'matches': ' '.join(public.posting_id[predicted[i]])} for i, p in enumerate(public.posting_id)])
    import sklearn, scipy, PIL
    dump(args.output_dir / 'Final/results/run_manifest.json', {'runtime_seconds': time.perf_counter() - started,
         'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
         'scipy': scipy.__version__, 'pillow': PIL.__version__, 'device': 'CPU', 'blas_threads': 2,
         'data_sha256': {f: hashlib.sha256((args.data_dir / f).read_bytes()).hexdigest() for f in ['train.csv', 'test.csv', 'sample_submission.csv']},
         'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
         'note': 'Representation and threshold selection use validation only; image descriptors have no learned weights.'})
    from reporting import build
    build(args.data_dir, args.output_dir, args.artifacts_dir, train, test, audit, config, detailed)
    print('Completed:', args.output_dir, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
