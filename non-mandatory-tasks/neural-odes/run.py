"""One fixed five-run experiment. No external datasets or optional packages."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import scipy
import torch
from data import generate, noisy_training, smooth_training, metric, PARAMETERS, INITIALS, DT, TRAIN_END, TEST_END
from model import NeuralODE, DiscreteGRU

CONFIG = {'seed': 2026, 'noise_seed': 2027, 'noise_sigma': .05, 'steps': 400, 'batch_size': 64,
          'window_steps': 10, 'validation_every': 40, 'learning_rate': .003, 'gradient_clip': 1.,
          'optimizer': 'Adam', 'threads': 2, 'dt': DT, 'train_end': TRAIN_END, 'test_end': TEST_END,
          'parameters': PARAMETERS, 'initial_states': INITIALS, 'g_over_L': 1.,
          'smoothing': {'window': 9, 'polynomial_order': 2},
          'validation': 'Clean parameter-disjoint full 0-6 second rollouts; no test selection',
          'experiments': ['node_clean', 'gru_clean', 'node_noisy', 'gru_noisy', 'node_smoothed']}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def save_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def seed():
    np.random.seed(CONFIG['seed']); torch.manual_seed(CONFIG['seed'])
    torch.set_num_threads(CONFIG['threads']); torch.use_deterministic_algorithms(True)


def fit(name, observations, damping, validation, artifacts, output):
    seed()
    model = DiscreteGRU() if name.startswith('gru') else NeuralODE()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    rng = np.random.default_rng(CONFIG['seed'])
    x = torch.from_numpy(observations)
    b = torch.from_numpy(damping)
    val = torch.from_numpy(validation['states']); vb = torch.from_numpy(validation['damping'])
    history = []; best = float('inf'); best_state = None; best_step = 0
    started = time.perf_counter(); loss_sum = 0.
    for step in range(1, CONFIG['steps'] + 1):
        model.train()
        ids = rng.integers(0, len(x), CONFIG['batch_size'])
        starts = rng.integers(0, x.shape[1] - CONFIG['window_steps'], CONFIG['batch_size'])
        offsets = starts[:, None] + np.arange(CONFIG['window_steps'] + 1)[None, :]
        targets = x[ids[:, None], offsets]
        optimizer.zero_grad()
        prediction = model(targets[:, 0], b[ids], CONFIG['window_steps'], DT)
        loss = (prediction[:, 1:] - targets[:, 1:]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training loss: {name}, step {step}')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'])
        optimizer.step(); loss_sum += loss.item()
        if step % CONFIG['validation_every'] == 0:
            model.eval()
            with torch.no_grad():
                validation_mse = (model(val[:, 0], vb, val.shape[1] - 1, DT)[:, 1:] - val[:, 1:]).square().mean().item()
            history.append({'step': step, 'training_window_mse': loss_sum / CONFIG['validation_every'],
                            'validation_rollout_mse': validation_mse})
            loss_sum = 0.
            if validation_mse < best:
                best = validation_mse; best_step = step; best_state = copy.deepcopy(model.state_dict())
            print(name, step, 'validation_mse', round(validation_mse, 6), flush=True)
    if best_state is None:
        raise ValueError('No finite validation checkpoint.')
    model.load_state_dict(best_state); model.eval()
    torch.save(model.state_dict(), artifacts / (name + '.pt'))
    save_csv(output / (name + '_history.csv'), history)
    return model, {'model': name, 'selected_step': best_step, 'validation_mse': best,
                   'parameters': sum(p.numel() for p in model.parameters()),
                   'training_seconds': time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--artifacts-dir', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    if args.artifacts_dir.resolve().is_relative_to(repo):
        parser.error('Keep model/data artifacts outside the repository.')
    for p in [args.output_dir, args.artifacts_dir]:
        if p.exists() and any(p.iterdir()):
            parser.error(f'Preserving existing files: {p}; use a new directory.')
        p.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    save_json(args.output_dir / 'config.json', CONFIG)
    data = generate()
    noisy = noisy_training(data['train']['states'], CONFIG['noise_sigma'], CONFIG['noise_seed'])
    smoothed = smooth_training(noisy)
    np.savez_compressed(args.artifacts_dir / 'trajectories.npz',
                        **{f'{s}_{k}': v for s, values in data.items() for k, v in values.items() if k != 'ids'},
                        noisy_train=noisy, smoothed_train=smoothed)
    save_json(args.output_dir / 'data_audit.json', {'split_counts': {s: len(d['states']) for s, d in data.items()},
         'parameters': PARAMETERS, 'all_parameter_intersections_empty': all(not set(PARAMETERS[a]) & set(PARAMETERS[b])
              for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]),
         'same_initial_condition_grid_across_splits': True,
         'training_times_max': float(data['train']['times'][-1]), 'validation_times_max': float(data['validation']['times'][-1]),
         'test_times_max': float(data['test']['times'][-1]),
         'noisy_observation_rmse': metric(noisy, data['train']['states'])['rmse'],
         'smoothed_observation_rmse': metric(smoothed, data['train']['states'])['rmse']})
    trained, selection = {}, []
    for name in CONFIG['experiments']:
        observations = smoothed if name.endswith('smoothed') else noisy if name.endswith('noisy') else data['train']['states']
        trained[name], row = fit(name, observations, data['train']['damping'], data['validation'], args.artifacts_dir, args.output_dir)
        selection.append(row)
    save_csv(args.output_dir / 'selection.csv', selection)
    # All models selected before the untouched long-horizon test evaluation.
    truth = data['test']['states']; b = data['test']['damping']
    initial = torch.from_numpy(truth[:, 0]); damping = torch.from_numpy(b)
    cutoff = round(TRAIN_END / DT)
    predictions, rows, individual, errors = {}, [], [], []
    for name, model in trained.items():
        with torch.no_grad():
            prediction = model(initial, damping, truth.shape[1] - 1, DT).numpy()
        predictions[name] = prediction
        for subset, mask in [('all', np.ones(len(b), dtype=bool)), ('unseen_interpolation', b[:, 0] < 1.), ('unseen_extrapolation', b[:, 0] > 1.)]:
            for horizon, span in [('within_training_time', slice(1, cutoff + 1)), ('beyond_training_time', slice(cutoff + 1, None))]:
                rows.append({'model': name, 'parameter_subset': subset, 'horizon': horizon, 'trajectories': int(mask.sum()),
                             **metric(prediction[mask, span], truth[mask, span])})
        for i, identifier in enumerate(data['test']['ids']):
            for horizon, span in [('within_training_time', slice(1, cutoff + 1)), ('beyond_training_time', slice(cutoff + 1, None))]:
                individual.append({'model': name, 'trajectory': identifier, 'damping': float(b[i, 0]), 'horizon': horizon,
                                   **metric(prediction[i, span], truth[i, span])})
        for i, t in enumerate(data['test']['times'][1:], 1):
            errors.append({'model': name, 'time': float(t), **metric(prediction[:, i], truth[:, i])})
    np.savez_compressed(args.artifacts_dir / 'test_predictions.npz', **predictions)
    save_csv(args.output_dir / 'metrics.csv', rows); save_csv(args.output_dir / 'per_trajectory.csv', individual)
    save_csv(args.output_dir / 'error_by_time.csv', errors)
    from reporting import build
    build(args.output_dir, data, predictions, noisy, smoothed, rows, selection, CONFIG)
    save_json(args.output_dir / 'run_manifest.json', {'python': platform.python_version(), 'torch': torch.__version__,
         'numpy': np.__version__, 'scipy': scipy.__version__, 'device': 'CPU', 'total_seconds': time.perf_counter() - started,
         'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}})
    print('COMPLETE', args.output_dir, 'seconds', round(time.perf_counter() - started, 2), flush=True)


if __name__ == '__main__':
    main()
