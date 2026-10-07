"""Portable SVG plots and Markdown report using only the standard library/NumPy."""
import csv
from html import escape
import numpy as np

COLORS = ['#2364aa', '#d1495b', '#178653', '#a06b00', '#784bb1', '#333333']


def plot(path, title, xlabel, ylabel, series, boundary=None):
    xmin = min(float(np.min(x)) for _, x, _ in series); xmax = max(float(np.max(x)) for _, x, _ in series)
    ymin = min(float(np.min(y)) for _, _, y in series); ymax = max(float(np.max(y)) for _, _, y in series)
    margin = max((ymax - ymin) * .07, .001); ymin -= margin; ymax += margin
    def point(x, y):
        return 90 + (x - xmin) / max(xmax - xmin, 1e-12) * 720, 380 - (y - ymin) / (ymax - ymin) * 300
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="550" viewBox="0 0 1000 550">',
             '<rect width="1000" height="550" fill="white"/>', '<g font-family="Arial,sans-serif" font-size="14" fill="#222">',
             f'<text x="35" y="30" font-size="21">{escape(title)}</text>']
    for tick in np.linspace(ymin, ymax, 6):
        _, y = point(xmin, tick)
        parts += [f'<path d="M90 {y:.2f} H810" stroke="#ddd"/>', f'<text x="10" y="{y+5:.2f}">{tick:.3g}</text>']
    for tick in np.linspace(xmin, xmax, 7):
        x, _ = point(tick, ymin)
        parts.append(f'<text x="{x-10:.2f}" y="405">{tick:.3g}</text>')
    if boundary is not None:
        x, _ = point(boundary, ymin)
        parts += [f'<path d="M{x:.2f} 75 V380" stroke="#444" stroke-dasharray="6 5"/>',
                  f'<text x="{x+5:.2f}" y="66">training duration ends</text>']
    for i, (name, xs, ys) in enumerate(series):
        points = ' '.join(f'{point(float(x),float(y))[0]:.2f},{point(float(x),float(y))[1]:.2f}' for x, y in zip(xs, ys))
        color = COLORS[i % len(COLORS)]
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
        lx, ly = 50 + (i % 3) * 320, 475 + (i // 3) * 30
        parts += [f'<path d="M{lx} {ly} h25" stroke="{color}" stroke-width="3"/>',
                  f'<text x="{lx+32}" y="{ly+5}">{escape(name)}</text>']
    parts += [f'<text x="390" y="438">{escape(xlabel)}</text>', f'<text x="90" y="54">{escape(ylabel)}</text>', '</g></svg>']
    path.write_text('\n'.join(parts), encoding='utf-8')


def build(output, data, predictions, noisy, smoothed, rows, selection, config):
    train, test = data['train'], data['test']
    # Same initial condition, different damping; no favorable trajectory selection.
    plot(output/'parameter_trajectories.svg', 'Simulated nonlinear pendulum: varying damping', 'Time (s)', 'Angle (rad)',
         [(f"b={train['damping'][i,0]:.1f}", train['times'], train['states'][i,:,0]) for i in [0, 8, 16, 24, 32]])
    plot(output/'training_observations.svg', 'Noise and offline smoothing: first training trajectory', 'Time (s)', 'Angle (rad)',
         [('clean reference', train['times'], train['states'][0,:,0]), ('noisy observations', train['times'], noisy[0,:,0]),
          ('smoothed observations', train['times'], smoothed[0,:,0])])
    for filename, names in [('clean_rollout', ['node_clean', 'gru_clean']),
                            ('noisy_rollout', ['node_noisy', 'gru_noisy', 'node_smoothed'])]:
        for component, label in [(0, 'angle'), (1, 'velocity')]:
            plot(output/f'{filename}_{label}.svg', f'{filename.replace("_", " ")}: first test trajectory, b=0.4', 'Time (s)', label,
                 [('reference', test['times'], test['states'][0,:,component])] +
                 [(name, test['times'], predictions[name][0,:,component]) for name in names], boundary=6.)
    error_series = []
    for name, values in predictions.items():
        error = np.sqrt(np.mean((values[:,1:] - test['states'][:,1:]) ** 2, axis=(0,2)))
        error_series.append((name, test['times'][1:], error))
    plot(output/'error_by_time.svg', 'Test rollout error across all 24 held-out trajectories', 'Time (s)', 'State RMSE', error_series, boundary=6.)
    history_series = []
    for name in predictions:
        with (output/f'{name}_history.csv').open() as handle:
            history = list(csv.DictReader(handle))
        history_series.append((name, np.array([float(r['step']) for r in history]),
                               np.array([float(r['validation_rollout_mse']) for r in history])))
    plot(output/'validation_learning.svg', 'Checkpoint selection: parameter-disjoint validation rollouts', 'Optimizer updates', 'Validation MSE', history_series)
    aggregate = {(r['model'], r['horizon']): r for r in rows if r['parameter_subset'] == 'all'}
    lines = ['# Neural ODEs: nonlinear pendulum experiment', '', '## Problem and data', '',
             'Learn state dynamics z=(angle, angular velocity) for angle_ddot + b*angle_dot + sin(angle)=0. We choose g/L=1 in consistent units and use the full nonlinear sine, not a small-angle linearization. SciPy DOP853 (rtol=1e-10, atol=1e-12) produces independent reference trajectories.', '',
             'Training damping: 0.1, 0.3, 0.5, 0.7, 0.9; validation: 0.2, 0.6; test: 0.4, 0.8, 1.1. Each has the same eight initial states: angles +/-0.8 and +/-1.8 with velocities +/-0.3. This gives 40/16/24 trajectories. Parameters never cross splits. Initial conditions are intentionally shared: this experiment tests parameter generalization, not unseen-initial-state generalization. Test b=1.1 also lies outside the training parameter range.', '',
             'Training and validation stop at 6 seconds with dt=0.1; test runs to 18 seconds. Only the exact initial state and known damping enter test prediction. All later predictions feed back autoregressively. No true derivatives, clean targets from the noisy training condition, future validation times, or test targets enter training.', '',
             '![Varying damping](parameter_trajectories.svg)', '', '## Models and training', '',
             'The parameter-conditioned Neural ODE maps [angle, velocity, damping] through a 3-32-32-2 tanh MLP to both state derivatives. Explicit differentiable RK4 integrates this learned field; the simulator equations are not embedded in the learned model. The discrete baseline is a 16-unit GRUCell with a learned initial hidden state and residual state output. Both receive the same damping and initial observations. The GRU is tied to the sampled time step; it is not an ODE solver.', '',
             'Each model receives 400 Adam updates at learning rate 0.003, batch 64, gradient clipping 1.0, with randomly sampled ten-step training windows. Predictions within each window are free-running; there is no per-step teacher forcing. The GRU hidden state resets at the start of each training window and only at the start of each test trajectory. This short-window training versus long-rollout evaluation is an explicit limitation. Raw states are unscaled, so state MSE equally weights angle and angular velocity numerically.', '',
             'Every 40 updates, evaluate clean 0-6 second validation rollouts and retain the lowest-MSE checkpoint. All five checkpoints are fixed before test evaluation. Seeds: initialization/window sampling 2026, observation noise 2027. Two CPU threads and deterministic PyTorch operations are used. Parameter counts and selected updates are in selection.csv.', '',
             '## Fixed experiments and results', '',
             'Five runs: clean Neural ODE, clean GRU, noisy Neural ODE, noisy GRU, and noisy Neural ODE with observation smoothing. Gaussian training noise has standard deviation 0.05 independently in both state coordinates, including window initial states. Both noisy models see the same corruptions. Validation/test remain clean to isolate the effect of training noise.', '',
             'The single mitigation is a fixed Savitzky-Golay filter (9 samples, degree 2) applied only to noisy training trajectories. It uses no clean reference to fit or choose settings. It is noncausal offline training-data denoising, not an online filter; it may bias dynamics and assumes densely sampled smooth observations. No architecture/hyperparameter sweep was run.', '',
             '| Model | Test RMSE, (0,6] s | Test RMSE, (6,18] s |', '|---|---:|---:|']
    for name in config['experiments']:
        lines.append(f"| {name} | {aggregate[name,'within_training_time']['rmse']:.6f} | {aggregate[name,'beyond_training_time']['rmse']:.6f} |")
    lines += ['', 'RMSE pools angle and angular-velocity errors over trajectories and times, excluding the supplied initial state. Lower is better. metrics.csv also separates angle/velocity and interpolation versus out-of-range damping; per_trajectory.csv avoids hiding individual failures.', '', '## Observations', '']
    for kind in ['within_training_time', 'beyond_training_time']:
        n, g = aggregate['node_clean',kind]['rmse'], aggregate['gru_clean',kind]['rmse']
        lines.append(f'- {kind}: clean Neural ODE RMSE {n:.6f} versus GRU {g:.6f}; the lower-error model here is {"Neural ODE" if n < g else "GRU"}. This is a measured result, not an assumed Neural ODE advantage.')
    for prefix in ['node', 'gru']:
        a, b = aggregate[prefix+'_clean','beyond_training_time']['rmse'], aggregate[prefix+'_noisy','beyond_training_time']['rmse']
        lines.append(f'- {prefix}: adding training noise changes long-horizon RMSE by {b-a:+.6f} ({a:.6f} to {b:.6f}). A negative change indicates improvement in this single run; noise is not assumed to always hurt.')
    a, b = aggregate['node_noisy','beyond_training_time']['rmse'], aggregate['node_smoothed','beyond_training_time']['rmse']
    lines.append(f'- Smoothing changes noisy Neural ODE long-horizon RMSE by {b-a:+.6f} ({a:.6f} to {b:.6f}). The experiment supports only this fixed-setting, single-seed comparison.')
    lines += ['- The simulated curves show faster decay at larger damping, while nonlinear oscillation shape depends on amplitude. Learned rollouts must reproduce decay and phase together; small phase errors can accumulate beyond the observed horizon.', '',
              '![Error over time](error_by_time.svg)', '', '![Clean angle rollout](clean_rollout_angle.svg)', '',
              '![Noisy angle rollout](noisy_rollout_angle.svg)', '', '![Noise observations](training_observations.svg)', '',
              '![Validation curves](validation_learning.svg)', '', '## Limitations', '',
              'Small synthetic dataset; one split and seed; known damping is supplied at inference; initial states are shared across splits; only observation noise is tested. There is no irregular-sampling, process-noise or real-world experiment. Architecture capacities differ slightly and no uncertainty intervals are estimated. Clean validation is available here, which may not hold for real measurements. RK4 is fixed-step, and the learned field has no enforced energy law. A stable or accurate extrapolation result is not a guarantee outside these tested times, amplitudes and parameters.', '',
              '## Reproduction and submission', '',
              'Run reproduce.ps1 from the task directory, or `python -B run.py --output-dir <new-results> --artifacts-dir <external-new-artifacts>`. The script runs tests before the complete fresh experiment. It uses only installed PyTorch, NumPy, SciPy and the Python standard library. GUIDE.md provides the full absolute workspace command. Raw generated arrays, checkpoints and full predictions stay outside Git; configs, metrics, SVG plots and this report are submission artifacts. The official README and completed mandatory tasks are unchanged. No commit or push is performed.', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
