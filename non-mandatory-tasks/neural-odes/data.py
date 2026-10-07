"""Independent high-accuracy simulation; parameter-disjoint trajectory groups."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

PARAMETERS = {'train': [.1, .3, .5, .7, .9], 'validation': [.2, .6], 'test': [.4, .8, 1.1]}
INITIALS = [(-1.8, -.3), (-1.8, .3), (-.8, -.3), (-.8, .3),
            (.8, -.3), (.8, .3), (1.8, -.3), (1.8, .3)]
DT = .1
TRAIN_END = 6.
TEST_END = 18.


def simulate(initial, damping, times):
    # Units chosen so g/L = 1 s^-2. No small-angle approximation.
    def rhs(t, state):
        return [state[1], -damping * state[1] - np.sin(state[0])]
    solution = solve_ivp(rhs, (float(times[0]), float(times[-1])), initial, t_eval=times,
                         method='DOP853', rtol=1e-10, atol=1e-12)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T


def generate():
    result = {}
    for split, parameters in PARAMETERS.items():
        end = TEST_END if split == 'test' else TRAIN_END
        times = np.arange(round(end / DT) + 1) * DT
        trajectories, damping, identities = [], [], []
        for b in parameters:
            for i, initial in enumerate(INITIALS):
                trajectories.append(simulate(initial, b, times))
                damping.append([b]); identities.append(f'{split}:b={b}:initial={i}')
        result[split] = {'states': np.asarray(trajectories, dtype=np.float32),
                         'damping': np.asarray(damping, dtype=np.float32), 'times': times, 'ids': identities}
    return result


def noisy_training(clean, sigma=.05, seed=2027):
    return (clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)).astype(np.float32)


def smooth_training(noisy):
    # Offline denoising of training observations only; no clean target information.
    return savgol_filter(noisy, window_length=9, polyorder=2, axis=1, mode='interp').astype(np.float32)


def metric(predicted, truth):
    if predicted.shape != truth.shape or predicted.shape[-1] != 2 or predicted.size == 0:
        raise ValueError('Nonempty aligned angle/velocity arrays required.')
    if not np.isfinite(predicted).all() or not np.isfinite(truth).all():
        raise ValueError('Nonfinite rollout.')
    error = np.asarray(predicted, dtype=np.float64) - truth
    return {'rmse': float(np.sqrt(np.mean(error ** 2))),
            'angle_rmse': float(np.sqrt(np.mean(error[..., 0] ** 2))),
            'velocity_rmse': float(np.sqrt(np.mean(error[..., 1] ** 2)))}
