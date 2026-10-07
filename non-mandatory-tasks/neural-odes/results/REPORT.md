# Neural ODEs: nonlinear pendulum experiment

## Problem and data

Learn state dynamics z=(angle, angular velocity) for angle_ddot + b*angle_dot + sin(angle)=0. We choose g/L=1 in consistent units and use the full nonlinear sine, not a small-angle linearization. SciPy DOP853 (rtol=1e-10, atol=1e-12) produces independent reference trajectories.

Training damping: 0.1, 0.3, 0.5, 0.7, 0.9; validation: 0.2, 0.6; test: 0.4, 0.8, 1.1. Each has the same eight initial states: angles +/-0.8 and +/-1.8 with velocities +/-0.3. This gives 40/16/24 trajectories. Parameters never cross splits. Initial conditions are intentionally shared: this experiment tests parameter generalization, not unseen-initial-state generalization. Test b=1.1 also lies outside the training parameter range.

Training and validation stop at 6 seconds with dt=0.1; test runs to 18 seconds. Only the exact initial state and known damping enter test prediction. All later predictions feed back autoregressively. No true derivatives, clean targets from the noisy training condition, future validation times, or test targets enter training.

![Varying damping](parameter_trajectories.svg)

## Models and training

The parameter-conditioned Neural ODE maps [angle, velocity, damping] through a 3-32-32-2 tanh MLP to both state derivatives. Explicit differentiable RK4 integrates this learned field; the simulator equations are not embedded in the learned model. The discrete baseline is a 16-unit GRUCell with a learned initial hidden state and residual state output. Both receive the same damping and initial observations. The GRU is tied to the sampled time step; it is not an ODE solver.

Each model receives 400 Adam updates at learning rate 0.003, batch 64, gradient clipping 1.0, with randomly sampled ten-step training windows. Predictions within each window are free-running; there is no per-step teacher forcing. The GRU hidden state resets at the start of each training window and only at the start of each test trajectory. This short-window training versus long-rollout evaluation is an explicit limitation. Raw states are unscaled, so state MSE equally weights angle and angular velocity numerically.

Every 40 updates, evaluate clean 0-6 second validation rollouts and retain the lowest-MSE checkpoint. All five checkpoints are fixed before test evaluation. Seeds: initialization/window sampling 2026, observation noise 2027. Two CPU threads and deterministic PyTorch operations are used. Parameter counts and selected updates are in selection.csv.

## Fixed experiments and results

Five runs: clean Neural ODE, clean GRU, noisy Neural ODE, noisy GRU, and noisy Neural ODE with observation smoothing. Gaussian training noise has standard deviation 0.05 independently in both state coordinates, including window initial states. Both noisy models see the same corruptions. Validation/test remain clean to isolate the effect of training noise.

The single mitigation is a fixed Savitzky-Golay filter (9 samples, degree 2) applied only to noisy training trajectories. It uses no clean reference to fit or choose settings. It is noncausal offline training-data denoising, not an online filter; it may bias dynamics and assumes densely sampled smooth observations. No architecture/hyperparameter sweep was run.

| Model | Test RMSE, (0,6] s | Test RMSE, (6,18] s |
|---|---:|---:|
| node_clean | 0.056359 | 0.021215 |
| gru_clean | 0.112210 | 0.094035 |
| node_noisy | 0.077535 | 0.033011 |
| gru_noisy | 0.191269 | 0.108990 |
| node_smoothed | 0.077424 | 0.027426 |

RMSE pools angle and angular-velocity errors over trajectories and times, excluding the supplied initial state. Lower is better. metrics.csv also separates angle/velocity and interpolation versus out-of-range damping; per_trajectory.csv avoids hiding individual failures.

## Observations

- within_training_time: clean Neural ODE RMSE 0.056359 versus GRU 0.112210; the lower-error model here is Neural ODE. This is a measured result, not an assumed Neural ODE advantage.
- beyond_training_time: clean Neural ODE RMSE 0.021215 versus GRU 0.094035; the lower-error model here is Neural ODE. This is a measured result, not an assumed Neural ODE advantage.
- node: adding training noise changes long-horizon RMSE by +0.011795 (0.021215 to 0.033011). A negative change indicates improvement in this single run; noise is not assumed to always hurt.
- gru: adding training noise changes long-horizon RMSE by +0.014956 (0.094035 to 0.108990). A negative change indicates improvement in this single run; noise is not assumed to always hurt.
- Smoothing changes noisy Neural ODE long-horizon RMSE by -0.005584 (0.033011 to 0.027426). The experiment supports only this fixed-setting, single-seed comparison.
- The simulated curves show faster decay at larger damping, while nonlinear oscillation shape depends on amplitude. Learned rollouts must reproduce decay and phase together; small phase errors can accumulate beyond the observed horizon.

![Error over time](error_by_time.svg)

![Clean angle rollout](clean_rollout_angle.svg)

![Noisy angle rollout](noisy_rollout_angle.svg)

![Noise observations](training_observations.svg)

![Validation curves](validation_learning.svg)

## Limitations

Small synthetic dataset; one split and seed; known damping is supplied at inference; initial states are shared across splits; only observation noise is tested. There is no irregular-sampling, process-noise or real-world experiment. Architecture capacities differ slightly and no uncertainty intervals are estimated. Clean validation is available here, which may not hold for real measurements. RK4 is fixed-step, and the learned field has no enforced energy law. A stable or accurate extrapolation result is not a guarantee outside these tested times, amplitudes and parameters.

## Reproduction and submission

Run reproduce.ps1 from the task directory, or `python -B run.py --output-dir <new-results> --artifacts-dir <external-new-artifacts>`. The script runs tests before the complete fresh experiment. It uses only installed PyTorch, NumPy, SciPy and the Python standard library. GUIDE.md provides the full absolute workspace command. Raw generated arrays, checkpoints and full predictions stay outside Git; configs, metrics, SVG plots and this report are submission artifacts. The official README and completed mandatory tasks are unchanged. No commit or push is performed.
