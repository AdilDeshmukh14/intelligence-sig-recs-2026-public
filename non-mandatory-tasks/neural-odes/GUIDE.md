# Neural ODEs - submission guide

The original README.md is unchanged. The completed experiment report is in **results/REPORT.md**, alongside all metric tables, configurations and plots. This task uses only Python's standard library and the already installed PyTorch, NumPy and SciPy; no packages were installed.

## Reproduce the full experiment

From the repository root in PowerShell (supply explicit external output paths on a fresh checkout):

```powershell
& './non-mandatory-tasks/neural-odes/reproduce.ps1'
```

This runs all tests, generates fresh synthetic data, trains all five models from random initialization, selects checkpoints with validation only, evaluates their long-horizon test rollouts, and generates CSV/JSON results, SVG plots and REPORT.md. Defaults create timestamped results and model/data directories under external workspace work/. The current report is a copy of the recorded run, not overwritten by reproduction.

Portable equivalent, from this task directory:

```text
python -B test_ode.py
python -B run.py --output-dir /external/new-ode-results --artifacts-dir /external/new-ode-artifacts
```

The PowerShell wrapper accepts `-PythonPath`, `-OutputDirectory` and `-ArtifactsDirectory`. Both output directories must be empty/new. It never installs dependencies. Use a Python environment already containing the versions recorded in results/run_manifest.json. Exact cross-platform bitwise equality is not promised; seeds and deterministic algorithms control this recorded CPU run.

## Files and responsibilities

- data.py: independent DOP853 reference simulator, fixed parameter partitions, observation corruption, smoothing and rollout metrics.
- model.py: learned parameter-conditioned vector field, explicit differentiable RK4, and discrete-time residual GRU.
- run.py: fixed configurations, training-only window sampling, checkpoint selection, final evaluation and artifact saving.
- reporting.py: reproducible SVG plots and report generated from actual metrics.
- test_ode.py: solver accuracy, numerical gradient check, parameter/time isolation, reference energy decay, rollout shapes/metrics, reproducible noise/smoothing and tiny-data learning.
- reproduce.ps1: tests followed by a complete fresh experiment.
- results/: report, config, data audit, checkpoint selections, per-model histories, per-trajectory/group metrics, error-by-time table, plots and runtime/source hashes.

Raw trajectories, noisy observations, checkpoints and full predictions are kept outside Git in the artifact directory. The official task does not require committing these tensors; reproduce.ps1 regenerates them. The recorded workspace run uses work/ode-artifacts and work/ode-results.

## Fixed experimental scope

The physical system is the nonlinear damped pendulum with g/L=1 and varied damping. Model inputs are state and known damping; the Neural ODE learns both derivatives, rather than being given the pendulum equation. RK4 has fixed dt=0.1. The GRU also receives damping and predicts state increments autoregressively. Model sizes, optimizer, seeds, window length and budgets are recorded in config.json; no tuning sweep is performed.

The five runs are NODE/GRU with clean observations, NODE/GRU with identical Gaussian-corrupted training observations, and NODE with fixed offline smoothing of those same corrupted observations. Validation and test references remain clean; using clean validation is an explicit controlled-experiment assumption. The mitigation uses no clean training reference, although clean simulation truth is used afterward to quantify observation corruption. Noise is observation noise, not stochastic process noise.

Training/validation end at 6 seconds. Test forecasts extend to 18 seconds without true-state resets. Report errors separately within and beyond the training time range, and separately for held-out damping within the training range versus b=1.1 outside it. The initial-condition grid is shared; damping sets are disjoint. No claim of unseen-initial-condition generalization is made.

## Reading the results

Lower RMSE is better. State RMSE pools both coordinates numerically; angle and velocity RMSE are also reported separately. The supplied initial point is excluded. Training loss is a short-window MSE, whereas validation loss is a full-trajectory MSE, so they should not be compared as identical quantities. Model selection uses the latter. Negative effects or a stronger GRU result are legitimate observations, not reasons to tune against test data.

The plots are standalone SVGs requiring no plotting package. They show parameter variation, the first training observation/noise example, clean and noisy angle/velocity rollouts for a fixed first test trajectory, aggregate test error over time, and validation learning curves. The vertical line at six seconds separates the observed training duration from temporal extrapolation. Per-trajectory metrics cover every test trajectory, avoiding reliance on a single attractive plot.

## Attribution and limits

The nonlinear system, varied-parameter split and required experiments follow the local official README. Standard numerical tools: SciPy solve_ivp/DOP853 and Savitzky-Golay filtering; standard neural primitives: PyTorch Linear, Tanh, GRUCell and Adam. RK4 and experiment orchestration are implemented directly. No pretrained model, downloaded dataset, packaged Neural ODE pipeline or external solution code is used.

This is a small controlled simulation with one seed, dense regular observations and known parameters. It is not a real-world forecasting benchmark. The denoiser uses nearby future observations within a training trajectory, so it is suitable for offline training preprocessing, not an online inference claim. Its settings were fixed before test evaluation. Mandatory tasks and official instructions are not modified; no commit or push is performed.
