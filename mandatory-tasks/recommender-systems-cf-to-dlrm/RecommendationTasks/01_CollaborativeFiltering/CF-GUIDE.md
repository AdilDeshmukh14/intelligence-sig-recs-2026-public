# Collaborative filtering: first implementation

This is a **held-out-rating prediction experiment, not a simulation of future recommendation behavior**. It compares our own user-neighborhood CF and biased matrix factorization on identical splits. No pretrained weights or end-to-end recommender implementation is used. The official recruitment READMEs are unchanged.

## Problem and dataset

Predict an observed but held-out 1–5 star movie rating from user and movie IDs. MovieLens 100K supports both required approaches, is small enough for CPU experiments, and supplies an established held-out split. The advertising data is not used.

- Publisher: [GroupLens](https://grouplens.org/datasets/movielens/100k/).
- Archive: https://files.grouplens.org/datasets/movielens/ml-100k.zip
- Terms and format: https://files.grouplens.org/datasets/movielens/ml-100k/README
- SHA256: `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`.
- Each tab-separated row is `user_id, item_id, rating, timestamp`. IDs are identifiers, not ordered numerical features. Timestamp is retained in input but not used by the models.
- The preparation step extracts only `u1.base`, `u1.test`, and the publisher README. Movie titles and user demographics are unnecessary.
- Raw archive, extracted files, and any derived rating copies stay outside the repository. The downloader rejects a data directory inside this repository. Do not redistribute the dataset without the publisher's separate permission. Acknowledge GroupLens and Harper & Konstan (2015), *The MovieLens Datasets: History and Context*.

## Preparation and evaluation protocol

Use the official 80,000-row `u1.base` as source training data. Within each user, sample the nearest integer to 10% of their rows for validation, retaining at least one training observation. Seed: **2026**. This produces **71,953 training, 8,047 validation, and 20,000 test** rows. The official `u1.test` is not rewritten, filtered, or resplit.

Validate four finite integer columns, positive IDs, ratings in 1–5, duplicate pairs, and pair overlap across all splits. Fail clearly rather than silently repairing invalid records. Check unseen IDs and report their row counts. Integrity inspection of test inputs is allowed; test prediction errors are not computed until configurations have been selected and recorded.

ID maps, global/user means, rating matrices, similarities, and learned parameters use training only. Missing interactions remain unobserved: **no zero-rating imputation and no negative sampling**. Zero entries in the internal centered matrix are computational padding accompanied by an explicit observation mask, not training targets.

RMSE is the model-selection criterion; MAE and evaluation count are also reported. Predictions are not clipped to 1–5. No train+validation refit is done. Each selected method receives one final test evaluation per complete run; unselected trials receive no test score. A requested reproduction necessarily recomputes the same final evaluation, and must not become test-driven tuning.

The CF README does not prescribe a metric. The parent README's binary CTR metrics do not directly apply to these continuous star predictions; this implementation uses RMSE/MAE and records that interpretation explicitly.

## Method A: user-neighborhood CF

Let `mean[u]` be user u's training mean and `x[u,i] = r[u,i] - mean[u]` for observed ratings. Compute cosine similarity on the intersection C of items rated by both users:

`s(u,v) = sum_C x[u,j] x[v,j] / sqrt(sum_C x[u,j]^2 * sum_C x[v,j]^2)`.

Require at least **two co-rated items**. A zero denominator yields zero similarity; exclude self-similarity and nonpositive similarities. To predict item i, select up to k most similar users who rated i:

`prediction(u,i) = mean[u] + sum_v s(u,v)*(r[v,i]-mean[v]) / sum_v s(u,v)`.

Tune **k in {5,10,20}** on validation only. Fewer than k neighbors is valid; if none are available, return the target user's training mean. Unknown user returns global mean; unknown item with a known user returns user mean. Report fallback count and fraction over all evaluation rows. Ties are resolved deterministically by sorted training user IDs.

There is no optimizer or backpropagation here. Fitting means calculating training statistics and similarities. Restricting overlap to two items makes the implementation simple but can admit unreliable similarities; no shrinkage or additional overlap search is included in this first version.

## Method B: biased matrix factorization

`prediction(u,i) = mu + b[u] + c[i] + dot(P[u], Q[i])`.

`mu` is the fixed training mean. P and Q are user/item embedding tables, initialized independently from a normal distribution with mean zero and standard deviation 0.1. Biases start at zero. All arithmetic is NumPy float64 on CPU. There are no hidden layers, activation functions, or pretrained components.

For batch B, minimize:

`L = mean_B [0.5*(prediction-rating)^2 + lambda/2*(||P[u]||² + ||Q[i]||² + b[u]² + c[i]²)]`.

This is **per-observed-example regularization**: frequent IDs contribute the penalty more often. It is not uniform once-per-epoch regularization of every table row. The exact choice is deliberately visible in the loss and gradients.

For error `e = prediction-rating`, the per-example derivatives before batch averaging are:

- `dP[u] = e*Q[i] + lambda*P[u]`
- `dQ[i] = e*P[u] + lambda*Q[i]`
- `db[u] = e + lambda*b[u]`
- `dc[i] = e + lambda*c[i]`

Divide by batch size, sum contributions for repeated IDs, then apply `parameter -= learning_rate * gradient`. All gradients use old parameter values. `np.add.at` is important: ordinary advanced-index assignment would mishandle repeated IDs. The fixed global mean and IDs receive no gradients. Nonparticipating rows receive no update in that batch.

Unknown user/item: retain any known bias and the global mean, but omit the dot product. If both are unknown, predict the global mean. Never index embedding row -1 as an unknown-ID substitute.

### Training procedure and experiment budget

1. Shuffle training examples each epoch using a dedicated deterministic generator.
2. Forward lookup, dot product and biases produce a prediction.
3. Calculate half squared error plus L2 penalty.
4. Compute the analytical backward gradients above.
5. Apply plain SGD, learning rate **0.01**, batch size **256**, no momentum.
6. Evaluate validation RMSE/MAE without updates after each epoch.
7. Save the lowest-validation-RMSE parameter snapshot in memory; stop after **20 non-improving epochs**, with a hard cap of **300 epochs**.
8. Restore the best snapshot before comparing configurations or evaluating test.

Four predeclared trials: `(dimension, lambda) = (16,0.01), (8,0.01), (32,0.01), (16,0.0)`. The first is the requested starting configuration. The last isolates regularization at dimension 16. Shared seeds and splits make the dimension-16 regularization comparison controlled; differently sized embeddings are not element-for-element matched across dimensions. No learning-rate search is performed.

The logged training loss is a sample-weighted average of losses immediately before each batch update; it is not the final checkpoint's full training loss. It includes L2, so compare it across regularization settings with care. Each history records epoch, loss, validation RMSE/MAE, learning rate, dimension, regularization, batch size, and cumulative runtime.

### Numerical walkthrough

With one latent coordinate, `mu=3, P=0.2, Q=0.5, b=c=0`, and true rating 4, prediction is 3.1, error is -0.9, and half squared error is 0.405. Temporarily ignoring regularization, gradients are `dP=-0.45, dQ=-0.18, db=dc=-0.9`. At learning rate 0.1 (chosen only for this illustration), the updated values are `P=0.245, Q=0.518, b=c=0.09`. Prediction becomes **3.30691**. This exact arithmetic and the regularized gradients are tested in `test_cf.py`.

The shared user vector affects predictions for that user's other movies, and the shared movie vector affects other users. This is how fitting individual ratings can generalize to unseen pairs.

## Results and reproducibility

See [results/RESULTS.md](results/RESULTS.md) for comparison tables and plots, and [REVIEW-NOTES.md](REVIEW-NOTES.md) for interpretation. CSVs retain full precision. `data_audit.json` records input hashes, split counts, training distributions, sparsity and coverage. `environment.json` records the actual Python/NumPy versions, CPU/platform, seeds, run command, script hash, epoch cap, patience and runtime.

Python 3.12 with NumPy 2.3.5 is sufficient; no PyTorch or plotting package is required. Install the pinned requirement in your chosen environment with `python -m pip install -r requirements.txt`. SVG plots are generated by the script, and can be opened in a browser. No trained weights are stored in Git; rerunning reproduces them.

From this task folder, with Python available:

```powershell
python -B test_cf.py
python -B run_cf.py --data-dir 'C:\path\outside\repository\movielens' --download --output-dir 'C:\cf-results-new'
```

Use an unused output directory: the script refuses to overwrite an existing run. Without `--download`, it requires the verified archive to already exist. Supply an external dataset parent through `--data-dir` (or `-DataDirectory` in the launcher). Recorded environment paths are provenance only. Archive download needs internet; a cached-archive run does not.

Audit correction: `reproduce.ps1` now puts timestamped results in the workspace's external `work/` folder to avoid Windows path-length failures. Use `-OutputDirectory` to select another short writable output path; use `-PythonPath` and `-DataDirectory` on a different checkout/machine. The example output path above is illustrative and must be writable.

Tests cover finite-difference verification of all gradient types with regularization and repeated IDs, SGD accumulation, the numerical walkthrough, neighborhood similarity/prediction/fallback, unknown-ID MF behavior, and deterministic split/mapping behavior. They use synthetic examples, never the final test data.

## Limitations and interview preparation

- Understand the distinction between a missing rating and a negative preference.
- Explain why IDs select embeddings rather than act as numeric features.
- Derive each gradient and explain batch averaging, repeated-ID accumulation, and the learning rate.
- Explain why MF shares statistical strength through factors while neighborhood CF uses observed similarity directly.
- Explain why small-overlap cosine similarities can be unreliable, and why cold start requires fallbacks.
- Explain regularization, overfitting, validation selection and test isolation.
- Recognize that a low rating RMSE does not establish good top-k recommendations or user satisfaction.
- Random splits do not measure future behavior, drift, exposure bias or new-user deployment performance.
- Dense user-user similarities scale quadratically; this implementation is suitable for MovieLens 100K, not production scale.
- Plain SGD with batch-averaged sparse updates can learn slowly. A capped run is not proof of convergence or an architecture's best possible performance.
- Single-seed comparisons have uncertainty. Do not interpret tiny differences as robust improvements.

The recruitment asks candidates to understand every submitted line. Review the equations, numerical example, training loop and experimental limitations before treating this first version as a final submission.
