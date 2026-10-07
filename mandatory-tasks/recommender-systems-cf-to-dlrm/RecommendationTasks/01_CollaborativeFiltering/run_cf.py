"""Own user-neighbor CF and biased MF; no recommender package or pretrained weights.

Run --help for data preparation and experiment options. Only NumPy is required.
"""

import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import sys
import time
import urllib.request
import zipfile

import numpy as np


SOURCE = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ARCHIVE_SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_data(data_dir, download=False):
    """Keep both archive and extracted data in the explicitly supplied external directory."""
    repo = Path(__file__).resolve().parents[4]
    if data_dir == repo or repo in data_dir.parents:
        raise ValueError("Choose --data-dir OUTSIDE the recruitment repository.")
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "ml-100k.zip"
    if download and not archive.exists():
        partial = archive.with_suffix(".partial")
        urllib.request.urlretrieve(SOURCE, partial)
        if sha256(partial) != ARCHIVE_SHA256:
            raise ValueError("Official archive checksum changed; inspect it before proceeding.")
        partial.replace(archive)
    if not archive.exists():
        raise FileNotFoundError(f"Missing {archive}. Run with --download to obtain the official archive.")
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive checksum mismatch; refusing unverified input.")
    # Extract only needed files and the publisher's documentation. Never overwrite changed data.
    with zipfile.ZipFile(archive) as zipped:
        for name in ("README", "u1.base", "u1.test"):
            payload = zipped.read(f"ml-100k/{name}")
            destination = data_dir / "ml-100k" / name
            destination.parent.mkdir(exist_ok=True)
            if destination.exists() and destination.read_bytes() != payload:
                raise ValueError(f"Existing extracted file was modified: {destination}")
            if not destination.exists():
                destination.write_bytes(payload)
    return data_dir / "ml-100k"


def read_ratings(path):
    rows = np.loadtxt(path, dtype=np.float64, delimiter="\t", ndmin=2)
    if rows.shape[1] != 4 or not np.isfinite(rows).all():
        raise ValueError(f"{path}: expected four finite columns with no missing values.")
    if not np.equal(rows, np.floor(rows)).all():
        raise ValueError(f"{path}: expected integer IDs, ratings and timestamps.")
    rows = rows.astype(np.int64)
    if np.any(rows[:, :2] < 1) or np.any((rows[:, 2] < 1) | (rows[:, 2] > 5)):
        raise ValueError(f"{path}: invalid IDs or ratings outside 1..5.")
    if len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError(f"{path}: duplicate user-item pairs; explicit resolution is required.")
    return rows


def pair_keys(rows):
    return set(map(tuple, rows[:, :2].tolist()))


def split_validation(source_train, seed):
    rng = np.random.default_rng(seed)
    is_validation = np.zeros(len(source_train), dtype=bool)
    for user in np.unique(source_train[:, 0]):
        indices = np.flatnonzero(source_train[:, 0] == user)
        # Nearest integer to 10%, but always leave at least one training rating.
        count = min(len(indices) - 1, max(1, int(np.floor(0.1 * len(indices) + 0.5))))
        if count > 0:
            is_validation[rng.choice(indices, count, replace=False)] = True
    return source_train[~is_validation], source_train[is_validation]


def id_maps(train):
    return ({int(v): n for n, v in enumerate(np.unique(train[:, 0]))},
            {int(v): n for n, v in enumerate(np.unique(train[:, 1]))})


def encode(rows, users, items):
    return (np.array([users.get(int(v), -1) for v in rows[:, 0]]),
            np.array([items.get(int(v), -1) for v in rows[:, 1]]),
            rows[:, 2].astype(np.float64))


def metrics(actual, predicted):
    if len(actual) == 0 or not np.isfinite(predicted).all():
        raise ValueError("Empty evaluation or nonfinite prediction.")
    error = predicted - actual
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))), "n": len(actual)}


class UserNeighbors:
    """Centered cosine on co-rated items, not cosine over padded missing entries."""

    def __init__(self, train_encoded, n_users, n_items, min_common=2):
        user, item, rating = train_encoded
        self.global_mean = float(rating.mean())
        self.user_means = np.bincount(user, weights=rating) / np.bincount(user)
        self.observed = np.zeros((n_users, n_items), dtype=bool)
        self.observed[user, item] = True
        self.centered = np.zeros((n_users, n_items), dtype=np.float64)
        self.centered[user, item] = rating - self.user_means[user]
        mask = self.observed.astype(np.float64)
        co_count = mask @ mask.T
        numerator = self.centered @ self.centered.T
        # [u,v] is sum of u's squared centered ratings on items ALSO rated by v.
        squared_on_common = (self.centered ** 2) @ mask.T
        denominator = np.sqrt(squared_on_common * squared_on_common.T)
        self.similarity = np.divide(numerator, denominator,
                                    out=np.zeros_like(numerator), where=denominator > 0)
        self.similarity[co_count < min_common] = 0
        np.fill_diagonal(self.similarity, 0)
        self.similarity = np.clip(self.similarity, -1, 1)
        # Stable sorting makes tied neighbors deterministic.
        self.neighbor_order = np.argsort(-self.similarity, axis=1, kind="stable")

    def predict(self, user, item, k):
        prediction = np.empty(len(user))
        fallback = np.zeros(len(user), dtype=bool)
        for row, (u, i) in enumerate(zip(user, item)):
            prediction[row] = self.global_mean if u < 0 else self.user_means[u]
            if u < 0 or i < 0:
                fallback[row] = True
                continue
            candidates = self.neighbor_order[u]
            usable = (self.similarity[u, candidates] > 0) & self.observed[candidates, i]
            neighbors = candidates[usable][:k]
            if not len(neighbors):
                fallback[row] = True
                continue
            weights = self.similarity[u, neighbors]
            prediction[row] += weights @ self.centered[neighbors, i] / weights.sum()
        return prediction, fallback


class MatrixFactorization:
    def __init__(self, n_users, n_items, dimension, global_mean, seed):
        rng = np.random.default_rng(seed)
        self.user_embedding = rng.normal(0, 0.1, (n_users, dimension))
        self.item_embedding = rng.normal(0, 0.1, (n_items, dimension))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        self.global_mean = global_mean  # Fixed training mean, not a learned parameter.

    def predict(self, user, item):
        prediction = np.full(len(user), self.global_mean, dtype=np.float64)
        known_user, known_item = user >= 0, item >= 0
        both = known_user & known_item
        prediction[known_user] += self.user_bias[user[known_user]]
        prediction[known_item] += self.item_bias[item[known_item]]
        prediction[both] += np.sum(self.user_embedding[user[both]] *
                                   self.item_embedding[item[both]], axis=1)
        return prediction

    def parameters(self):
        return (self.user_embedding, self.item_embedding, self.user_bias, self.item_bias)

    def batch_loss_and_gradients(self, user, item, rating, regularization):
        # FORWARD: IDs select embedding rows; their dot product predicts compatibility.
        p, q = self.user_embedding[user], self.item_embedding[item]
        b, c = self.user_bias[user], self.item_bias[item]
        prediction = self.global_mean + b + c + np.sum(p * q, axis=1)
        error = prediction - rating
        penalty = np.sum(p * p + q * q, axis=1) + b * b + c * c
        loss = np.mean(0.5 * error ** 2 + 0.5 * regularization * penalty)

        # BACKWARD: chain rule. These are analytical gradients, calculated from OLD values.
        # The 1/batch_size factor differentiates the mean loss (not the sum).
        count = len(user)
        dp = (error[:, None] * q + regularization * p) / count
        dq = (error[:, None] * p + regularization * q) / count
        db = (error + regularization * b) / count
        dc = (error + regularization * c) / count
        return float(loss), (dp, dq, db, dc)

    def sgd_update(self, user, item, gradients, learning_rate):
        # SGD: theta <- theta - learning_rate * gradient.
        # add.at accumulates repeated user/item IDs correctly within the same batch.
        dp, dq, db, dc = gradients
        np.add.at(self.user_embedding, user, -learning_rate * dp)
        np.add.at(self.item_embedding, item, -learning_rate * dq)
        np.add.at(self.user_bias, user, -learning_rate * db)
        np.add.at(self.item_bias, item, -learning_rate * dc)


def train_mf(train, validation, n_users, n_items, config, seed, max_epochs, patience):
    model = MatrixFactorization(n_users, n_items, config["dimension"], float(train[2].mean()), seed)
    rng = np.random.default_rng(seed + 1)
    best_rmse, best_epoch, stale_epochs = float("inf"), 0, 0
    best_parameters = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(train[0]))
        accumulated_loss = 0.0
        for start in range(0, len(order), config["batch_size"]):
            batch = order[start:start + config["batch_size"]]
            user, item, rating = (column[batch] for column in train)
            loss, gradients = model.batch_loss_and_gradients(user, item, rating, config["regularization"])
            model.sgd_update(user, item, gradients, config["learning_rate"])
            accumulated_loss += loss * len(batch)
        validation_metrics = metrics(validation[2], model.predict(*validation[:2]))
        if not np.isfinite(accumulated_loss):
            raise ValueError("Training diverged; inspect the configuration.")
        history.append({"epoch": epoch, "training_loss": accumulated_loss / len(order),
                        "validation_rmse": validation_metrics["rmse"],
                        "validation_mae": validation_metrics["mae"], **config,
                        "runtime_seconds": time.perf_counter() - started})
        # Select the actual lowest validation RMSE; patience counts non-improving epochs.
        if validation_metrics["rmse"] < best_rmse:
            best_rmse, best_epoch, stale_epochs = validation_metrics["rmse"], epoch, 0
            best_parameters = [parameter.copy() for parameter in model.parameters()]
        else:
            stale_epochs += 1
        if epoch == 1 or epoch % 50 == 0:
            print(f"MF dim={config['dimension']} reg={config['regularization']} epoch={epoch}: "
                  f"validation RMSE={validation_metrics['rmse']:.5f}", flush=True)
        if stale_epochs >= patience:
            break
    for parameter, best in zip(model.parameters(), best_parameters):
        parameter[:] = best
    return model, history, best_epoch, time.perf_counter() - started


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def line_plot(path, title, series, x_label, y_label):
    """Small standalone SVG plots keep the runtime dependency to NumPy alone."""
    colors = ["#1565c0", "#d84315", "#2e7d32", "#7b1fa2"]
    values = [value for _, _, ys in series for value in ys]
    xmin = min(min(xs) for _, xs, _ in series)
    xmax = max(max(xs) for _, xs, _ in series)
    ymin, ymax = min(values), max(values)
    margin = max((ymax - ymin) * 0.08, 0.005)
    ymin, ymax = ymin - margin, ymax + margin
    def xy(x, y):
        return 80 + 600 * (x - xmin) / max(xmax - xmin, 1), 330 - 260 * (y - ymin) / (ymax - ymin)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="480" viewBox="0 0 820 480">',
             '<rect width="820" height="480" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="13" fill="#222">',
             f'<text x="40" y="30" font-size="19">{html.escape(title)}</text>']
    for value in np.linspace(ymin, ymax, 5):
        _, y = xy(xmin, value)
        parts.extend([f'<path d="M80 {y} H680" stroke="#ddd"/>',
                      f'<text x="20" y="{y+4}">{value:.3f}</text>'])
    for value in np.linspace(xmin, xmax, 5):
        x, _ = xy(value, ymin)
        parts.append(f'<text x="{x-10}" y="350">{value:.0f}</text>')
    parts.extend([f'<text x="320" y="375">{html.escape(x_label)}</text>',
                  f'<text x="80" y="58">{html.escape(y_label)}</text>'])
    for index, (name, xs, ys) in enumerate(series):
        color = colors[index % len(colors)]
        points = " ".join(f"{xy(x,y)[0]:.2f},{xy(x,y)[1]:.2f}" for x, y in zip(xs, ys))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        if len(xs) < 10:
            for x, y in zip(xs, ys):
                a, b = xy(x, y)
                parts.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
        parts.append(f'<text x="80" y="{403+index*19}" fill="{color}">{html.escape(name)}</text>')
    path.write_text("\n".join(parts + ["</g></svg>"]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="External folder containing ml-100k.zip")
    parser.add_argument("--download", action="store_true", help="Download official ZIP if absent")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("Epochs and patience must be positive.")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory is not empty. Choose a new one to preserve the existing run.")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data = prepare_data(args.data_dir.resolve(), args.download)
    source_train = read_ratings(data / "u1.base")
    # Test rows are inspected for integrity/coverage only, never used for model selection.
    test_rows = read_ratings(data / "u1.test")
    if len(source_train) != 80000 or len(test_rows) != 20000:
        raise ValueError("Expected official u1.base/u1.test sizes of 80,000/20,000.")
    train_rows, validation_rows = split_validation(source_train, args.seed)
    for first, second in ((train_rows, validation_rows), (train_rows, test_rows), (validation_rows, test_rows)):
        if pair_keys(first) & pair_keys(second):
            raise ValueError("User-item overlap between splits.")
    users, items = id_maps(train_rows)
    train, validation, test = [encode(rows, users, items) for rows in (train_rows, validation_rows, test_rows)]
    audit = {"source": SOURCE, "archive_sha256": ARCHIVE_SHA256,
             "file_sha256": {name: sha256(data / name) for name in ("u1.base", "u1.test")},
             "seed": args.seed, "missing_values": 0, "duplicate_pairs": 0, "overlapping_pairs": 0,
             "training_users": len(users), "training_items": len(items),
             "training_density": len(train_rows) / (len(users) * len(items)),
             "global_mean": float(train[2].mean()), "splits": {}}
    for name, encoded in zip(("train", "validation", "test"), (train, validation, test)):
        u, i, r = encoded
        audit["splits"][name] = {"rows": len(r), "unknown_user_rows": int((u < 0).sum()),
                                 "unknown_item_rows": int((i < 0).sum())}
    # EDA uses training ratings; no test-distribution analysis informs decisions.
    audit["training_rating_counts"] = {str(r): int((train[2] == r).sum()) for r in range(1, 6)}
    for label, ids in (("user", train[0]), ("item", train[1])):
        counts = np.bincount(ids)
        audit[f"training_{label}_interaction_count"] = {"min": int(counts.min()),
            "median": float(np.median(counts)), "max": int(counts.max())}
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Split sizes: train={len(train[0])}, validation={len(validation[0])}, test={len(test[0])}", flush=True)

    experiments = []
    neighbor_started = time.perf_counter()
    neighbors = UserNeighbors(train, len(users), len(items), min_common=2)
    neighbor_fit_seconds = time.perf_counter() - neighbor_started
    for k in (5, 10, 20):
        prediction_started = time.perf_counter()
        predicted, fallback = neighbors.predict(*validation[:2], k)
        experiments.append({"method": "UserNeighbors", "k": k, "min_common": 2,
                            **metrics(validation[2], predicted),
                            "fallback_count": int(fallback.sum()), "fallback_fraction": float(fallback.mean()),
                            "runtime_seconds": neighbor_fit_seconds + time.perf_counter() - prediction_started})
    best_neighbor = min(experiments, key=lambda row: row["rmse"])

    histories, models = {}, {}
    # Four trials, fixed in advance. Shared seeds/splits; no test-driven search.
    for dimension, regularization in ((16, 0.01), (8, 0.01), (32, 0.01), (16, 0.0)):
        config = {"dimension": dimension, "regularization": regularization,
                  "learning_rate": 0.01, "batch_size": 256}
        name = f"mf_d{dimension}_l2_{regularization}"
        model, history, best_epoch, runtime = train_mf(train, validation, len(users), len(items),
                                                       config, args.seed, args.max_epochs, args.patience)
        histories[name], models[name] = history, model
        write_csv(output / f"{name}_history.csv", history)
        experiments.append({"method": "MatrixFactorization", "run": name, **config,
                            **metrics(validation[2], model.predict(*validation[:2])),
                            "best_epoch": best_epoch, "epochs_run": len(history), "runtime_seconds": runtime})
    best_mf = min((row for row in experiments if row["method"] == "MatrixFactorization"), key=lambda row: row["rmse"])
    selected = {"neighbor_k": best_neighbor["k"], "mf_run": best_mf["run"],
                "mf_best_epoch": best_mf["best_epoch"], "criterion": "lowest validation RMSE",
                "test_evaluations_per_selected_method": 1}
    # Persist selection BEFORE looking at test prediction errors.
    (output / "selected_configuration.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    write_csv(output / "validation_experiments.csv", experiments)

    results = []
    selected_model = models[best_mf["run"]]
    for split_name, encoded in (("validation", validation), ("test", test)):
        for name in ("GlobalMean", "UserNeighbors", "MatrixFactorization"):
            prediction_started = time.perf_counter()
            fallback = None
            if name == "GlobalMean":
                prediction = np.full(len(encoded[2]), train[2].mean())
            elif name == "UserNeighbors":
                prediction, fallback = neighbors.predict(*encoded[:2], best_neighbor["k"])
            else:
                prediction = selected_model.predict(*encoded[:2])
            results.append({"split": split_name, "method": name, **metrics(encoded[2], prediction),
                            "fallback_count": int(fallback.sum()) if fallback is not None else "",
                            "fallback_fraction": float(fallback.mean()) if fallback is not None else "",
                            "prediction_seconds": time.perf_counter() - prediction_started})
    write_csv(output / "comparison.csv", results)
    environment = {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                   "processor": platform.processor(), "logical_cpus": os.cpu_count(), "device": "CPU; NumPy float64",
                   "seed": args.seed, "max_epochs": args.max_epochs, "patience": args.patience,
                   "command": subprocess_command(), "script_sha256": sha256(__file__),
                   "total_runtime_seconds": time.perf_counter() - started}
    (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    line_plot(output / "mf_validation.svg", "MF validation RMSE by epoch",
              [(name, [h["epoch"] for h in hist], [h["validation_rmse"] for h in hist]) for name, hist in histories.items()],
              "Epoch", "RMSE (lower is better)")
    line_plot(output / "mf_training_loss.svg", "MF mean training objective (includes regularization)",
              [(name, [h["epoch"] for h in hist], [h["training_loss"] for h in hist]) for name, hist in histories.items()],
              "Epoch", "Online batch-averaged loss")
    line_plot(output / "neighbors.svg", "Neighborhood size: validation only",
              [("UserNeighbors", [r["k"] for r in experiments[:3]], [r["rmse"] for r in experiments[:3]])],
              "Maximum neighbors", "Validation RMSE")
    line_plot(output / "comparison.svg", "Selected methods: held-out rating prediction",
              [(split, [1, 2, 3], [r["rmse"] for r in results if r["split"] == split]) for split in ("validation", "test")],
              "1: global mean   2: neighbors   3: matrix factorization", "RMSE")
    line_plot(output / "rating_distribution.svg", "Training rating distribution",
              [("Observed ratings only", list(range(1, 6)), [audit["training_rating_counts"][str(r)] for r in range(1, 6)])],
              "Stars", "Count")
    report = ["# Recorded experiment results", "", "Generated by run_cf.py; consult CF-GUIDE.md for methods and interpretation.", "",
              f"Seed: {args.seed}. Train/validation/test: {len(train[0])}/{len(validation[0])}/{len(test[0])}.",
              f"Selected: neighbors k={best_neighbor['k']}; {best_mf['run']}, epoch {best_mf['best_epoch']}.", "",
              "| Split | Method | RMSE | MAE | N | Neighbor fallback |", "|---|---|---:|---:|---:|---:|"]
    for row in results:
        fallback_text = f"{row['fallback_fraction']:.2%}" if row["fallback_fraction"] != "" else "—"
        report.append(f"| {row['split']} | {row['method']} | {row['rmse']:.6f} | {row['mae']:.6f} | {row['n']} | {fallback_text} |")
    report += ["", "## Validation experiments", "", "| Configuration | RMSE | MAE | Seconds | Best epoch |", "|---|---:|---:|---:|---:|"]
    for row in experiments:
        label = row.get("run", f"neighbors k={row.get('k')}")
        report.append(f"| {label} | {row['rmse']:.6f} | {row['mae']:.6f} | {row['runtime_seconds']:.2f} | {row.get('best_epoch', '—')} |")
    report += ["", "Only the selected configurations receive test scores. No train+validation refit is performed.",
               "", "![Comparison](comparison.svg)", "![Neighborhood experiment](neighbors.svg)",
               "![MF validation](mf_validation.svg)", "![MF training](mf_training_loss.svg)",
               "![Training ratings](rating_distribution.svg)", "",
               "Exact configurations and runtimes are in the CSV files; data checks and hardware/software are in the JSON files."]
    (output / "RESULTS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    print(f"Completed in {environment['total_runtime_seconds']:.1f}s; results: {output}", flush=True)


def subprocess_command():
    import subprocess
    return subprocess.list2cmdline([sys.executable, *sys.argv])


if __name__ == "__main__":
    main()
