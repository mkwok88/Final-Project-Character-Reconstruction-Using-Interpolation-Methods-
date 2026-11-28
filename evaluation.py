"""
Evaluate character reconstructions and create comparison tables and graphs.

Run ``python evaluation.py`` to find the downloaded UCI dataset automatically.
Use ``--data PATH`` for another copy or ``--synthetic`` for a small demo.

Procedure for one character:
  1. The full, densely sampled stroke is the ground truth.
  2. Keep only some points (every k-th point).
  3. Rebuild x(t) and y(t) from the kept points with an interpolation method.
  4. Measure the distance between the rebuilt curve and the TRUE points that
     were removed (held-out points).

Errors are divided by the size of the character (diagonal of its bounding
box) so characters of different sizes can be compared; an error of 0.05
means 5% of the character's size.
"""

import argparse
from collections import Counter
from pathlib import Path
import operator

import numpy as np

from linear_interp import reconstruct_linear
from lagrange_interp import reconstruct_lagrange
from cubic_spline import reconstruct_spline

METHODS = {
    "Piecewise linear": reconstruct_linear,
    "Lagrange": reconstruct_lagrange,
    "Cubic spline": reconstruct_spline,
}

K_VALUES = (3, 5, 8, 10, 15, 20)


def _integer(value, name, minimum):
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def every_kth_indices(num_points, k):
    """Indices 0, k, 2k, ... and always the last point."""
    num_points = _integer(num_points, "num_points", 2)
    k = _integer(k, "k", 1)
    idx = np.arange(0, num_points, k)
    if idx[-1] != num_points - 1:
        idx = np.append(idx, num_points - 1)
    return idx


def character_size(x, y):
    """Diagonal of the bounding box, used to normalize errors."""
    return np.hypot(x.max() - x.min(), y.max() - y.min())


def _validate_character(char):
    x, y = np.asarray(char["x"], dtype=float), np.asarray(char["y"], dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError("a character needs matching 1-D x/y arrays with at least 3 points")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("character coordinates must be finite")
    size = character_size(x, y)
    if not np.isfinite(size) or size <= 0:
        raise ValueError("a character must have a finite, positive bounding-box diagonal")
    return x, y, size


def _validate_indices(kept_idx, num_points):
    idx = np.asarray(kept_idx)
    if idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) < 2:
        raise ValueError("kept_idx must contain at least two integer indices")
    if idx[0] != 0 or idx[-1] != num_points - 1 or np.any(np.diff(idx.astype(float)) <= 0):
        raise ValueError("kept_idx must be increasing, unique, and include both endpoints")
    return idx


def reconstruct(char, kept_idx, method):
    """
    Rebuild a character from the points at kept_idx.
    The parameter t is the sample index (the data is sampled at a constant
    rate, so this is proportional to time).
    Returns (x_rec, y_rec) evaluated at every original sample.
    """
    x, y, _ = _validate_character(char)
    kept_idx = _validate_indices(kept_idx, len(x))
    t = np.arange(len(x), dtype=float)
    return METHODS[method](t[kept_idx], x[kept_idx], y[kept_idx], t)


def reconstruction_error(char, kept_idx, method):
    """
    Normalized error at held-out points.
    Returns dict with RMSE and maximum error (both as fraction of char size).
    """
    x, y, size = _validate_character(char)
    kept_idx = _validate_indices(kept_idx, len(x))
    held_out = np.setdiff1d(np.arange(len(x)), kept_idx)
    if not len(held_out):
        raise ValueError("evaluation needs at least one held-out point")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x_rec, y_rec = reconstruct(char, kept_idx, method)
        dist = np.hypot(x_rec[held_out] - x[held_out], y_rec[held_out] - y[held_out]) / size
        if not np.isfinite(dist).all():
            return {"rmse": float("inf"), "max": float("inf")}
        peak = float(dist.max())
        # Scale before squaring so a large, finite polynomial error stays finite.
        rmse = peak * np.sqrt(np.mean((dist / peak) ** 2)) if peak else 0.0
    return {"rmse": float(rmse), "max": peak}


def kept_indices(num_points, k):
    """Choose which points to keep: every k-th point plus the last point."""
    return every_kth_indices(num_points, k)


def summarize_results(sample_rows):
    """Aggregate by method and k; numerical failures remain infinite errors.

    P90 uses the nearest-rank definition, including failures in its denominator.
    Percent kept is the actual average, including the mandatory endpoints.
    """
    groups = {}
    for row in sample_rows:
        groups.setdefault((row["method"], row["k"]), []).append(row)
    summary = []
    for (method, k), group in groups.items():
        rmse = np.array([row["rmse"] for row in group], dtype=float)
        max_error = np.array([row["max_error"] for row in group], dtype=float)
        failed = sum(row["status"] != "ok" for row in group)
        with np.errstate(over="ignore", invalid="ignore"):
            # Scaling avoids overflowing the sum for otherwise finite errors.
            peak = rmse.max()
            mean = float(peak * np.mean(rmse / peak)) if 0 < peak < np.inf else float(peak)
        ordered_rmse = np.sort(rmse)
        ordered_max = np.sort(max_error)
        middle = len(group) // 2

        def median(ordered):
            if len(ordered) % 2:
                return float(ordered[middle])
            return float(ordered[middle - 1] / 2 + ordered[middle] / 2)

        summary.append({
            "method": method,
            "k": k,
            "characters": len(group),
            "valid_characters": len(group) - failed,
            "failed_characters": failed,
            "percent_kept": float(np.mean([row["percent_kept"] for row in group])),
            "median_rmse": median(ordered_rmse),
            "mean_rmse": mean,
            "p90_rmse": float(ordered_rmse[int(np.ceil(0.9 * len(rmse))) - 1]),
            "median_max_error": median(ordered_max),
        })
    return summary


def run_experiment(characters, k_values=K_VALUES, progress=None):
    """Return (summary rows, per-character rows) for every method and budget.

    Each original trajectory is evaluated at the same k values and all three
    methods. Every method uses exactly the same retained and removed points.
    """
    characters = list(characters)
    if not characters:
        raise ValueError("no characters were loaded")
    k_values = tuple(dict.fromkeys(_integer(k, "k", 2) for k in k_values))
    if not k_values:
        raise ValueError("at least one sampling step is required")
    for char in characters:
        _validate_character(char)
    sample_rows = []
    total = len(METHODS) * len(k_values)
    step = 0
    for method in METHODS:
        for k in k_values:
            for sample_index, char in enumerate(characters, start=1):
                n_points = len(char["x"])
                idx = kept_indices(n_points, k)
                error = reconstruction_error(char, idx, method)
                finite = np.isfinite(error["rmse"]) and np.isfinite(error["max"])
                sample_rows.append({
                    "sample_id": char.get("sample_id", sample_index),
                    "label": char["label"],
                    "method": method,
                    "k": k,
                    "n_points": n_points,
                    "n_kept": len(idx),
                    "percent_kept": 100.0 * len(idx) / n_points,
                    "rmse": error["rmse"],
                    "max_error": error["max"],
                    "status": "ok" if finite else "nonfinite",
                })
            step += 1
            if progress:
                progress(step, total, method, k)
    return summarize_results(sample_rows), sample_rows


def find_dataset(data_path=None):
    """Find an explicit file or a standard local copy; never substitute a demo."""
    if data_path is not None:
        candidate = Path(data_path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"dataset does not exist: {candidate}")
        return candidate
    project_dir = Path(__file__).resolve().parent
    candidates = (
        Path.cwd() / "data" / "mixoutALL_shifted.mat",
        project_dir / "data" / "mixoutALL_shifted.mat",
        project_dir / "mixoutALL_shifted.mat",
        Path.home() / "Downloads" / "character+trajectories" / "mixoutALL_shifted.mat",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Cannot find mixoutALL_shifted.mat. Pass --data PATH, put it in data/, "
        "or use --synthetic for a demo."
    )


def print_comparison(rows):
    """Print one compact table per point budget, with errors in percent."""
    print("\nErrors are % of character size (bounding-box diagonal); lower is better.")
    print("Median summarizes typical samples; P90 shows harder samples.")
    for k in sorted({row["k"] for row in rows}):
        group = sorted((row for row in rows if row["k"] == k), key=lambda row: row["median_rmse"])
        print(f"\nKeep every {k}th point | actual points kept: {group[0]['percent_kept']:.2f}%")
        print(f"{'Method':30s} {'Median RMSE':>13s} {'P90 RMSE':>12s} {'Median max':>12s} {'Failed':>8s}")
        print("-" * 80)
        for row in group:
            print(f"{row['method']:30s} {100 * row['median_rmse']:12.4g}% "
                  f"{100 * row['p90_rmse']:11.4g}% {100 * row['median_max_error']:11.4g}% "
                  f"{row['failed_characters']:8d}")


def main(argv=None, on_complete=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--data", help="path to mixoutALL_shifted.mat (auto-detected by default)")
    dataset_group.add_argument("--synthetic", action="store_true", help="explicitly use five synthetic demo letters")
    parser.add_argument("--max-per-letter", type=int, help="limit samples per letter for a faster run")
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES), metavar="K",
                        help="keep every Kth sample (K >= 2); default: 3 5 8 10 15 20")
    parser.add_argument("--primary-k", type=int, default=None,
                        help="sampling step for letter comparisons and examples (default: 10, or first K)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "evaluation_results",
                        help="directory for report, graphs, and CSV files")
    args = parser.parse_args(argv)
    if args.max_per_letter is not None and args.max_per_letter < 1:
        parser.error("--max-per-letter must be positive")
    if any(k < 2 for k in args.k_values):
        parser.error("all --k-values must be at least 2")
    k_values = list(dict.fromkeys(args.k_values))
    primary_k = args.primary_k if args.primary_k is not None else (10 if 10 in k_values else k_values[0])
    if primary_k not in k_values:
        parser.error("--primary-k must be one of --k-values")

    from data_loader import load_uci_characters, synthetic_characters
    try:
        if args.synthetic:
            characters = synthetic_characters()
            source, dataset = "Synthetic demo curves", "Synthetic character demo"
        else:
            mat_path = find_dataset(args.data)
            characters = load_uci_characters(mat_path, args.max_per_letter)
            source, dataset = str(mat_path), "UCI Character Trajectories"
        if not characters:
            raise ValueError("no usable characters were loaded")
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))

    counts = Counter(char["label"] for char in characters)
    print(f"Dataset: {dataset}\nSource: {source}")
    print(f"Loaded {len(characters):,} samples across {len(counts)} letters.")
    print("Samples per letter: " + ", ".join(f"{letter}={count}" for letter, count in sorted(counts.items())))
    print("Evaluating three interpolation methods at " + ", ".join(f"k={k}" for k in k_values) + ".", flush=True)

    def progress(step, total, method, k):
        print(f"  [{step:2d}/{total}] {method}, k={k} complete", flush=True)

    rows, samples = run_experiment(characters, k_values, progress=progress)
    print_comparison(rows)
    from reporting import generate_report
    metadata = {
        "dataset": dataset,
        "source": source,
        "characters": len(characters),
        "letters": len(counts),
        "primary_k": primary_k,
        "k_values": k_values,
    }
    output_dir = args.output_dir.expanduser().resolve()
    print(f"\nCreating report and graphs in {output_dir} ...", flush=True)
    outputs = generate_report(characters, samples, rows, output_dir, metadata)
    for output in outputs:
        print(f"Saved {output}")
    if on_complete is not None:
        on_complete(characters, rows, output_dir, primary_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
