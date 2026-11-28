"""
Run the dataset evaluation, reports, and the original PDF figure exports.

Usage
-----
    python main.py                                  # auto-detect the real dataset
    python main.py --data data/mixoutALL_shifted.mat   # real UCI dataset
    python main.py --data data/mixoutALL_shifted.mat --max-per-letter 30
    python main.py --synthetic                       # synthetic test letters
"""

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "character-reconstruction-matplotlib"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import K_VALUES, METHODS, kept_indices, reconstruct

def run_experiment(characters):
    """Return summary rows using the shared three-method evaluation."""
    from evaluation import run_experiment as evaluate

    rows, _ = evaluate(characters, K_VALUES)
    return rows


def save_table(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({key: (f"{v:.6g}" if isinstance(v, float) else v) for key, v in r.items()})


def plot_error_vs_points(rows, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in METHODS:
        sub = [r for r in rows if r["method"] == method]
        ax.plot([r["percent_kept"] for r in sub], [r["median_rmse"] for r in sub],
                marker="o", label=method)
    ax.set_xlabel("Points kept (% of original)")
    ax.set_ylabel("Median RMSE (fraction of character size)")
    ax.set_yscale("log")
    ax.set_title("Reconstruction error vs. number of points kept")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _draw_reconstruction(ax, char, idx, x_rec, y_rec, title):
    """Original stroke, reconstruction and kept points on one set of axes."""
    ax.plot(char["x"], char["y"], color="0.7", lw=3, label="Original")
    ax.plot(x_rec, y_rec, lw=1.5, label="Reconstruction")
    ax.plot(char["x"][idx], char["y"][idx], "k.", ms=6, label="Kept points")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    # Lagrange can blow up far outside the letter; keep the view on the letter
    pad = 0.3 * max(np.ptp(char["x"]), np.ptp(char["y"]))
    ax.set_xlim(char["x"].min() - pad, char["x"].max() + pad)
    ax.set_ylim(char["y"].min() - pad, char["y"].max() + pad)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    if (not np.isfinite(x_rec).all() or not np.isfinite(y_rec).all()
            or np.any((x_rec < xmin) | (x_rec > xmax) | (y_rec < ymin) | (y_rec > ymax))):
        ax.text(0.5, 0.98, "Curve extends outside the view", transform=ax.transAxes,
                ha="center", va="top", fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})


def plot_example(char, k, path):
    """Original character vs. the three reconstructions from the same points."""
    idx = kept_indices(len(char["x"]), k)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, method in zip(axes, METHODS):
        x_rec, y_rec = reconstruct(char, idx, method)
        _draw_reconstruction(ax, char, idx, x_rec, y_rec, method)
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(f"Letter '{char['label']}', every {k}th point ({len(idx)}/{len(char['x'])} points kept)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_runge(char, k_few, k_many, path):
    """
    Runge's phenomenon: Lagrange interpolation of the same letter with FEW
    kept points (low degree) vs. MANY kept points (high degree).
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, k in zip(axes, [k_few, k_many]):
        idx = kept_indices(len(char["x"]), k)
        x_rec, y_rec = reconstruct(char, idx, "Lagrange")
        title = f"{len(idx)} points (degree {len(idx) - 1})"
        _draw_reconstruction(ax, char, idx, x_rec, y_rec, title)
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(f"Runge's phenomenon: Lagrange interpolation of letter '{char['label']}'")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _save_pdf_figures(characters, rows, output_dir, primary_k):
    figure_dir = Path(output_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_error_vs_points(rows, figure_dir / "error_vs_points.pdf")
    plot_example(characters[0], primary_k, figure_dir / "example_reconstruction.pdf")
    plot_runge(characters[0], 20, 5, figure_dir / "runge_phenomenon.pdf")
    print(f"Saved PDF figures in {figure_dir}")


def main(argv=None):
    from evaluation import main as evaluate

    return evaluate(argv, on_complete=_save_pdf_figures)


if __name__ == "__main__":
    raise SystemExit(main())
