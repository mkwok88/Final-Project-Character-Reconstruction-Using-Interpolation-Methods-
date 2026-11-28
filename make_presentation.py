"""Create a concise six-slide PDF from the saved real-dataset evaluation.

Run ``.venv/bin/python make_presentation.py`` after ``evaluation.py``.
The existing evaluation tables and reports are read without being changed.
"""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "character-reconstruction-matplotlib"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from data_loader import load_uci_characters
from evaluation import METHODS as EVALUATION_METHODS, find_dataset, kept_indices, reconstruct


NAVY, TEAL, GRAY, MUTED = "#17324d", "#138775", "#bbc5ce", "#607485"
COLORS = {"Piecewise linear": "#2876b5", "Lagrange": "#d87929", "Cubic spline": TEAL}
NAMES = {"Piecewise linear": "Linear", "Lagrange": "Lagrange", "Cubic spline": "Cubic spline"}
METHODS = list(EVALUATION_METHODS)
SAMPLING_LEVELS = (3, 5, 8, 10, 15, 20)


def read_rows(source):
    """Read generated CSVs and recover numeric types without new evaluation."""
    with Path(source).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in list(row.items()):
            if key in ("method", "label", "status"):
                continue
            row[key] = int(value) if key in ("sample_id", "k", "characters", "valid_characters",
                                            "failed_characters", "n_points", "n_kept") else float(value)
    return rows


def error_text(error):
    value = 100 * float(error)
    if not np.isfinite(value):
        return "inf"
    if value >= 1000:
        return f"{value:,.0f}%"
    return f"{value:.4f}%" if value < 0.1 else f"{value:.2f}%"


def slide(title, number, footer):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.055, 0.915, title, fontsize=32, weight="bold", color=NAVY)
    fig.text(0.055, 0.035, footer, fontsize=12, color=MUTED)
    fig.text(0.955, 0.035, str(number), fontsize=12, color=MUTED, ha="right")
    return fig


def shape_axes(fig, bounds, char, pad_fraction=0.14):
    ax = fig.add_axes(bounds)
    x, y = np.asarray(char["x"]), np.asarray(char["y"])
    pad = pad_fraction * max(np.ptp(x), np.ptp(y))
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    return ax


def dataset_slide(characters):
    letters = sorted({char["label"] for char in characters})
    fig = slide("The handwriting dataset", 1, "Source: UCI Character Trajectories / trajectories.names")
    for x, value, label in [(0.075, f"{len(characters):,}", "handwriting samples"),
                             (0.39, str(len(letters)), "letters"), (0.705, "1", "writer")]:
        fig.text(x, 0.755, value, fontsize=57, weight="bold", color=TEAL)
        fig.text(x, 0.705, label, fontsize=22, color=NAVY)
    for index, letter in enumerate(letters):
        pool = [char for char in characters if char["label"] == letter]
        # Median-length real sample per letter avoids choosing unusual lengths.
        char = sorted(pool, key=lambda item: (len(item["x"]), item.get("sample_id", 0)))[len(pool) // 2]
        column, row = index % 10, index // 10
        left, bottom = 0.06 + column * 0.089, 0.435 - row * 0.275
        ax = shape_axes(fig, [left, bottom, 0.075, 0.185], char)
        ax.plot(char["x"], char["y"], color=NAVY, lw=2.4)
        fig.text(left + 0.0375, bottom - 0.04, letter, ha="center", fontsize=20, color=NAVY)
    return fig


def process_slide(char, k):
    x, y = char["x"], char["y"]
    idx = kept_indices(len(x), k)
    xr, yr = reconstruct(char, idx, "Cubic spline")
    fig = slide("Reconstructing missing points", 2,
                f"Sample {char['sample_id']} ({char['label']}); k = {k}. Character size = bounding-box diagonal.")
    titles = [f"{len(x)} original points", f"{len(idx)} points kept", f"{len(x)} positions reconstructed"]
    for panel, (left, title) in enumerate(zip((0.055, 0.37, 0.685), titles)):
        fig.text(left + 0.13, 0.79, title, fontsize=20, weight="bold", color=NAVY, ha="center")
        ax = shape_axes(fig, [left, 0.285, 0.26, 0.42], char)
        if panel == 0:
            ax.plot(x, y, color=GRAY, lw=3)
            ax.scatter(x, y, color=MUTED, s=10, zorder=2)
        elif panel == 1:
            ax.scatter(x[idx], y[idx], color=NAVY, s=60)
        else:
            ax.plot(x, y, color=GRAY, lw=5, zorder=1)
            ax.plot(xr, yr, color=TEAL, lw=2.6, zorder=2)
            ax.scatter(x[idx], y[idx], color=NAVY, s=35, zorder=3)
    fig.text(0.055, 0.17, "Score only removed points. Lower error means a closer match.", fontsize=23, color=NAVY)
    fig.text(0.055, 0.105, "Error = RMSE as a percentage of character size", fontsize=19, color=MUTED)
    return fig


def comparison_slide(summary, primary_k):
    selected = sorted([row for row in summary if row["k"] == primary_k], key=lambda row: row["median_rmse"])
    lookup = {row["method"]: row for row in selected}
    reduction = 100 * (1 - lookup["Cubic spline"]["median_rmse"] / lookup["Piecewise linear"]["median_rmse"])
    fig = slide("Cubic spline gives the smallest median error", 3,
                f"k = {primary_k}; {selected[0]['characters']:,} samples. Reduction compares aggregate medians.")
    fig.text(0.055, 0.81, f"{selected[0]['percent_kept']:.1f}% of points kept on average", fontsize=22, color=MUTED)
    fig.text(0.635, 0.81, f"{reduction:.0f}% less error than linear", fontsize=24, weight="bold", color=TEAL)
    ax = fig.add_axes([0.29, 0.21, 0.635, 0.50])
    values = [100 * row["median_rmse"] for row in selected]
    ax.barh(range(len(selected)), values, height=0.55, color=[COLORS[row["method"]] for row in selected])
    ax.set_yticks(range(len(selected)), [NAMES[row["method"]] for row in selected], fontsize=19)
    ax.invert_yaxis()
    maximum = max(20, np.ceil(max(values) / 5) * 5)
    ax.set_xlim(0, maximum)
    ax.set_xticks(np.arange(0, maximum + 0.1, 5))
    ax.tick_params(axis="x", labelsize=17, length=0, pad=10)
    ax.tick_params(axis="y", length=0, pad=18)
    ax.set_xlabel("Median RMSE (% of character size) - lower is better", fontsize=19, labelpad=20)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e0e7ec")
    ax.set_axisbelow(True)
    for position, row in enumerate(selected):
        ax.text(100 * row["median_rmse"] + maximum * 0.015, position, error_text(row["median_rmse"]),
                va="center", fontsize=21, weight="bold", color=COLORS[row["method"]])
    return fig


def reconstruction_slide(char, sample_rows, primary_k):
    fig = slide("The same letter, reconstructed three ways", 4,
                f"Sample {char['sample_id']} ({char['label']}); errors shown are for this sample.")
    error_lookup = {row["method"]: row for row in sample_rows
                    if row["sample_id"] == char["sample_id"] and row["k"] == primary_k}
    positions = [(0.075, 0.505), (0.55, 0.505), (0.3125, 0.155)]
    x, y = np.asarray(char["x"]), np.asarray(char["y"])
    for method, (left, bottom) in zip(METHODS, positions):
        idx = kept_indices(len(x), primary_k)
        with np.errstate(all="ignore"):
            xr, yr = reconstruct(char, idx, method)
        ax = shape_axes(fig, [left, bottom, 0.37, 0.245], char)
        ax.plot(x, y, color=GRAY, lw=5, zorder=1)
        ax.plot(xr, yr, color=COLORS[method], lw=2.4, zorder=2)
        ax.scatter(x[idx], y[idx], color=NAVY, s=26, zorder=3)
        fig.text(left + 0.185, bottom + 0.300, NAMES[method], ha="center", fontsize=20,
                 weight="bold", color=COLORS[method])
        fig.text(left + 0.185, bottom + 0.262, error_text(error_lookup[method]["rmse"]),
                 ha="center", fontsize=19, color=COLORS[method])
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        if not np.isfinite(xr).all() or not np.isfinite(yr).all() or np.any((xr < xmin) | (xr > xmax) | (yr < ymin) | (yr > ymax)):
            fig.text(left + 0.185, bottom - 0.025, "Curve extends outside the view", ha="center", fontsize=17, color=MUTED)
    legend = [Line2D([0], [0], color=GRAY, lw=5), Line2D([0], [0], color=NAVY, lw=2.5),
              Line2D([0], [0], color=NAVY, marker="o", linestyle="None", markersize=7)]
    fig.legend(legend, ["Original reference", "Reconstruction", "Kept points"], loc="lower center",
               bbox_to_anchor=(0.5, 0.064), ncol=3, frameon=False, fontsize=18)
    return fig


def sampling_slide(summary):
    lookup = {(row["k"], row["method"]): row for row in summary}
    winners = {k: min(METHODS, key=lambda method: lookup[k, method]["median_rmse"]) for k in SAMPLING_LEVELS}
    spline_wins = sum(method == "Cubic spline" for method in winners.values())
    fig = slide(f"Cubic spline wins {spline_wins} of 6 sampling levels", 5,
                "Median RMSE (% of character size). The lowest error in each row is highlighted.")
    fig.text(0.055, 0.805, "Same point count for all methods at each sampling level", fontsize=21, color=MUTED)
    columns = METHODS
    values = []
    for k in SAMPLING_LEVELS:
        values.append([f"{lookup[k, 'Cubic spline']['percent_kept']:.1f}%"] +
                      [error_text(lookup[k, method]["median_rmse"]) for method in columns])
    ax = fig.add_axes([0.055, 0.245, 0.89, 0.48])
    ax.axis("off")
    table = ax.table(cellText=values, colLabels=["Points kept"] + [NAMES[method] for method in columns],
                     colWidths=[0.22, 0.24, 0.30, 0.24], cellLoc="center", colLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(19)
    for (row, column), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("#dce5ec")
        cell.visible_edges = "B"
        cell.get_text().set_color(NAVY)
        if row == 0:
            cell.set_height(cell.get_height() * 1.4)
            cell.get_text().set_weight("bold")
        elif column:
            k = SAMPLING_LEVELS[row - 1]
            if columns[column - 1] == winners[k]:
                cell.get_text().set_color(TEAL)
                cell.get_text().set_weight("bold")
    fig.text(0.055, 0.13, f"Cubic spline has the lowest median error at {spline_wins} of 6 sampling levels.",
             fontsize=23, color=TEAL, weight="bold")
    return fig


def letter_slide(by_letter, primary_k):
    selected = [row for row in by_letter if row["k"] == primary_k]
    letters = sorted({row["label"] for row in selected})
    lookup = {(row["label"], row["method"]): row for row in selected}
    wins = sum(min(METHODS, key=lambda method: lookup[letter, method]["median_rmse"]) == "Cubic spline" for letter in letters)
    title = f"Cubic spline leads across all {len(letters)} letters" if wins == len(letters) else f"Cubic spline leads for {wins} of {len(letters)} letters"
    fig = slide(title, 6,
                f"Per-letter median RMSE at k = {primary_k}; all three methods included when identifying the lowest error.")
    ax = fig.add_axes([0.09, 0.15, 0.57, 0.66])
    linear = np.array([100 * lookup[letter, "Piecewise linear"]["median_rmse"] for letter in letters])
    spline = np.array([100 * lookup[letter, "Cubic spline"]["median_rmse"] for letter in letters])
    positions = np.arange(len(letters))
    for position, a, b in zip(positions, spline, linear):
        ax.plot([a, b], [position, position], color="#c9d3dc", lw=2, zorder=1)
    ax.scatter(linear, positions, color=COLORS["Piecewise linear"], s=57, label="Linear", zorder=2)
    ax.scatter(spline, positions, color=TEAL, s=57, label="Cubic spline", zorder=3)
    ax.set_yticks(positions, letters, fontsize=17)
    ax.invert_yaxis()
    ax.set_ylim(len(letters) - 0.5, -0.5)
    ax.set_xlim(0, max(3, np.ceil(max(linear.max(), spline.max()) * 2) / 2))
    ax.set_xlabel("Median RMSE (% of character size)", fontsize=19, labelpad=16)
    ax.tick_params(axis="both", length=0, pad=8, labelsize=17)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e0e7ec")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0.10, 1.09), ncol=2, frameon=False, fontsize=18)
    fig.text(0.735, 0.655, f"{wins} / {len(letters)}", fontsize=53, weight="bold", color=TEAL)
    fig.text(0.735, 0.59, "letters", fontsize=25, color=NAVY)
    fig.text(0.735, 0.45, "Lowest median error\namong all 3 methods", fontsize=21, color=NAVY, linespacing=1.5)
    fig.text(0.735, 0.265, "Dataset: one writer", fontsize=20, color=MUTED)
    return fig


def presenter_notes(characters, char, summary, by_letter, primary_k):
    selected = {row["method"]: row for row in summary if row["k"] == primary_k}
    reduction = 100 * (1 - selected["Cubic spline"]["median_rmse"] / selected["Piecewise linear"]["median_rmse"])
    retained = selected["Cubic spline"]["percent_kept"]
    nodes = len(kept_indices(len(char["x"]), primary_k))
    lookup = {(row["k"], row["method"]): row for row in summary}
    spline_wins = sum(min(METHODS, key=lambda method: lookup[k, method]["median_rmse"]) == "Cubic spline"
                      for k in SAMPLING_LEVELS)
    letters = sorted({row["label"] for row in by_letter if row["k"] == primary_k})
    letter_lookup = {(row["label"], row["method"]): row for row in by_letter if row["k"] == primary_k}
    letter_wins = sum(min(METHODS, key=lambda method: letter_lookup[letter, method]["median_rmse"]) == "Cubic spline"
                      for letter in letters)
    return (
        "Slide 1 - The handwriting dataset\n"
        f"These are {len(characters):,} real UCI trajectories covering 20 letters from one writer; the examples are representative median-length samples. "
        "Positions come from integrating the supplied x/y velocities, so the findings describe reconstruction of this dataset reference.\n\n"
        "Slide 2 - Reconstructing missing points\n"
        f"For sample {char['sample_id']} ('{char['label']}'), keeping every {primary_k}th point plus both endpoints leaves {nodes} of {len(char['x'])} points; the spline estimates positions at every original time. "
        "Only removed points are scored, with RMSE divided by the reference character's bounding-box diagonal to compare differently sized letters.\n\n"
        "Slide 3 - Median error comparison\n"
        f"At k={primary_k}, an average of {retained:.2f}% of points is kept; the median is the middle trajectory error after sorting all sample errors. "
        f"Cubic spline's median is {reduction:.2f}% smaller than linear's median, so the {reduction:.0f}% callout compares aggregate medians rather than promising that reduction for every trajectory.\n\n"
        "Slide 4 - The same letter, reconstructed three ways\n"
        "All three methods reconstruct the same real letter using exactly the same retained points. "
        "The displayed errors belong to this individual sample, chosen near the median spline error, and differ from dataset-wide medians.\n\n"
        "Slide 5 - Sampling levels\n"
        f"Cubic spline has the lowest median error at {spline_wins} of the six sampling levels. "
        "Lagrange's very large errors remain in the table, and the measured retained percentages include the mandatory endpoints.\n\n"
        "Slide 6 - Comparison across letters\n"
        f"At k={primary_k}, cubic spline has the lowest median error among all three methods for {letter_wins} of the {len(letters)} letters; the paired dots make its comparison with linear easy to see. "
        "These results come from one writer and should not be generalized to all handwriting or writers.\n"
    )


def main(argv=None):
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=project / "evaluation_results")
    parser.add_argument("--data", help="path to the real UCI MAT dataset (auto-detected by default)")
    parser.add_argument("--output", type=Path, help="presentation PDF path (default: RESULTS/presentation.pdf)")
    parser.add_argument("--preview-dir", type=Path, default=project / "tmp" / "presentation")
    args = parser.parse_args(argv)
    results_dir = args.results_dir.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else results_dir / "presentation.pdf"
    primary_k = 10
    try:
        summary = read_rows(results_dir / "results.csv")
        samples = read_rows(results_dir / "per_character.csv")
        by_letter = read_rows(results_dir / "by_letter.csv")
        required = {(k, method) for k in SAMPLING_LEVELS for method in METHODS}
        if required != {(row["k"], row["method"]) for row in summary}:
            raise ValueError("presentation needs exactly three methods at k = 3, 5, 8, 10, 15, 20; rerun evaluation.py")
        if any(row["method"] not in METHODS for row in samples + by_letter):
            raise ValueError("results contain unsupported methods; rerun evaluation.py")
        characters = load_uci_characters(find_dataset(args.data))
        available = {char["sample_id"]: char for char in characters}
        median_candidates = sorted((row for row in samples if row["k"] == primary_k and row["method"] == "Cubic spline"
                                    and row["status"] == "ok"), key=lambda row: (row["rmse"], row["sample_id"]))
        if not median_candidates:
            raise ValueError("presentation needs finite cubic-spline results at k = 10")
        char = available[median_candidates[len(median_candidates) // 2]["sample_id"]]
        result_ids = {row["sample_id"] for row in samples}
        if result_ids != set(available):
            raise ValueError("presentation requires a full-dataset evaluation matching the supplied MAT file")
        if len({char["label"] for char in characters}) != 20:
            raise ValueError("presentation expects the 20-letter UCI Character Trajectories dataset")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    builders = [lambda: dataset_slide(characters), lambda: process_slide(char, primary_k),
                lambda: comparison_slide(summary, primary_k), lambda: reconstruction_slide(char, samples, primary_k),
                lambda: sampling_slide(summary), lambda: letter_slide(by_letter, primary_k)]
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": NAVY, "axes.labelcolor": NAVY,
                         "xtick.color": MUTED, "ytick.color": NAVY, "savefig.facecolor": "white"}):
        with PdfPages(output, metadata={"Title": "Character reconstruction: dataset and results",
                                       "Author": "Character reconstruction project"}) as pdf:
            for number, builder in enumerate(builders, 1):
                fig = builder()
                pdf.savefig(fig)
                fig.savefig(args.preview_dir / f"slide_{number:02d}.png", dpi=120)
                plt.close(fig)
    notes_path = output.with_name(output.stem + "_notes.txt")
    notes_path.write_text(presenter_notes(characters, char, summary, by_letter, primary_k), encoding="utf-8")
    print(f"Saved {output}\nSaved {notes_path}\nSaved six slide previews in {args.preview_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
