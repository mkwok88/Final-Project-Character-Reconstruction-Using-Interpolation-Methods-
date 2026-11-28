"""Printable, offline reports for the character reconstruction experiment.

All error values in CSV files are fractions of the reference character's
bounding-box diagonal. Figures and human-readable tables display percentages.
Only NumPy and Matplotlib are needed; no web service or browser is required.
"""

import base64
from collections import Counter, defaultdict
import csv
import html
import os
from pathlib import Path
import textwrap

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "character-reconstruction-matplotlib"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from evaluation import METHODS


METHOD_ORDER = list(METHODS)
COLORS = {"Piecewise linear": "#2876b5", "Lagrange": "#d87929", "Cubic spline": "#138775"}
SHORT_NAMES = {"Piecewise linear": "Linear", "Lagrange": "Lagrange", "Cubic spline": "Cubic spline"}
INK, MUTED, LINE = "#17324d", "#586b7b", "#dce5ec"


def _number(value, percent=False):
    """Compact numbers retain large errors instead of clipping their values."""
    value = float(value) * (100 if percent else 1)
    if np.isnan(value):
        return "n/a"
    if np.isinf(value):
        return "inf"
    if value == 0:
        return "0"
    if abs(value) >= 1000 or abs(value) < 0.001:
        return f"{value:.2e}"
    return f"{value:.3g}"


def _ordered_methods(rows):
    present = {row["method"] for row in rows}
    if present - set(METHOD_ORDER):
        raise ValueError("Results contain unsupported methods; rerun evaluation.py")
    return [method for method in METHOD_ORDER if method in present]


def _csv(rows, destination):
    if not rows:
        return
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _quantile(values, probability):
    """Order-statistic quantile keeps infinite failed runs in the population."""
    values = np.sort(np.asarray(values, dtype=float))
    if not len(values):
        return float("nan")
    return float(values[max(0, int(np.ceil(probability * len(values))) - 1)])


def _median(values):
    values = np.sort(np.asarray(values, dtype=float))
    middle = len(values) // 2
    return float(values[middle]) if len(values) % 2 else float(values[middle - 1] / 2 + values[middle] / 2)


def _by_letter(sample_rows):
    groups = defaultdict(list)
    for row in sample_rows:
        groups[(row["label"], row["method"], row["k"])].append(row)
    result = []
    for (letter, method, k), rows in sorted(groups.items()):
        errors = [float(row["rmse"]) if row["status"] == "ok" else float("inf") for row in rows]
        result.append({"label": letter, "method": method, "k": k, "characters": len(rows),
                       "failed_characters": sum(row["status"] != "ok" for row in rows),
                       "percent_kept": float(np.mean([row["percent_kept"] for row in rows])),
                       "median_rmse": _median(errors), "p90_rmse": _quantile(errors, 0.9)})
    return result


def _page(title, subtitle, page_number):
    fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    fig.text(0.065, 0.935, title, fontsize=23, weight="bold", color=INK)
    fig.text(0.065, 0.895, subtitle, fontsize=10.5, color=MUTED)
    fig.add_artist(plt.Line2D([0.065, 0.94], [0.872, 0.872], transform=fig.transFigure, color=LINE))
    fig.text(0.065, 0.035, "CHARACTER RECONSTRUCTION  |  Errors measured at held-out points  |  Lower is better",
             fontsize=8, color=MUTED)
    fig.text(0.94, 0.035, str(page_number), ha="right", fontsize=8, color=MUTED)
    return fig


def _table(ax, values, labels, column_widths=None, fontsize=10, header_color=INK):
    ax.axis("off")
    table = ax.table(cellText=values, colLabels=labels, colWidths=column_widths,
                     cellLoc="right", colLoc="right", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.PAD = 0.07
        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#eef4f8" if row % 2 else "#f8fafc")
            cell.get_text().set_color(INK)
        if col == 0:
            cell.get_text().set_ha("left")
    return table


def _overview(characters, rows, metadata):
    k = metadata["primary_k"]
    primary = sorted((row for row in rows if row["k"] == k), key=lambda row: float(row["median_rmse"]))
    counts = Counter(char["label"] for char in characters)
    fig = _page("Character reconstruction evaluation", str(metadata["dataset"]), 1)
    for x, value, label in [(0.065, f"{len(characters):,}", "TRAJECTORIES"), (0.29, str(len(counts)), "LETTERS"),
                             (0.495, str(len({row['k'] for row in rows})), "POINT BUDGETS"),
                             (0.72, str(len(_ordered_methods(rows))), "METHODS")]:
        fig.text(x, 0.79, value, fontsize=31, weight="bold", color=INK)
        fig.text(x, 0.755, label, fontsize=9, weight="bold", color=MUTED)
    fig.text(0.065, 0.685, f"Compare methods at the same budget: every {k}th point", fontsize=15, weight="bold", color=INK)
    ax = fig.add_axes([0.065, 0.44, 0.875, 0.205])
    values = [[SHORT_NAMES.get(row["method"], row["method"]), f"{row['percent_kept']:.1f}%",
               _number(row["median_rmse"], True), _number(row["p90_rmse"], True),
               str(row["failed_characters"])] for row in primary]
    table = _table(ax, values, ["Method", "Points kept", "Median RMSE (%)", "90th pct. (%)", "Failed"],
                   [0.34, 0.16, 0.20, 0.19, 0.11], fontsize=10)
    if primary and np.isfinite(primary[0]["median_rmse"]):
        for cell in table.get_celld().values():
            if cell.get_text().get_text() == SHORT_NAMES.get(primary[0]["method"], primary[0]["method"]):
                cell.get_text().set_color(COLORS.get(primary[0]["method"], INK))
                cell.get_text().set_weight("bold")
    explanation = ("RMSE is the typical point-to-point distance from the reconstructed curve to the dense reference, "
                   "divided by the reference character's bounding-box diagonal. Values shown above are percentages "
                   "of that size. The 90th percentile shows a harder group of samples; the median describes the middle sample.")
    fig.text(0.065, 0.39, textwrap.fill(explanation, 126), fontsize=10, color=MUTED, va="top", linespacing=1.5)
    fig.text(0.065, 0.245, "Samples per letter", fontsize=12, weight="bold", color=INK)
    ax = fig.add_axes([0.09, 0.105, 0.83, 0.11])
    letters = sorted(counts)
    ax.bar(letters, [counts[letter] for letter in letters], color="#78a8bd", width=0.7)
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylabel("Samples", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def _error_curves(rows):
    fig = _page("Accuracy versus points retained", "Actual percentages include both stroke endpoints; error axes use a logarithmic scale.", 2)
    axes = [fig.add_axes([0.09, 0.24, 0.37, 0.54]), fig.add_axes([0.565, 0.24, 0.37, 0.54])]
    unplottable = 0
    has_large_range = False
    for ax, field, title in zip(axes, ["median_rmse", "p90_rmse"], ["Median sample", "90th percentile sample"]):
        for method in _ordered_methods(rows):
            selected = sorted((row for row in rows if row["method"] == method), key=lambda row: row["percent_kept"])
            x = np.asarray([row["percent_kept"] for row in selected])
            y = 100 * np.asarray([row[field] for row in selected], dtype=float)
            good = np.isfinite(y)
            unplottable += int(np.sum(~good))
            # Symmetric logarithms preserve exact-zero values without inventing an error floor.
            ax.plot(x, np.where(good, y, np.nan), "o-", color=COLORS.get(method), lw=2, ms=5,
                    label=SHORT_NAMES.get(method, method))
        positive = [100 * float(row[field]) for row in rows if np.isfinite(row[field]) and row[field] > 0]
        ax.set_yscale("symlog", linthresh=min(positive) / 10 if positive else 1e-6)
        ax.set_title(title, fontsize=14, weight="bold", color=INK, pad=15)
        ax.set_xlabel("Original points kept (%)", fontsize=10, labelpad=10)
        ax.set_ylabel("Normalized RMSE (%)", fontsize=10, labelpad=8)
        ax.grid(True, alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        stable_values = [100 * float(row[field]) for row in rows if row["method"] != "Lagrange"
                         and np.isfinite(row[field]) and row[field] >= 0]
        all_values = [100 * float(row[field]) for row in rows if np.isfinite(row[field]) and row[field] >= 0]
        # Show small, practically useful differences separately when a divergent
        # polynomial spans many orders of magnitude on the full comparison.
        if stable_values and all_values and max(all_values) > max(max(stable_values), 1e-12) * 100:
            has_large_range = True
            inset = ax.inset_axes([0.06, 0.55, 0.43, 0.36])
            for method in _ordered_methods(rows):
                if method == "Lagrange":
                    continue
                selected = sorted((row for row in rows if row["method"] == method), key=lambda row: row["percent_kept"])
                values = np.asarray([100 * row[field] for row in selected])
                inset.plot([row["percent_kept"] for row in selected], np.where(np.isfinite(values), values, np.nan),
                           "o-", color=COLORS.get(method), ms=3, lw=1.4)
            inset.set_title("Closer view: other methods", fontsize=8, color=INK, pad=5)
            inset.tick_params(labelsize=7)
            inset.set_facecolor("#f7fafc")
            inset.grid(alpha=0.2)
            inset.spines[:].set_color("#aebbc7")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.51, 0.125), ncol=2,
               frameon=False, fontsize=10)
    note = "Large polynomial errors are retained. Zero errors remain zero on the linear portion near the origin."
    if has_large_range:
        note += " Insets use a linear error axis and omit Lagrange."
    if unplottable:
        note += f" {unplottable} nonfinite summary points cannot be drawn; see failure counts in the tables."
    fig.text(0.065, 0.085, textwrap.fill(note, 135), fontsize=9, color=MUTED)
    return fig


def _letter_heatmap(letter_rows, rows, metadata):
    k, methods = metadata["primary_k"], _ordered_methods(rows)
    selected = [row for row in letter_rows if row["k"] == k]
    letters = sorted({row["label"] for row in selected})
    values = np.full((len(letters), len(methods)), np.nan)
    counts = {}
    for row in selected:
        values[letters.index(row["label"]), methods.index(row["method"])] = 100 * row["median_rmse"]
        counts[row["label"]] = row["characters"]
    fig = _page("Reconstruction error by letter", f"Median RMSE (%) by letter at k = {k}. Every method uses the same number of retained points per sample.", 3)
    ax = fig.add_axes([0.13, 0.17, 0.69, 0.65])
    finite_positive = values[np.isfinite(values) & (values > 0)]
    lower = float(np.min(finite_positive)) if finite_positive.size else 1e-6
    upper = float(np.max(finite_positive)) if finite_positive.size else 1
    upper = max(upper, lower * 10)
    display = np.where(np.isfinite(values), np.maximum(values, lower), np.nan)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#dce5ec")
    artist = ax.imshow(np.ma.masked_invalid(display), aspect="auto", cmap=cmap, norm=LogNorm(lower, upper))
    ax.set_xticks(range(len(methods)), [SHORT_NAMES.get(method, method).replace(" / ", "\n") for method in methods], fontsize=10)
    ax.set_yticks(range(len(letters)), [f"{letter}  (n={counts[letter]})" for letter in letters], fontsize=9)
    ax.tick_params(length=0, pad=10)
    for i in range(len(letters)):
        for j in range(len(methods)):
            value = values[i, j]
            color = "white" if np.isfinite(value) and value > np.sqrt(lower * upper) else INK
            ax.text(j, i, _number(value), ha="center", va="center", fontsize=8.5, color=color)
    ax.spines[:].set_visible(False)
    color_ax = fig.add_axes([0.86, 0.21, 0.022, 0.55])
    fig.colorbar(artist, cax=color_ax, label="Median RMSE (%) - log color scale")
    fig.text(0.065, 0.09, "Cell numbers are percentages of character size. Smaller values and lighter cells indicate less error.", fontsize=9, color=MUTED)
    return fig


def _example(characters, sample_rows, rows, metadata):
    from evaluation import kept_indices, reconstruct

    k = metadata["primary_k"]
    available = {char.get("sample_id", index + 1): char for index, char in enumerate(characters)}
    candidates = sorted((row for row in sample_rows if row["k"] == k and row["method"] == "Cubic spline"
                         and row["status"] == "ok" and row["sample_id"] in available), key=lambda row: (row["rmse"], row["sample_id"]))
    chosen = candidates[len(candidates) // 2] if candidates else sample_rows[0]
    char = available.get(chosen["sample_id"], characters[0])
    sample_id = chosen["sample_id"]
    methods = _ordered_methods(rows)
    selection_note = "A median-error cubic-spline sample is selected deterministically." if candidates else "The first available sample is shown."
    fig = _page(f"Reconstructed letter '{char['label']}'", f"Sample {sample_id}; k = {k}. {selection_note}", 4)
    x, y = np.asarray(char["x"]), np.asarray(char["y"])
    pad = 0.18 * max(np.ptp(x), np.ptp(y), np.finfo(float).eps)
    positions = [(0.08, 0.49), (0.54, 0.49), (0.31, 0.16)]
    lookup = {(row["sample_id"], row["method"], row["k"]): row for row in sample_rows}
    for method, (left, bottom) in zip(methods, positions):
        ax = fig.add_axes([left, bottom, 0.38, 0.27])
        idx = kept_indices(len(x), k)
        with np.errstate(all="ignore"):
            xr, yr = reconstruct(char, idx, method)
        ax.plot(x, y, color="#aebbc7", lw=4, label="Dense reference", zorder=1)
        ax.plot(xr, yr, color=COLORS.get(method), lw=1.6, label="Reconstruction", zorder=2)
        ax.scatter(x[idx], y[idx], color=INK, s=13, zorder=3, label="Retained points")
        ax.set_xlim(float(x.min() - pad), float(x.max() + pad))
        ax.set_ylim(float(y.min() - pad), float(y.max() + pad))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_edgecolor(LINE)
        error = lookup.get((sample_id, method, k), {})
        title = SHORT_NAMES.get(method, method)
        if error:
            title += f"  |  RMSE {_number(error['rmse'], True)}%"
        ax.set_title(title, fontsize=11, weight="bold", color=INK, pad=9)
        outside = np.any(~np.isfinite(xr)) or np.any(~np.isfinite(yr)) or np.any((xr < x.min() - pad) | (xr > x.max() + pad) | (yr < y.min() - pad) | (yr > y.max() + pad))
        caption = f"{len(idx)} of {len(x)} points retained"
        if outside:
            caption += " | curve extends outside the view"
        ax.text(0.5, -0.06, caption, transform=ax.transAxes, ha="center", va="top", fontsize=8, color=MUTED)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=3, frameon=False, fontsize=9)
    return fig


def _detailed_table(rows, metadata, page_number=5):
    fig = _page("Complete comparison table", "Errors are percentages of character size. CSV exports retain the original error fractions and full precision.", page_number)
    method_order = _ordered_methods(rows)
    selected = sorted(rows, key=lambda row: (row["k"], method_order.index(row["method"])))
    values = [[SHORT_NAMES.get(row["method"], row["method"]), str(row["k"]), f"{row['percent_kept']:.1f}",
               _number(row["median_rmse"], True), _number(row["p90_rmse"], True),
               _number(row["median_max_error"], True), f"{row['failed_characters']}/{row['characters']}"] for row in selected]
    ax = fig.add_axes([0.065, 0.17, 0.875, 0.65])
    _table(ax, values, ["Method", "k", "Kept (%)", "Median RMSE", "90th pct.", "Median max.", "Failed / n"],
           [0.32, 0.055, 0.115, 0.145, 0.115, 0.13, 0.12], fontsize=9 if len(rows) <= 28 else 8)
    fig.text(0.065, 0.115, "Mean RMSE and every per-trajectory result are available in the CSV tables. Nonfinite failures remain in aggregate errors.", fontsize=9, color=MUTED)
    fig.text(0.065, 0.09, "Each k defines a separate experiment. Compare methods within one k; increasing the point budget changes the task.", fontsize=9, color=MUTED)
    return fig


def _html_table(rows):
    headers = ["Method", "k", "Points kept", "Median RMSE", "90th percentile", "Median max. error", "Failed / samples"]
    parts = ["<div class='table-wrap'><table><thead><tr>", *(f"<th>{header}</th>" for header in headers), "</tr></thead><tbody>"]
    for row in rows:
        values = [row["method"], row["k"], f"{row['percent_kept']:.1f}%", f"{_number(row['median_rmse'], True)}%",
                  f"{_number(row['p90_rmse'], True)}%", f"{_number(row['median_max_error'], True)}%",
                  f"{row['failed_characters']} / {row['characters']}"]
        parts.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in values) + "</tr>")
    return "".join(parts) + "</tbody></table></div>"


def _html_report(characters, rows, metadata, images, destination):
    primary_k = metadata["primary_k"]
    primary = sorted([row for row in rows if row["k"] == primary_k], key=lambda row: row["median_rmse"])
    counts = Counter(char["label"] for char in characters)
    chart_specs = [("error_vs_points", "Accuracy versus points retained", "Compare each method's median error and its harder 90th-percentile cases. Large polynomial errors are preserved."),
                   ("error_by_letter", "Comparison by letter", f"All methods below use k = {primary_k}; cell values are percentages of character size."),
                   ("example_reconstruction", "See the reconstructions", "The example is selected at the median cubic-spline error. Any curve extending beyond the displayed character area is labeled.")]
    pieces = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
              "<title>Character reconstruction evaluation</title><style>",
              "*{box-sizing:border-box}body{margin:0;background:#f0f5f8;color:#17324d;font:16px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}main{max-width:1180px;margin:36px auto;padding:44px;background:white;border-radius:14px}h1{font-size:36px;line-height:1.2;margin:8px 0 16px}h2{font-size:24px;margin-top:40px}p{color:#586b7b}a{color:#18788a}.eyebrow{letter-spacing:.14em;font-size:12px;font-weight:700;color:#138775}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin:28px 0}.card{padding:18px;background:#edf5f8;border-radius:8px}.card strong{display:block;font-size:30px}.card span{font-size:13px;color:#586b7b}.note{padding:20px 24px;border-left:4px solid #138775;background:#edf7f4}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th{background:#17324d;color:white;text-align:right;padding:12px 10px;white-space:nowrap}td{text-align:right;padding:11px 10px;border-bottom:1px solid #dce5ec}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(odd){background:#f3f7fa}.chart{width:100%;height:auto;border:1px solid #e4ebf0;border-radius:8px}footer{margin-top:36px;border-top:1px solid #dce5ec;padding-top:20px;font-size:12px;color:#586b7b}button{background:#17324d;color:white;border:0;padding:10px 18px;border-radius:6px;cursor:pointer}.downloads{display:flex;gap:20px;flex-wrap:wrap;margin:24px 0}@media(max-width:700px){main{padding:22px;margin:0}.cards{grid-template-columns:repeat(2,1fr)}h1{font-size:28px}}@media print{body{background:white;font-size:10pt}main{max-width:none;padding:0;margin:0}.no-print{display:none}.cards{margin:14px 0}.card{padding:10px}h2{break-after:avoid}table{font-size:8pt}tr{break-inside:avoid}img{break-inside:avoid}section.chart-section{break-before:page}.chart{border:0}footer{font-size:8pt}@page{size:A4 landscape;margin:12mm}}",
              "</style></head><body><main><div class='eyebrow'>NUMERICAL ANALYSIS / INTERPOLATION</div><h1>Character reconstruction evaluation</h1>",
              f"<p>{html.escape(str(metadata['dataset']))} &middot; Held-out reconstruction errors &middot; Lower is better</p>",
              "<div class='cards'>"]
    for value, label in [(f"{len(characters):,}", "trajectories"), (len(counts), "letters"),
                          (len({row["k"] for row in rows}), "point budgets"), (len(_ordered_methods(rows)), "methods")]:
        pieces.append(f"<div class='card'><strong>{value}</strong><span>{label}</span></div>")
    pieces += ["</div><div class='downloads no-print'><a href='report.pdf'>Printable PDF</a><a href='results.csv'>Summary CSV</a><a href='by_letter.csv'>By-letter CSV</a><a href='per_character.csv'>Every trajectory CSV</a><button onclick='window.print()'>Print report</button></div>",
               f"<h2>Comparison at k = {primary_k}</h2><p>Keep every {primary_k}th sample, including both endpoints. All three methods use the same retained points. Actual retention percentages appear in the table.</p>",
               _html_table(primary),
               "<p class='note'><strong>How to read the errors.</strong> Each removed point is compared with the reconstructed point at the same time. RMSE summarizes those distances, divided by the dense reference character's bounding-box diagonal. An RMSE of 1% means an error of one hundredth of the character size. The median describes the middle trajectory; the 90th percentile describes harder cases. Maximum error is computed per trajectory before taking its median.</p>"]
    for name, title, caption in chart_specs:
        encoded = base64.b64encode(images[name].read_bytes()).decode("ascii")
        pieces.append(f"<section class='chart-section'><h2>{title}</h2><p>{caption}</p><img class='chart' alt='{html.escape(title)}' src='data:image/png;base64,{encoded}'></section>")
    methods = _ordered_methods(rows)
    ordered = sorted(rows, key=lambda row: (row["k"], methods.index(row["method"])))
    pieces += ["<section class='chart-section'><h2>All sampling levels</h2><p>Compare methods within each k. CSVs contain unrounded error fractions, mean RMSE, and sample-level records.</p>",
               _html_table(ordered), "</section><h2>Dataset and evaluation notes</h2><ul>",
               ("<li>Reference trajectories are synthetic demonstration curves with smoothed jitter. This experiment measures interpolation fidelity to those curves.</li>"
                if "synthetic" in str(metadata["dataset"]).lower() else
                "<li>Reference trajectories are positions obtained by trapezoidal integration of the supplied x and y velocities. This experiment measures interpolation fidelity to that reference.</li>"),
               "<li>Methods interpolate x(t) and y(t) separately. Pen force is not used for the 2D shape error.</li>",
               "<li>Both endpoints are retained. Only removed points contribute to error. Each trajectory contributes once to each method and sampling level.</li>",
               "<li>Nonfinite reconstructions are counted as failed and remain infinite in aggregate errors. Large finite polynomial errors are retained. The 90th percentile uses the nearest-rank definition; medians average the two middle values for even sample counts.</li>",
               f"<li>Samples per letter: {html.escape(', '.join(f'{letter}: {counts[letter]}' for letter in sorted(counts)))}.</li>",
               "</ul><footer>Source: ", html.escape(str(metadata.get("source", ""))),
               "<br>All images are embedded for offline reading. Keep the report folder together to use PDF and CSV download links.</footer></main></body></html>"]
    destination.write_text("".join(pieces), encoding="utf-8")


def generate_report(characters, sample_rows, summary_rows, output_dir, metadata):
    """Write CSVs, a self-contained HTML report, a PDF, and reusable PNG figures.

    ``sample_rows`` stores one result per trajectory/method/k. ``summary_rows``
    stores population summaries, including failed runs as infinite errors.
    ``metadata`` supplies dataset, source, primary_k, and k_values.
    """
    if not characters or not sample_rows or not summary_rows:
        raise ValueError("Cannot report an empty evaluation")
    _ordered_methods(sample_rows)
    _ordered_methods(summary_rows)
    if metadata["primary_k"] not in {row["k"] for row in summary_rows}:
        raise ValueError("primary_k must be one of the evaluated k values")
    destination = Path(output_dir)
    figure_dir = destination / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    by_letter = _by_letter(sample_rows)
    outputs = []
    for name, rows in [("results.csv", summary_rows), ("per_character.csv", sample_rows), ("by_letter.csv", by_letter)]:
        target = destination / name
        _csv(rows, target)
        outputs.append(target)
    images = {}
    pdf_path = destination / "report.pdf"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                         "text.color": INK, "axes.edgecolor": LINE, "savefig.facecolor": "white"}):
        with PdfPages(pdf_path, metadata={"Title": "Character reconstruction evaluation", "Author": "Character reconstruction project"}) as pdf:
            builders = [("overview", lambda: _overview(characters, summary_rows, metadata)),
                        ("error_vs_points", lambda: _error_curves(summary_rows)),
                        ("error_by_letter", lambda: _letter_heatmap(by_letter, summary_rows, metadata)),
                        ("example_reconstruction", lambda: _example(characters, sample_rows, summary_rows, metadata))]
            # Split unusually large custom experiments across readable table pages.
            methods = _ordered_methods(summary_rows)
            ordered = sorted(summary_rows, key=lambda row: (row["k"], methods.index(row["method"])))
            for start in range(0, len(ordered), 28):
                page_rows = ordered[start:start + 28]
                builders.append(("summary_table" if start == 0 else f"summary_table_{start // 28 + 1}",
                                 lambda page_rows=page_rows, number=5 + start // 28: _detailed_table(page_rows, metadata, number)))
            for name, builder in builders:
                fig = builder()
                target = figure_dir / f"{name}.png"
                fig.savefig(target, dpi=160)
                pdf.savefig(fig)
                plt.close(fig)
                images[name] = target
                outputs.append(target)
    outputs.append(pdf_path)
    html_path = destination / "report.html"
    _html_report(characters, summary_rows, metadata, images, html_path)
    outputs.append(html_path)
    return outputs
