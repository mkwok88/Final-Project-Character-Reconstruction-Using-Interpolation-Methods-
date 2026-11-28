# Character Reconstruction Using Interpolation Methods

CSCE 440/840 Final Project - Lucas Estevao Moreira De Souza Coelho, Matthew Kwok, Sami Chowdhury, Yared Kinde

Keep a small number of points from a handwritten character, reconstruct its
trajectory with three interpolation methods, and compare errors across the
UCI Character Trajectories dataset. The evaluation produces console tables,
graphs, a printable PDF, an offline HTML report, and CSV exports.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The current workspace already has a `.venv` using Python 3.13 and the installed
NumPy, SciPy, and Matplotlib packages. You can run `.venv/bin/python evaluation.py`
directly here.

## Run the real dataset

```sh
python evaluation.py
```

The script automatically finds `mixoutALL_shifted.mat` in `data/`, the project
folder, or `~/Downloads/character+trajectories/`. `trajectories.names` documents
the dataset; the actual samples are in the MAT file. An explicit path also works:

```sh
python evaluation.py --data "$HOME/Downloads/character+trajectories/mixoutALL_shifted.mat"
```

The default experiment evaluates all **2,858 samples across 20 letters**, with
three interpolation methods at six sampling levels: `k = 3, 5, 8, 10, 15, 20`.
That produces **51,444 per-trajectory evaluations**. Progress and comparison
tables are printed in the terminal.

```sh
# Faster preview: take the first 10 usable samples of each letter.
python evaluation.py --max-per-letter 10

# Choose budgets, the budget shown in letter/example graphs, and output folder.
python evaluation.py --k-values 5 10 20 --primary-k 10 --output-dir my_results

# Explicit small synthetic demonstration (five letter-like curves).
python evaluation.py --synthetic --output-dir synthetic_results
```

`python main.py` runs the same evaluator and supports the same options. It also
exports PDF figures, including a comparison of Lagrange interpolation with few
versus many retained points, in the output folder's `figures/` directory. Real
data is the default; use `--synthetic` for the synthetic demo.

## Read and print the results

Outputs are saved in `evaluation_results/` by default:

| Output | What it shows |
| --- | --- |
| `report.html` | Offline report with embedded graphs, readable comparison tables, download links, and a Print button |
| `report.pdf` | Printable report: overview, accuracy curves, letter comparison, reconstruction examples, complete results table |
| `results.csv` | One row per method and sampling level, including median/mean/P90 RMSE, median maximum error, and failure counts |
| `per_character.csv` | Every individual evaluation, with source sample ID, letter, point counts, errors, and status |
| `by_letter.csv` | Median/P90 errors and counts grouped by letter, method, and sampling level |
| `figures/overview.png` | Dataset counts and the method comparison at the selected budget |
| `figures/error_vs_points.png` | Median and 90th-percentile errors versus the actual percentage of points retained |
| `figures/error_by_letter.png` | Annotated comparison of errors across all letters |
| `figures/example_reconstruction.png` | The same real character reconstructed by all three methods |
| `figures/summary_table.png` | Complete comparison table as an image |

Open `report.html` in a browser or print `report.pdf`. Lower errors mean better
reconstruction. Human-readable tables and graphs show errors as **percentages
of character size**. CSV files store the underlying fractions at full precision:
`0.01` means `1%` of the bounding-box diagonal.

## Presentation version

`evaluation_results/presentation.pdf` is a simpler six-slide version for
presenting the results. It shows real handwriting examples, the main method
comparison, a compact table of all sampling levels, and the result across
all 20 letters. Short speaking notes are in
`evaluation_results/presentation_notes.txt`.

Regenerate it from the saved evaluation tables and the original dataset:

```sh
python make_presentation.py
```

## Evaluation method

1. Recover reference x/y positions from the supplied normalized velocities
   using cumulative trapezoidal integration and the recorded sampling interval
   (`consts.dt = 0.005` seconds). Remove trailing zero padding. Pen force does
   not contribute to the 2D reconstruction error.
2. Keep every k-th point plus both endpoints. Compare piecewise linear,
   global Lagrange, and natural cubic spline interpolation. All three methods
   use exactly the same retained points for each character.
3. Interpolate x(t) and y(t) separately, with t proportional to sample time.
   This supports loops and strokes where y is not a function of x.
4. Measure Euclidean errors only at the removed points.
   Divide by the dense reference's bounding-box diagonal so sample sizes are
   comparable. RMSE summarizes all removed points; maximum error describes
   the largest deviation in a sample.
5. Aggregate over trajectories at each budget. Median RMSE describes typical
   samples; P90 uses the nearest-rank 90th percentile to show harder cases.
   Median maximum error is the median of each sample's maximum error.
   Means are also exported. Each sample has equal weight, regardless of length.

Actual retention includes the endpoints and varies with trajectory length, so
the graphs use the **measured average percentage**, rather than assuming exactly
`100/k`. Compare methods within the same k. Large global-polynomial errors are
preserved; nonfinite reconstructions count as failures with infinite error and
remain in summary statistics. Error graphs use logarithmic scales with a linear
region near zero. This measures fidelity to the integrated dataset reference.

The reconstruction example is selected deterministically near the median
cubic-spline error at `--primary-k` (default 10). If a polynomial curve extends
outside the displayed character area, its panel says so and its full numerical
error remains in the tables. A limited run takes the first samples per label;
use the full dataset for final comparisons.

## Files

| File | Purpose |
| --- | --- |
| `linear_interp.py` | Piecewise linear interpolation |
| `lagrange_interp.py` | Global Lagrange polynomial interpolation |
| `cubic_spline.py` | Natural cubic spline, Burden & Faires Algorithm 3.4 |
| `data_loader.py` | UCI data loading, integration, validation, and synthetic demo curves |
| `evaluation.py` | Sampling, held-out errors, dataset experiments, console tables, and command line entry point |
| `reporting.py` | CSV exports, graphs, HTML report, and PDF report |
| `make_presentation.py` | Builds the simpler presentation PDF from the saved results |
| `main.py` | Alternate entry point with the original PDF figure exports |

All interpolation methods are implemented with NumPy. SciPy reads the MAT file
and supplies an independent reference in numerical tests.

## Verification

```sh
python -m unittest discover -s tests -v
```

Tests cover velocity integration, dataset validation, held-out error scoring,
normalization, failure counts, polynomial reproduction between nodes, agreement
with SciPy on well-conditioned interpolation, and identical sampling across methods.

Dataset: https://archive.ics.uci.edu/dataset/175/character+trajectories
