"""
Loading handwritten character data.

Real data: UCI "Character Trajectories" dataset
    https://archive.ics.uci.edu/dataset/175/character+trajectories
Download the zip, extract it, and pass the path of `mixoutALL_shifted.mat`.
The file stores, for each character, the pen-tip VELOCITY in x and y
(plus pen force) sampled at 200 Hz. We recover positions by numerically
integrating the velocities with the composite trapezoidal rule.

Synthetic data: a few parametric letter-like curves so the code can be
tested without downloading anything.
"""

from numbers import Integral

import numpy as np


def cumulative_trapezoid(v, dt=1.0):
    """
    Integrate sampled velocity v(t) to position using the composite
    trapezoidal rule:  x_k = x_{k-1} + dt * (v_{k-1} + v_k) / 2,  x_0 = 0.
    """
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("velocity must be a finite one-dimensional array")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite sampling interval")
    x = np.zeros_like(v)
    x[1:] = np.cumsum(dt * (v[:-1] + v[1:]) / 2.0)
    return x


def load_uci_characters(mat_path, max_per_letter=None):
    """
    Load the UCI Character Trajectories .mat file.

    Returns dicts with ``label``, ``x``, ``y``, and ``sample_id`` (the
    1-based index in the original MAT file). Positions are obtained by
    integrating the stored velocities using ``consts.dt`` (0.005 seconds
    in the distributed dataset). Trailing zero padding is removed.

    ``max_per_letter`` takes the first accepted samples of each label,
    making a smaller evaluation deterministic rather than random.
    """
    from scipy.io import loadmat

    if max_per_letter is not None and (
        isinstance(max_per_letter, bool)
        or not isinstance(max_per_letter, Integral)
        or max_per_letter <= 0
    ):
        raise ValueError("max_per_letter must be a positive integer")

    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    if "mixout" not in mat or "consts" not in mat:
        raise ValueError("dataset must contain the 'mixout' and 'consts' variables")
    consts = mat["consts"]
    if not hasattr(consts, "charlabels") or not hasattr(consts, "key"):
        raise ValueError("consts must contain 'charlabels' and 'key'")

    mixout = mat["mixout"]                     # one 3 x T array per character
    # squeeze_me turns a single-cell file into its numeric trajectory.
    if isinstance(mixout, np.ndarray) and mixout.dtype != object and mixout.ndim == 2:
        trajectories = [mixout]
    else:
        trajectories = np.asarray(mixout, dtype=object).ravel()
    labels = np.atleast_1d(consts.charlabels).ravel()  # 1-based indices
    keys = np.atleast_1d(consts.key).ravel()
    if len(trajectories) != len(labels):
        raise ValueError("the number of trajectories and character labels must match")
    dt = float(getattr(consts, "dt", 1.0 / 200.0))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("consts.dt must be a positive finite sampling interval")

    characters = []
    counts = {}
    for sample_id, (traj, lab) in enumerate(zip(trajectories, labels), start=1):
        if not np.isfinite(lab) or int(lab) != lab or not 1 <= int(lab) <= len(keys):
            raise ValueError(f"sample {sample_id} has an invalid character label: {lab}")
        letter = str(keys[int(lab) - 1])
        if max_per_letter is not None:
            if counts.get(letter, 0) >= max_per_letter:
                continue
        traj = np.asarray(traj, dtype=float)
        if traj.ndim != 2 or traj.shape[0] != 3:
            raise ValueError(f"sample {sample_id} must have shape (3, number of time points)")
        if not np.isfinite(traj).all():
            raise ValueError(f"sample {sample_id} contains non-finite trajectory values")
        vx, vy = traj[0], traj[1]
        # Drop trailing zero padding, if any
        nonzero = np.nonzero((vx != 0) | (vy != 0))[0]
        if len(nonzero) == 0:
            continue
        end = nonzero[-1] + 1
        if end < 3:  # At least one held-out point between the two endpoints.
            continue
        x = cumulative_trapezoid(vx[:end], dt=dt)
        y = cumulative_trapezoid(vy[:end], dt=dt)
        if np.hypot(np.ptp(x), np.ptp(y)) == 0:
            continue
        characters.append({"label": letter, "x": x, "y": y, "sample_id": sample_id})
        counts[letter] = counts.get(letter, 0) + 1
    if not characters:
        raise ValueError("dataset contains no usable character trajectories")
    return characters


def synthetic_characters(num_points=150, jitter=0.004, seed=0):
    """
    A few letter-like strokes (parametric curves), sampled densely.
    Used for testing the pipeline without the real dataset.

    Real pen data is never perfectly smooth, so a small random hand jitter
    (a fraction `jitter` of the letter size, smoothed so it looks like
    tremor rather than noise) is added. Without it, these ideal curves
    would favor high-degree polynomials unrealistically.
    """
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, num_points)
    chars = []

    # 'o' : a slightly tilted ellipse
    th = 2 * np.pi * s
    chars.append({"label": "o", "x": np.cos(th) + 0.1 * np.sin(th), "y": 1.3 * np.sin(th)})

    # 'e' : loop that opens to the right
    th = 2 * np.pi * (0.15 + 0.95 * s)
    chars.append({"label": "e", "x": np.cos(th) * (1 - 0.2 * s), "y": np.sin(th) * (1 - 0.1 * s) + 0.3 * s})

    # 'l' : tall loop
    th = 2 * np.pi * s
    chars.append({"label": "l", "x": 2 * s + 0.4 * np.sin(th), "y": 3 * np.sin(np.pi * s) ** 2})

    # 'w' : zig-zag with rounded corners
    chars.append({"label": "w", "x": 4 * s, "y": np.abs(np.sin(2 * np.pi * s)) ** 0.8})

    # 's' : S-curve
    th = np.pi * (2 * s - 1)
    chars.append({"label": "s", "x": 0.6 * np.sin(2 * th), "y": -2 * s + 0.05 * np.cos(th)})

    kernel = np.ones(5) / 5.0
    for ch in chars:
        size = np.hypot(np.ptp(ch["x"]), np.ptp(ch["y"]))
        for coord in ("x", "y"):
            tremor = np.convolve(rng.normal(size=num_points), kernel, mode="same")
            ch[coord] = ch[coord] + jitter * size * tremor / tremor.std()
    return chars
