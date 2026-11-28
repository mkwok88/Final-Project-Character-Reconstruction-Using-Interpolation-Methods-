"""Regression checks for the MATLAB dataset conversion."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

from data_loader import cumulative_trapezoid, load_uci_characters


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.mat_path = Path(self.directory.name) / "characters.mat"

    def write_dataset(self, trajectories, labels, dt=0.005):
        cells = np.empty((1, len(trajectories)), dtype=object)
        for index, trajectory in enumerate(trajectories):
            cells[0, index] = trajectory
        savemat(self.mat_path, {
            "mixout": cells,
            "consts": {"charlabels": labels, "key": np.array(["a", "b"], dtype=object), "dt": dt},
        })

    def test_integrates_velocity_and_removes_trailing_padding(self):
        trajectory = np.array([[1., 3., 5., 0., 0.],
                               [2., 2., 2., 0., 0.],
                               [1., 1., 1., 0., 0.]])
        self.write_dataset([trajectory], [2], dt=0.5)
        character, = load_uci_characters(self.mat_path)
        self.assertEqual(character["label"], "b")
        self.assertEqual(character["sample_id"], 1)
        np.testing.assert_allclose(character["x"], [0., 1., 3.])
        np.testing.assert_allclose(character["y"], [0., 1., 2.])

    def test_limit_counts_usable_samples_and_keeps_source_ids(self):
        valid = np.array([[1., 1., 1., 1.], [0., 0., 0., 0.], [1., 1., 1., 1.]])
        self.write_dataset([np.zeros((3, 4)), valid, valid, valid], [1, 1, 1, 2])
        characters = load_uci_characters(self.mat_path, max_per_letter=1)
        self.assertEqual([character["label"] for character in characters], ["a", "b"])
        self.assertEqual([character["sample_id"] for character in characters], [2, 4])

    def test_rejects_invalid_limits(self):
        for limit in [0, -1, 1.5, True]:
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "positive integer"):
                load_uci_characters(self.mat_path, max_per_letter=limit)

    def test_rejects_invalid_label_and_nonfinite_trajectory(self):
        trajectory = np.ones((3, 4))
        self.write_dataset([trajectory], [3])
        with self.assertRaisesRegex(ValueError, "invalid character label"):
            load_uci_characters(self.mat_path)
        trajectory[0, 1] = np.nan
        self.write_dataset([trajectory], [1])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_uci_characters(self.mat_path)

    def test_trapezoid_matches_constant_velocity(self):
        np.testing.assert_allclose(cumulative_trapezoid([4., 4., 4.], dt=0.25), [0., 1., 2.])


if __name__ == "__main__":
    unittest.main()
