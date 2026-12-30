import tempfile
import unittest
from pathlib import Path

import numpy as np

from mvslib.source_atlas import read_source_capture, source_mechanisms


class SourceAtlasTests(unittest.TestCase):
    def test_atlas_is_author_pinned(self):
        atlas = source_mechanisms()
        self.assertGreaterEqual(len(atlas), 11)
        for row in atlas.values():
            self.assertEqual(len(row["author_commit"]), 40)
            self.assertTrue(row["paper"].startswith("https://"))
            self.assertTrue(all(row["author_commit"] in loc["url"] for loc in row["source_anchors"]))

    def test_source_axis_is_physical(self):
        with tempfile.TemporaryDirectory() as root:
            bundle = Path(root) / "tensor.npz"
            mask = np.ones((1, 2, 3, 1, 2), dtype=bool)
            evidence = np.zeros((1, 2, 4, 3, 1, 2), dtype=np.float32)
            evidence[0, 1] = 12
            np.savez(bundle, axes="BSCDHW", source_ids=[[7, 3]], evidence=evidence, valid=mask)
            values, valid = read_source_capture(bundle).for_source(3)
            np.testing.assert_array_equal(values, evidence[0, 1])
            np.testing.assert_array_equal(valid, mask[0, 1])

    def test_capture_rejects_duplicate_ids_and_supported_nan(self):
        with tempfile.TemporaryDirectory() as root:
            bundle = Path(root) / "tensor.npz"
            mask = np.ones((1, 2, 1, 1), dtype=bool)
            evidence = np.zeros(mask.shape, dtype=np.float32)
            np.savez(bundle, axes="BSND", source_ids=[[1, 1]], evidence=evidence, valid=mask)
            with self.assertRaises(ValueError):
                read_source_capture(bundle)
            evidence[0, 1, 0, 0] = np.nan
            np.savez(bundle, axes="BSND", source_ids=[[1, 2]], evidence=evidence, valid=mask)
            with self.assertRaises(ValueError):
                read_source_capture(bundle)
