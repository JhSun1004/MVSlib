import unittest

import importlib.util

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("optional PyTorch dependency missing")

import torch

from mvslib.neural.research import SparseMatches, rank_candidates, sparse_match_evidence


class ResearchTest(unittest.TestCase):
    def test_ranking_ties_and_missing(self):
        scores = torch.tensor([[[2., float("nan")], [2., 0.], [9., 0.]]])
        depth = torch.tensor([[[1., 1.], [2., 2.], [3., 3.]]])
        valid = torch.tensor([[[True, True], [True, False], [False, False]]])
        out = rank_candidates(scores, depth, valid)
        self.assertEqual(out.index.tolist(), [[[0, -1], [1, -1]]])
        self.assertEqual(out.depth_m.tolist(), [[[1., 0.], [2., 0.]]])
        self.assertEqual(out.valid.tolist(), [[[True, False], [True, False]]])

    def test_independent_evidence(self):
        k = torch.eye(3).expand(1, 3, 3, 3)
        pose = torch.eye(4).expand(1, 3, 4, 4).clone()
        pose[0, 1, 0, 3] = 1
        pose[0, 2, 0, 3] = -1
        ids = torch.tensor([[17, 29, 6]])
        xy = torch.zeros(1, 2, 2, 2)
        source = torch.tensor([[[[.5, 0.], [float("nan"), 0.]], [[-.5, 0.], [0., 0.]]]])
        confidence = torch.tensor([[[.7, float("nan")], [.4, .8]]])
        support = torch.tensor([[[True, False], [True, True]]])
        matches = SparseMatches(ids[:, 1:], xy, source, confidence, support)
        z = torch.tensor([1., 2., float("nan")], dtype=torch.float64).expand(1, 2, 2, 3).clone()
        z.requires_grad_()
        valid = torch.ones_like(z, dtype=torch.bool)
        out = sparse_match_evidence(matches, z, valid, k, pose, ids)
        torch.testing.assert_close(out.residual_px[0, :, 0], z.new_tensor([[.5, 0., 0.], [.5, 0., 0.]]))
        self.assertFalse(out.valid[0, 0, 1].any())
        self.assertFalse(out.valid[..., 2].any())
        out.residual_px.sum().backward()
        self.assertTrue(z.grad.isfinite().all())
        self.assertNotEqual(z.grad[0, 0, 0, 0].item(), 0)
        with self.assertRaisesRegex(ValueError, "source slots"):
            sparse_match_evidence(matches, z, valid, k, pose, ids.flip(1))
