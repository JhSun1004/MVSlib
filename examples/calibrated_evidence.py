"""Probe native stage state with independent synthetic sparse matches."""

import torch

from mvslib.neural.contracts import MVSBatch
from mvslib.neural.models import build_model
from mvslib.neural.research import SparseMatches, rank_candidates, sparse_match_evidence


def main():
    torch.manual_seed(17)
    ids = torch.tensor([[8, 31, 74]])
    camera = torch.tensor([[16., 0., 15.5], [0., 16., 15.5], [0., 0., 1.]])
    intrinsics = camera.expand(1, 3, 3, 3).clone()
    poses = torch.eye(4).expand(1, 3, 4, 4).clone()
    poses[0, 1:, 0, 3] = torch.tensor([0.1, -0.1])
    batch = MVSBatch(
        rgb=torch.rand(1, 3, 3, 32, 32),
        K=intrinsics,
        world_to_camera=poses,
        bounds=torch.tensor([[0.5, 2.0]]),
        view_ids=ids,
        view_valid=torch.ones_like(ids, dtype=torch.bool),
    )
    model = build_model("mvsnet", depths=(4,), retain_evidence=True).eval()
    depths_m = torch.tensor([[0.5, 0.75, 1., 1.5]])
    proposals = torch.tensor([[True, True, True, False]])
    with torch.inference_mode():
        stage = model(batch, candidate_overrides={4: (depths_m, proposals)}).stages[0]

    # Anchor the match on feature pixel (x=3,y=4) using the stride-4 K.
    # The synthetic source offsets correspond to camera-Z 1 metre.
    ref_xy = torch.tensor([[[[3., 4.]], [[3., 4.]]]])
    src_xy = ref_xy + torch.tensor([[[[.4, 0.]], [[-.4, 0.]]]])
    observed = torch.tensor([[[True], [False]]])
    matches = SparseMatches(ids[:, 1:], ref_xy, src_xy, torch.ones_like(observed, dtype=torch.float32), observed)
    z = stage.candidates[0, :, 4, 3].reshape(1, 1, 1, -1).expand(1, 2, 1, -1)
    valid = stage.proposal_valid[0, :, 4, 3].reshape(1, 1, 1, -1).expand_as(z)
    evidence = sparse_match_evidence(matches, z, valid, stage.intrinsics, poses, ids)
    best = rank_candidates(-evidence.residual_px.movedim(-1, 1), z.movedim(-1, 1),
                           evidence.valid.movedim(-1, 1), count=1)
    assert best.index.flatten().tolist() == [2, -1]
    print("Pre-regularizer grid:", tuple(stage.pre_regularization.shape))
    print("Per-source native support grid:", tuple(stage.view_support.shape))
    print("Best external match slots:", best.index.flatten().tolist())


if __name__ == "__main__":
    main()
