"""Optional read-only observations around CER-MVS-style update blocks."""

from time import perf_counter

import numpy as np
import torch


class RecurrentUpdateTrace:
    """Record updater timings and unmodified inverse-depth states for one reference.

    The author updater receives (state, context, disparity, correlations, stage).
    The enclosing graph replaces disparity after each update, so a detached
    pre-update state remains usable without copying during the forward.
    """

    def __init__(self, update_block):
        self.block = update_block
        self.rows = []

    def __enter__(self):
        self.rows.clear()
        self._pre = self.block.register_forward_pre_hook(self._before)
        self._post = self.block.register_forward_hook(self._after)
        return self

    def __exit__(self, *_):
        self._pre.remove()
        self._post.remove()

    def _before(self, _, args):
        disparity, stage = args[2], args[4]
        if disparity.ndim != 4 or tuple(disparity.shape[:2]) != (1, 1):
            raise ValueError("Recurrent trace expects one reference and one inverse-depth channel")
        device = disparity.device
        row = dict(stage=int(stage), pre_disparity=disparity.detach(), device=device)
        if device.type == "cuda":
            row["cuda_start"] = torch.cuda.Event(enable_timing=True)
            row["cuda_end"] = torch.cuda.Event(enable_timing=True)
            row["allocated_before_bytes"] = torch.cuda.memory_allocated(device)
            row["cuda_start"].record(torch.cuda.current_stream(device))
        row["wall_start"] = perf_counter()
        self.rows.append(row)

    def _after(self, *_):
        row = self.rows[-1]
        row["update_host_wall_s"] = perf_counter() - row.pop("wall_start")
        if row["device"].type == "cuda":
            row["cuda_end"].record(torch.cuda.current_stream(row["device"]))
            row["allocated_after_bytes"] = torch.cuda.memory_allocated(row["device"])

    def finish(self, scaled_final_disparity, *, scale, millimetres_per_unit=1.):
        """Return states in camera-Z mm and observed update-only timings.

        The final tensor already contains the author's disparity scale.
        Pre-update tensors are unscaled. Keep evaluation labels out of this
        observer; use the returned states for independent offline scoring.
        """
        if not self.rows or not np.isfinite([scale, millimetres_per_unit]).all() or min(scale, millimetres_per_unit) <= 0:
            raise ValueError("A completed trace and positive disparity scale and unit are required")
        device = self.rows[0]["device"]
        shape = self.rows[0]["pre_disparity"].shape
        if scaled_final_disparity.shape != shape or scaled_final_disparity.device != device:
            raise ValueError("Final disparity must be on the same reference raster and device")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        states = [row["pre_disparity"].float().cpu().numpy()[0, 0] * scale for row in self.rows]
        states.append(scaled_final_disparity.detach().float().cpu().numpy()[0, 0])
        inverse_z = np.stack(states)
        depth = np.full(inverse_z.shape, np.nan, dtype=np.float32)
        np.divide(millimetres_per_unit, inverse_z, out=depth,
                  where=np.isfinite(inverse_z) & (inverse_z > 0))
        rows = []
        for i, row in enumerate(self.rows, 1):
            stats = {k: v for k, v in row.items() if k in
                     ("stage", "update_host_wall_s", "allocated_before_bytes", "allocated_after_bytes")}
            if device.type == "cuda":
                stats["update_cuda_ms"] = row["cuda_start"].elapsed_time(row["cuda_end"])
            rows.append(dict(iteration=i, **stats))
        return depth, rows
