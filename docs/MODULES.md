# Component contracts

Use `mvslib modules` to inspect the registry. To add a component, import it explicitly in a trusted Python process before creating the configuration. JSON selects registered names. It does not load executable paths.

| Name | Callable inputs | Expected output |
|---|---|---|
| feature | normalized RGB [H,W,3] | finite [H,W,C] |
| candidate | Config | positive ascending camera-Z [D] in mm |
| match | reference and warped source features | lower-is-better [H,W] |
| aggregate | per-source cost and validity [S,H,W], Config | [H,W] |
| regularize | cost [D,H,W], validity mask | cost [D,H,W] |
| readout | slot probabilities [D,H,W], depth axis [D] | depth [H,W] |
| confidence | slot probabilities [D,H,W] | confidence [H,W] |
| fusion | views, ordered pairs, depth/confidence by physical ID, Config | XYZ [N,3], RGB [N,3] in [0,1] |

The CPU sweep uses a global depth axis. Pixel-dependent neural cascade axes need their own upstream implementation. Extension points operate on these explicit interfaces, so arbitrary neural checkpoints are not automatically interchangeable.

## Minimal independent module

~~~python
from pathlib import Path
import numpy as np
from mvslib import register
from mvslib.core import Config
from mvslib.benchmark import run

@register("match", "clipped_l1")
def clipped_l1(ref, warped):
    return np.minimum(np.abs(ref - warped), 0.15).mean(axis=-1)

config = Config(match="clipped_l1")
scene = Path("runs/example")
report, distances = run(scene, Path("runs/clipped"), config, scene/"reference.npy")
print(report["overall_mm"])
~~~

Features are extracted independently per view. A reference pixel is backprojected at camera-Z, transformed into each source, then bilinearly sampled. Votes exclude invalid projections. The optional box filter renormalizes over valid pixels. Unsupported pixels output zero depth and confidence. The consistency filter checks nearest-pixel source depth, confidence, reverse pixel distance and depth in both cameras. The unfiltered control keeps positive depth pixels passing confidence. Both outputs can contain repeated surface samples.

Keep the pair order, preprocessing, world frame and valid domain fixed. A newly covered reference can be offset by a loss elsewhere. Always examine gain, loss, retention and both distance directions. Check point count and scene-specific failure cases before drawing any conclusion.
