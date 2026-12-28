"""Public example of an explicitly imported candidate-volume component."""

from mvslib.neural.registry import register
from mvslib.neural.volume import plane_sweep


@register("volume","tutorial_plane_sweep")
def calibrated_plane_sweep(request):
    """Delegate to the reference warp with the same declared source layout."""
    return plane_sweep(request)
