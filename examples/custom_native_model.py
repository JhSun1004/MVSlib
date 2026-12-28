"""Public example of a separately registered native model."""

from mvslib.neural.models import mvsnet
from mvslib.neural.registry import register


@register("model", "tutorial_inverse_mvs")
def tutorial_inverse_mvs(**options):
    """Use the existing native MVSNet graph with an explicit inverse-depth default."""
    options.setdefault("hypothesis", "inverse")
    return mvsnet(**options)
