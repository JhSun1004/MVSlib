"""Fixed-query coverage and redundancy with explicit reference provenance."""

import numpy as np


def coverage_prefix(support, reference_ids, *, baseline=None):
    """Summarize distinct supporting references in a fixed query order.

    Each Boolean row is the support of one physical reference. Pixels from
    the same reference must have been deduplicated when creating that row.
    A baseline, if given, is support on the same full population and order.
    """
    support = np.asarray(support)
    if (support.ndim != 2 or support.dtype != np.bool_ or not all(support.shape)
            or len(reference_ids) != support.shape[0]
            or any(type(i) is not int or i < 0 for i in reference_ids)
            or len(set(reference_ids)) != len(reference_ids)):
        raise ValueError("Expected Boolean query support for distinct physical references")
    population = support.shape[1]
    counts = np.zeros(population, dtype=np.int32)
    prefix = []
    for ref, observed in zip(reference_ids, support, strict=True):
        seen = counts > 0
        new = int(np.count_nonzero(observed & ~seen))
        repeat = int(np.count_nonzero(observed & seen))
        counts += observed
        prefix.append(dict(reference=ref, newly_covered=new, repeated=repeat,
                           total_covered=int(np.count_nonzero(counts))))
    histogram = np.bincount(counts, minlength=len(reference_ids) + 1)
    result = dict(population=population, prefix=prefix, covered=int(population - histogram[0]),
                  supporting_references_histogram=histogram.tolist(),
                  multiply_covered=int(histogram[2:].sum()),
                  excess_reference_contributions=sum(row["repeated"] for row in prefix),
                  fixed_union_removal=[
                      dict(reference=ref, lost_if_removed=int(np.count_nonzero(row & (counts == 1))))
                      for ref, row in zip(reference_ids, support, strict=True)
                  ])
    if baseline is not None:
        baseline = np.asarray(baseline)
        if baseline.shape != (population,) or baseline.dtype != np.bool_:
            raise ValueError("Baseline must be Boolean on the same ordered query population")
        seen = counts > 0
        result["paired"] = dict(new=int(np.count_nonzero(seen & ~baseline)),
                                lost=int(np.count_nonzero(~seen & baseline)),
                                retained=int(np.count_nonzero(seen & baseline)))
    return result


def refusion_delta(full, without_reference):
    """Compare observed coverage after a real re-fusion on one fixed population."""
    full, without_reference = np.asarray(full), np.asarray(without_reference)
    if (full.ndim != 1 or full.shape != without_reference.shape or not full.size
            or full.dtype != np.bool_ or without_reference.dtype != np.bool_):
        raise ValueError("Re-fusion coverage needs Boolean vectors on one ordered population")
    lost = int(np.count_nonzero(full & ~without_reference))
    gained = int(np.count_nonzero(~full & without_reference))
    return dict(population=full.size, lost_if_removed=lost, gained_if_removed=gained,
                net_contribution=lost-gained)
