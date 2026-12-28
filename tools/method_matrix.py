"""Render the checked-in method matrix for GitHub without network access."""

from algorithm_tables import ROOT, read, status

GROUPS = (
    ("Network", ("architecture","feature","interaction","camera","hypotheses")),
    ("Matching", ("warping","cost_volume","aggregation","regularization","cascade")),
    ("Prediction and evaluation", ("readout","confidence","loss","fusion","protocol")),
    ("Integration", ("integration","reuse","adapter_boundary")),
)
LABELS = {
    "camera":"Camera geometry", "hypotheses":"Depth candidates", "warping":"Homography warping",
    "interaction":"Cross-view interaction", "cascade":"Stage schedule",
    "reuse":"Reusable primitives", "adapter_boundary":"Semantics to preserve",
    "protocol":"Datasets and evaluation",
}


def render(data):
    methods = data["methods"]
    lines = [
        "# Method matrix", "",
        f"Public source revisions checked on {data['review_date']}.",
        "The commit date measures recency of the inspected revision. Weight entries record author references.",
        "See the per-method evidence before selecting a checkpoint. Artifact-specific redistribution remains unverified.",
        "", "[Machine-readable matrix](../mvslib/algorithms.json) · [Reading index](PAPERS.md)", "",
        "| Method | Venue | MVSlib status | Pinned commit date | Code terms |",
        "|---|---|---|---|---|",
    ]
    for method in methods:
        venue = f"{method['venue']} {method['year'] or ''}".strip()
        license = method["code_license"]
        if method["code_license_url"]:
            license = f"[{license}]({method['code_license_url']})"
        lines.append(
            f"| {method['name']} | {venue} | {status(method)} | "
            f"{method['last_commit_date']} | {license} |"
        )
    lines.extend([
        "", "See [model support](MODEL_SUPPORT.md) for experimental scope. Author benchmark claims belong to their original papers.",
        "The legacy CasMVSNet command adapter remains available alongside its native implementation.",
        "",
    ])
    for m in methods:
        display_sources = ", ".join(f"[{path}]({url})" for path,url in m["source_files"].items())
        lines.extend([
            f"## {m['name']}", "",
            f"{m['title']}. [Publication]({m['paper']}) · "
            f"[Author repository]({m['code']}/tree/{m['commit']}) · [README]({m['readme']})"
            if m['commit'] else " · ".join(filter(None,(f"{m['title']}. [Publication]({m['paper']})",
                                     f"[Author repository]({m['code']})" if m['code'] else None))),
            "", *( [f"Source entry points reviewed include {display_sources}."] if display_sources else []),
            "", f"**Weight release.** {m['weight_release']}.", "",
            *([f"[Weight source]({m['weight_source']}) · Rechecked {m['source_rechecked']}.", ""]
              if "source_rechecked" in m else []),
            *([f"**Runtime.** {m['environment']}.",""] if m.get("environment") else []),
            *([f"**Next integration gate.** {m['next_step']}",""] if m.get("next_step") else []),
        ])
        if "feature" not in m:
            continue
        lines.extend([
            "| Area | Module | Author design and MVSlib boundary |", "|---|---|---|",
        ])
        for group, keys in GROUPS:
            for i, key in enumerate(keys):
                label = LABELS.get(key,key.replace("_"," ").capitalize())
                lines.append(f"| {group if i == 0 else ''} | {label} | {m[key]} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    (ROOT/'docs/METHOD_MATRIX.md').write_text(render(read()),encoding='utf-8')
