"""Render the checked-in method matrix for GitHub without network access."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"docs/method_matrix.json"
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
    statuses = {
        "implemented":"Implemented and CPU-trained on synthetic data",
        "command_adapter":"Command and export-format fixtures",
        "indexed":"Indexed",
        "design_reference":"Design reference",
    }
    lines = [
        "# Method matrix", "",
        f"Public source revisions checked on {data['review_date']}.",
        "The commit date measures recency of the inspected revision. Weight entries record author references.",
        "See the per-method evidence before selecting a checkpoint. Artifact-specific redistribution remains unverified.",
        "", "[Machine-readable matrix](method_matrix.json) · [Reading index](PAPERS.md)", "",
        "| Method | Venue | MVSlib status | Pinned commit date | Code terms |",
        "|---|---|---|---|---|",
    ]
    for method in methods:
        venue = f"{method['venue']} {method['year'] or ''}".strip()
        license = method["code_license"]
        if method["code_license_url"]:
            license = f"[{license}]({method['code_license_url']})"
        lines.append(
            f"| {method['name']} | {venue} | {statuses[method['status']]} | "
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
            f"[Pinned author repository]({m['code']}/tree/{m['commit']}) · [README]({m['readme']})",
            "", f"Source entry points reviewed include {display_sources}.",
            "", f"**Weight release.** {m['weight_release']}.", "",
            *([f"[Weight source]({m['weight_source']}) · Rechecked {m['source_rechecked']}.", ""]
              if "source_rechecked" in m else []),
            *([f"**MVSlib evidence.** {m['reproduction_status']}.", ""]
              if "reproduction_status" in m else []),
            "| Area | Module | Author design and MVSlib boundary |", "|---|---|---|",
        ])
        for group, keys in GROUPS:
            for i, key in enumerate(keys):
                label = LABELS.get(key,key.replace("_"," ").capitalize())
                lines.append(f"| {group if i == 0 else ''} | {label} | {m[key]} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    SOURCE.with_name("METHOD_MATRIX.md").write_text(render(data),encoding="utf-8")
