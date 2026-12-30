"""Render release, algorithm and benchmark navigation from the same directory."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"mvslib/algorithms.json"
LEVELS = (
    "Publication indexed or author source analysed",
    "Pinned executable route with contract checks",
    "Independent reusable component verified",
    "Complete graph forward executed",
    "Optimizer update and checkpoint recovery executed",
    "Author checkpoint and numerical comparison against the pinned author graph",
    "Formal benchmark reproduced",
)


def read():
    return json.loads(SOURCE.read_text(encoding="utf-8"))


def link(label, url):
    return f"[{label}]({url})" if url else "—"


def status(method):
    if method.get("design_reference"):
        return "Design reference"
    if method["paths"]:
        return "Verified runtime" if max(p["level"] for p in method["paths"]) >= 3 else "Adapter route"
    return "Source analysis" if method["source_files"] else "Indexed"


def title(method):
    return f"{method['venue']} {method['year'] or ''}".strip()


def _routes(method, prefix):
    def route(path):
        release = f"v0.2 L{path['level_v020']}" if path["level_v020"] is not None else "draft only"
        return f"{link(path['id'],prefix+path['entry'])} L{path['level']} ({release})"
    return "<br>".join(map(route,method["paths"])) or status(method)


def homepage(data):
    lines = [
        "## Algorithms with Code", "",
        "The released baseline is [v0.2.0](https://github.com/JhSun1004/MVSlib/releases/tag/v0.2.0).",
        "Draft routes below use the development checkout. Author weight links are provisioning references.",
        "The table follows the method-first navigation of [PFLlib](https://github.com/TsingZ0/PFLlib).", "",
        "| Method | Venue | Paper | Author | Weights | MVSlib route | Train / predict | Config and evidence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in sorted((m for m in data["methods"] if "batch" in m),key=lambda m:m["batch"]):
        train = [p["id"] for p in m["paths"] if "train" in p["commands"]]
        predict = [p["id"] for p in m["paths"] if "predict" in p["commands"]]
        links = [link(p["id"]+" config",p["config"]) for p in m["paths"] if p.get("config")]
        links += [link("evidence", ref) for ref in dict.fromkeys(p["verification"] for p in m["paths"])]
        lines.append(
            f"| {m['name']} | {title(m)} | {link(m['title'],m['paper'])} | {link('code',m['code'])} | "
            f"{link('author entry',m.get('weight_source'))} | {_routes(m,'')} | "
            f"{', '.join(train) or '—'} / {', '.join(predict) or '—'} | "
            f"{', '.join(links) or link('source and requirements','docs/METHOD_MATRIX.md')} |"
        )
    lines.extend(["","[Support levels](docs/MODEL_SUPPORT.md) · [Benchmark matrix](docs/BENCHMARK_MATRIX.md) · "
                  "[Method details](docs/METHOD_MATRIX.md) · [Machine-readable directory](mvslib/algorithms.json)"])
    return "\n".join(lines)


def write_support(data):
    lines = ["# Model support","","Support levels attach to an individual path and protocol.","",
             "| Level | Evidence |","|---|---|",
             *(f"| L{i} | {state} |" for i,state in enumerate(LEVELS)),
             "","| Model | Runtime path | Draft | v0.2.0 | Evidence |","|---|---|---:|---:|---|"]
    records = []
    for m in data["methods"]:
        for p in m["paths"]:
            released = "—" if p["level_v020"] is None else f"L{p['level_v020']}"
            evidence = ", ".join(s.replace("_"," ") for s in p["evidence"])
            lines.append(f"| {m['name']} | {link(p['id'],'../'+p['entry'])} | L{p['level']} | {released} | "
                         f"{evidence}. {link('Protocol','../'+p['verification'])} |")
            records.append({key:p[key] for key in ("model","path","level","evidence")})
    lines += ["","Use `mvslib list-models --all` for source-analysis and literature records.",
              "See the [platform quickstart](ALGORITHM_PLATFORM.md) and [method matrix](METHOD_MATRIX.md).",
              "No path has a recorded formal L6 reproduction."]
    (ROOT/"docs/MODEL_SUPPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    legacy = dict(schema=1,support=records,official_reproductions=data["official_reproductions"])
    (ROOT/"docs/model_support.json").write_text(json.dumps(legacy,indent=2)+"\n")


def write_paper_scores(targets):
    path = ROOT/read()["paper_results"]
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    names = [m["name"] for m in targets]
    by_name = {name:[] for name in names}
    for row in records:
        if not row["table"] or not row["source"].startswith("https://") or not row["metrics"]:
            raise ValueError("Paper results need a primary source, table and metrics")
        by_name[row["method"]].append(row)
    keys = ("method","dataset","split","variant","training_data","views","resolution","fusion","protocol","unit","table")
    lines = ["# Paper-reported benchmark results", "",
             "Track A records author-reported numbers from primary papers or author supplements. "
             "Views count the reference if stated. Blank metadata was left unresolved. Values retain their original units "
             "and rounded presentation. Separate splits and variants are not ranked together.", "",
             "| Method | Dataset | Split | Variant | Training data | Views | Resolution | Fusion | Evaluation | Unit | Paper table | Reported values |",
             "|---|---|---|---|---|---:|---|---|---|---|---|---|"]
    ordered = [row for name in names for row in by_name[name]]
    for row in ordered:
        values = [str(row[key]) if row[key] is not None else "" for key in keys]
        values[-1] = link(row["table"],row["source"])
        values.append("; ".join(f"{k.replace('_',' ')} {v}" for k,v in row["metrics"].items()))
        lines.append("| "+" | ".join(values)+" |")
    (ROOT/"docs/PAPER_BENCHMARKS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (ROOT/"docs/paper_benchmarks.csv").open("w",encoding="utf-8",newline="") as f:
        metrics = sorted({k for row in ordered for k in row["metrics"]})
        writer = csv.DictWriter(f,fieldnames=[*keys,"source",*metrics],lineterminator="\n")
        writer.writeheader()
        for row in ordered:
            writer.writerow({**{k:row[k] for k in (*keys,"source")},**row["metrics"]})
    return len(ordered),sum(bool(rows) for rows in by_name.values())


def write_benchmark(data):
    by_name = {m["name"]:m for m in data["methods"]}
    targets = [by_name[name] for name in data["benchmark_targets"]]
    lines = [
        "# Benchmark matrix", "",
        "The first 20 targets are a roadmap to executable integrations. The training goal is "
        "at least eight verified paths. The status column reflects actual evidence.", "",
        "| Method | Technical route | Status | External runtime | Verified MVSlib data |",
        "|---|---|---|---|---|",
    ]
    for m in targets:
        datasets = dict.fromkeys(d for path in m["paths"] for d in path.get("datasets",[]))
        lines.append(f"| {m['name']} | {m['architecture']} | {status(m)} | {m['environment']} | "
                     f"{', '.join(datasets) or '—'} |")
    lines += ["","The following ledgers use distinct protocols. An empty cell represents a missing result. Track C contains a [replayed single-scene TRAIN comparison](BENCHMARK_REPLAY.md). The MVSNet TensorFlow native-grid result uses a different image grid and remains in [verification notes](V04_VERIFICATION.md). [Protocol-resolved engineering results](ENGINEERING_BENCHMARKS.md) separately record native, common, and diagnostic fusion."]
    for track,description in data["score_tracks"].items():
        if track == "A":
            rows,methods = write_paper_scores(targets)
            lines += ["",f"## A · {description}","",
                      f"{rows} author-reported rows across {methods} methods. "
                      "[Paper table ledger](PAPER_BENCHMARKS.md) · [CSV](paper_benchmarks.csv) · [JSON](paper_benchmarks.json)"]
            continue
        lines += ["",f"## {track} · {description}","",
                  "| Method | Dataset and protocol | Accuracy | Completeness | Overall | F-score | Evidence |",
                  "|---|---|---:|---:|---:|---:|---|"]
        scores = {r["method"]:r for r in data.get("scores",[]) if r["track"]==track}
        for m in targets:
            s=scores.get(m["name"],{})
            values = [str(s.get(k,"")) for k in ("protocol","accuracy","completeness","overall","f")]
            lines.append("| "+" | ".join([m["name"],*values,link("source",s["evidence"] if s["evidence"].startswith("https://") else "../"+s["evidence"]) if s else ""])+" |")
    (ROOT/"docs/BENCHMARK_MATRIX.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def write_engineering_benchmarks(data):
    path = ROOT / data["engineering_results"]
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if ledger["schema_version"] != 1:
        raise ValueError("Unsupported engineering benchmark schema")
    lines = [
        "# Protocol-resolved engineering benchmarks", "",
        "Each row preserves the exact input and fusion scope. These scan17 measurements use",
        "the seeded MVSlib DTU evaluator. A fixed-input run with the native fusion procedure",
        "does not establish reproduction of a paper's full author protocol.", "",
        "| Method | Protocol | Input W×H | References × sources | Points | Accuracy / Completeness / Overall (mm) | F@0.5 / 1 / 2 / 4 mm | Status |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    for row in ledger["rows"]:
        sizes = row["input_hw"]
        if isinstance(sizes[0], int):
            sizes = [sizes]
        size = " + ".join(f"{w}×{h}" for h, w in sizes)
        refs = row["references"] if row["references"] is not None else "—"
        m = row["metrics"]
        if m is None:
            points = aco = f = "—"
        else:
            assert [t["threshold_mm"] for t in m["thresholds"]] == ledger["thresholds_mm"]
            points = f"{m['prediction_points']:,}"
            aco = " / ".join(f"{m[k]:.6f}" for k in ("accuracy_mm", "completeness_mm", "overall_mm"))
            f = " / ".join(f"{t['f']:.2%}" for t in m["thresholds"])
        state = {"independently_scored": "Independent score", "cpu_intake": "CPU input verified"}[row["state"]]
        lines.append(f"| {row['method']} | {row['label']} | {size} | {refs} × {row['ordered_inference_sources']} | {points} | {aco} | {f} | {state} |")
    lines += [
        "", "The three COLMAP rows share one geometric PatchMatch run. Their matching time",
        "represents the same computation. Native fusion consumes sparse track co-visibility.",
        "The single-pixel row diagnoses an empty sparse model and is excluded from method rankings.",
        "Common fusion uses the calibrated four-source list, two votes, 6 mm and 1 px.",
        "In the native CER-MVS row the two input sizes belong to two separate passes.", "",
        "[JSON ledger with resources and fixed-query gains/losses](engineering_benchmarks.json)",
        "", "[COLMAP Stereo Fusion 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/mvs/fusion.cc)",
        "· [Known-camera FAQ](https://colmap.github.io/faq.html#reconstruct-sparse-dense-model-from-known-camera-poses)",
    ]
    (ROOT / "docs/ENGINEERING_BENCHMARKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_all(data):
    p = ROOT/"README.md"
    original = p.read_text(encoding="utf-8")
    before,rest = original.split("<!-- algorithms:start -->",1)
    _,after = rest.split("<!-- algorithms:end -->",1)
    p.write_text(before+"<!-- algorithms:start -->\n"+homepage(data)+"\n<!-- algorithms:end -->"+after,
                 encoding="utf-8")
    write_support(data)
    write_benchmark(data)
    write_engineering_benchmarks(data)


if __name__ == "__main__":
    render_all(read())
