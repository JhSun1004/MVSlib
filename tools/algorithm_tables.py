"""Render release, algorithm and benchmark navigation from the same directory."""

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
    lines += ["","The following ledgers use distinct protocols. An empty cell represents a missing result. Track C currently contains a single TRAIN scene engineering comparison. The MVSNet TensorFlow native-grid result uses a different image grid and remains in [verification notes](V04_VERIFICATION.md)."]
    for track,description in data["score_tracks"].items():
        lines += ["",f"## {track} · {description}","",
                  "| Method | Dataset and protocol | Accuracy | Completeness | Overall | F-score | Evidence |",
                  "|---|---|---:|---:|---:|---:|---|"]
        scores = {r["method"]:r for r in data.get("scores",[]) if r["track"]==track}
        for m in targets:
            s=scores.get(m["name"],{})
            values = [str(s.get(k,"")) for k in ("protocol","accuracy","completeness","overall","f")]
            lines.append("| "+" | ".join([m["name"],*values,link("source",s["evidence"] if s["evidence"].startswith("https://") else "../"+s["evidence"]) if s else ""])+" |")
    (ROOT/"docs/BENCHMARK_MATRIX.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def render_all(data):
    p = ROOT/"README.md"
    original = p.read_text(encoding="utf-8")
    before,rest = original.split("<!-- algorithms:start -->",1)
    _,after = rest.split("<!-- algorithms:end -->",1)
    p.write_text(before+"<!-- algorithms:start -->\n"+homepage(data)+"\n<!-- algorithms:end -->"+after,
                 encoding="utf-8")
    write_support(data)
    write_benchmark(data)


if __name__ == "__main__":
    render_all(read())
