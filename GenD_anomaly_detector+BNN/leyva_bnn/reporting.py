"""Paper-style posterior visualization and mAP tables, with explicit caveats."""
import html
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
from .metrics import generator, read_scores
from .workflows import new_directory, write_json, write_rows


def render_score_plots(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    groups = OrderedDict()
    for r in rows:
        key = (r.get("dataset") or "unspecified") + " / " + ("Real" if r["label"] == "real" else generator(r))
        groups.setdefault(key, []).append(float(r["genuine_score"]))
    statistics = []
    fig, axis = plt.subplots(figsize=(9, 5))
    all_values = np.asarray([float(r["genuine_score"]) for r in rows])
    for name, values in groups.items():
        v = np.asarray(values)
        step = max(1, int(np.ceil(len(v)/10000)))
        idx = np.arange(0, len(v), step)
        axis.scatter(idx+1, v[idx], s=5, alpha=.5, label=name)
        statistics.append({"group": name, "count": len(v), "mean": float(v.mean()),
                           "score_std": float(v.std()), "min": float(v.min()),
                           "q05": float(np.quantile(v, .05)), "median": float(np.median(v)),
                           "q95": float(np.quantile(v, .95)), "max": float(v.max()), "plotted": len(idx)})
    axis.set_xscale("log")
    if np.all(all_values > 0):
        axis.set_yscale("log")
    axis.set_xlabel("Sample index within group (file order)")
    axis.set_ylabel("Posterior predictive mean (raw network score)")
    axis.set_title(rows[0]["split"] + " score distribution; unit=" + rows[0]["score_unit"])
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out/"posterior_scores.png"), dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(9, 5))
    bins = np.histogram_bin_edges(all_values, bins=min(40, max(5, int(np.sqrt(len(all_values))))))
    for name, values in groups.items():
        axis.hist(values, bins=bins, density=True, histtype="step", linewidth=1.5, label=name)
    axis.set_xlabel("Raw network score (higher = real)")
    axis.set_ylabel("Density")
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out/"score_histogram.png"), dpi=150)
    plt.close(fig)
    write_rows(out/"score_statistics.csv", statistics)


def plot_scores(scores, out):
    rows = read_scores(scores)
    out = new_directory(out)
    render_score_plots(rows, out)
    result = {"split": rows[0]["split"], "score_unit": rows[0]["score_unit"], "samples": len(rows),
              "threshold_selected": False, "score_transform": "none",
              "purpose": "Inspect validation scores, then explicitly set a manual threshold"}
    write_json(out/"plot_metadata.json", result)
    return result


def render_report(result, table, out):
    esc = lambda x: html.escape(str(x))
    headings = ["Method", "Dataset", "Synthesizer", "Training_fraction", "Condition", "Severity", "mAP", "Real", "Fake", "Score_unit"]
    body = "".join("<tr>" + "".join("<td>"+esc("{:.4f}".format(r[k]) if k == "mAP" else r[k])+"</td>" for k in headings)+"</tr>" for r in table)
    content = '<!doctype html><meta charset="utf-8"><title>Leyva-style experiment report</title>'
    content += '<style>body{font-family:Arial,sans-serif;max-width:1100px;margin:32px auto;line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}img{max-width:100%}</style>'
    content += '<h1>Leyva-style experiment report</h1><p>Split: '+esc(result["split"])+'. Unit: '+esc(result["score_unit"])+'. Overall mAP: '+esc("{:.4f}".format(result["mAP"]))+'</p>'
    content += '<p>'+esc(result["mAP_definition"])+'. '+esc(result["paper_alignment_limit"])+'</p>'
    content += '<p>Continuous scores determine AP/mAP; a manual threshold only determines hard labels. Raw scores are not P(real).</p>'
    content += '<table><tr>'+''.join('<th>'+esc(k)+'</th>' for k in headings)+'</tr>'+body+'</table>'
    content += '<h2>Score distributions</h2><img src="posterior_scores.png"><img src="score_histogram.png">'
    if "manual_threshold" in result:
        content += '<p>Manual validation threshold: '+esc(result["manual_threshold"])+'. score &lt; threshold means fake.</p>'
    (out/"report.html").write_text(content, encoding="utf-8")


def compare_results(results, out):
    """Collect actual per-generator/fraction/condition mAP rows, never invent runs."""
    tables, definitions, units = [], set(), set()
    for path in results:
        record = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        definitions.add(record["mAP_definition"])
        units.add(record["score_unit"])
        tables.extend(record["per_synthesizer"])
    if len(definitions) != 1 or len(units) != 1 or not tables:
        raise ValueError("Compare only a common mAP definition and score unit")
    keys = [tuple(str(r[k]) for k in ("Method", "Dataset", "Synthesizer", "Training_fraction", "Condition", "Severity")) for r in tables]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate result cell; give runs distinct method labels")
    out = new_directory(out)
    write_rows(out/"paper_comparison.csv", tables)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, family, xlabel in zip(axes, ("blur", "jpeg", "resize"), ("Gaussian radius (pixels)", "JPEG quality (1-100)", "Resize factor")):
        groups = OrderedDict()
        for r in tables:
            if r["Condition"] == family:
                key = (r["Method"], r["Dataset"], r["Synthesizer"], str(r["Training_fraction"]))
                groups.setdefault(key, []).append((float(r["Severity"]), float(r["mAP"])))
        for key, values in groups.items():
            values = sorted(values)
            ax.plot([v[0] for v in values], [v[1] for v in values], marker="o", label=" / ".join(key[:3]))
        ax.set(xlabel=xlabel, ylabel="mAP", ylim=(0, 1))
        ax.grid(alpha=.3)
        if groups:
            ax.legend(fontsize=6)
        else:
            ax.text(.5, .5, "No measured runs", ha="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(str(out/"postprocessing_mAP.png"), dpi=150)
    plt.close(fig)
    return {"rows": len(tables), "score_unit": next(iter(units)), "source_results": list(results)}
