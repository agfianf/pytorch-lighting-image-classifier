"""One self-contained page per training run: opens from the ClearML artifact or from disk, without a network."""
import base64
import html
import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

from src.report.charts import confusion_table, line_chart, share_bar
from src.report.evaluate import FEW_IMAGES, SplitResult, Sweep, Threshold

CSS = """
:root{color-scheme:light;--page:#f6f6f6;--card:#fff;--ink:#191919;--soft:#666;--rule:#e4e4e4;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--shade:37,125,224;--good:#006c10;--bad:#b3261e;--warn:#fbb315}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--rule:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--shade:51,140,237;--good:#0aac23;--bad:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1200px;margin:auto;padding:28px 20px 60px}h1{font-size:26px;margin:0 0 4px;overflow-wrap:anywhere}h2{font-size:19px;margin:36px 0 10px}h3{font-size:14px;margin:0 0 8px}
p{margin:0 0 10px;text-wrap:pretty}.muted,small{color:var(--soft)}.card{background:var(--card);border:1px solid var(--rule);border-radius:8px;padding:16px;min-width:0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:14px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}
.tile b{display:block;font-size:26px;font-weight:600;line-height:1.25}.tile span{color:var(--soft);font-size:13px}
ul.find{list-style:none;margin:0;padding:0}ul.find li{padding:7px 0;border-top:1px solid var(--rule);display:flex;gap:10px}ul.find li:first-child{border:0}ul.find b{flex:0 0 62px;font-weight:600}.g{color:var(--good)}.w b{color:var(--ink)}.w b:before{content:"";display:inline-block;width:9px;height:9px;border-radius:2px;background:var(--warn);margin-right:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:left;white-space:nowrap}th{font-weight:600;font-size:13px}td.n,th.n{text-align:right}tr.pick td{background:rgba(var(--shade),.12)}
.cm td.cell{background:rgba(var(--shade),calc(var(--v)*.85 + .03));text-align:center}.cm td small{display:block}.cm td.dark,.cm td.dark small{color:#fff}
svg{width:100%;height:auto;display:block}svg text{fill:var(--soft);font-size:12px}.grid{stroke:var(--rule)}.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.line.s1{stroke:var(--s1)}.line.s2{stroke:var(--s2)}.line.s3{stroke:var(--s3)}.dot.s1{fill:var(--s1)}.dot.s2{fill:var(--s2)}.dot.s3{fill:var(--s3)}
.mark{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}.col rect{fill:transparent}.col line{stroke:var(--soft);opacity:0}.col:hover line{opacity:.7}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;color:var(--soft);margin:0 0 6px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}i.s1,b.s1{background:var(--s1)}i.s2,b.s2{background:var(--s2)}i.s3,b.s3{background:var(--s3)}i.s4,b.s4{background:var(--s4)}
.share{display:flex;gap:2px;height:28px;margin-bottom:8px}.share b{border-radius:4px;min-width:2px;flex-basis:0}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}.gallery figure{margin:0;min-width:0}.gallery img{width:100%;aspect-ratio:1;object-fit:contain;background:var(--page);border-radius:6px;display:block}.gallery figcaption{font-size:12px;overflow-wrap:anywhere;margin-top:4px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--card);padding:6px 9px;border-radius:6px;font-size:12px;white-space:pre;display:none;z-index:9}
"""

JS = """
const t=document.getElementById('tip');addEventListener('pointermove',e=>{const h=e.target.closest('[data-tip]');if(!h){t.style.display='none';return}
t.textContent=h.dataset.tip;t.style.display='block';t.style.left=Math.min(e.clientX+14,innerWidth-t.offsetWidth-8)+'px';t.style.top=Math.min(e.clientY+14,innerHeight-t.offsetHeight-8)+'px'})
"""


@dataclass
class ReportData:
    title: str
    subtitle: str
    classes: List[str]
    train_counts: Dict[str, int]
    results: List[SplitResult]  # validation first, then test
    epochs: List[Dict[str, float]] = field(default_factory=list)
    best_epoch: Optional[int] = None  # 1-based
    epoch_time: Dict[str, float] = field(default_factory=dict)
    copies_found: int = 0
    copies_removed: int = 0
    label_conflicts: int = 0
    sweep: Optional[Sweep] = None
    test_at_best: Optional[Threshold] = None
    params: Dict[str, Any] = field(default_factory=dict)
    machine: Dict[str, str] = field(default_factory=dict)


def esc(value) -> str:
    return html.escape(str(value))


def pct(value: float, digits: int = 1) -> str:
    return "–" if value != value else f"{value:.{digits}%}"


def table(head: List[str], rows: List[List[str]], numeric_from: int = 1, pick: Optional[int] = None) -> str:
    def cls(i):
        return ' class="n"' if i >= numeric_from else ""

    top = "".join(f"<th{cls(i)}>{esc(h)}</th>" for i, h in enumerate(head))
    body = "".join(f"<tr{' class=pick' if k == pick else ''}>" + "".join(f"<td{cls(i)}>{esc(c)}</td>" for i, c in enumerate(r)) + "</tr>" for k, r in enumerate(rows))
    return f'<div class="scroll"><table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'


def thumbnail(path: str, side: int = 220) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def findings(d: ReportData) -> List[tuple]:
    """(good or check, sentence) in plain language, the ones that change what you do first."""
    out = []
    for r in d.results:
        gain = r.accuracy - r.majority_share
        if gain < 0.02:
            common = r.classes[int(max(range(len(r.classes)), key=lambda i: (r.labels == i).sum()))]
            out.append(("check", f"On the {r.name} images the model is right {pct(r.accuracy)} of the time, but always answering “{common}” would give {pct(r.majority_share)}. Look at the results per class, not at the accuracy."))
        for row in r.per_class():
            if row["images"] == 0:
                out.append(("check", f"The {r.name} images hold no “{row['class']}”, so nothing is known about that class there."))
            elif row["images"] < FEW_IMAGES:
                out.append(("check", f"The {r.name} images hold only {row['images']} of “{row['class']}” ({row['found']} found). One image changes its recall by {pct(1 / row['images'], 0)}, so add more before comparing models on it."))
            elif row["recall"] < 0.8:
                out.append(("check", f"The model misses {row['images'] - row['found']} of the {row['images']} “{row['class']}” {r.name} images."))
    kept = d.copies_found - d.copies_removed
    if kept:
        out.append(("check", f"{kept} training images are identical to a validation or test image, so the results are better than the model is. Turn 4_Custom/remove_copies on."))
    elif d.copies_removed:
        out.append(("good", f"{d.copies_removed} training images were identical to a validation or test image and were left out of training."))
    else:
        out.append(("good", "No training image is identical to a validation or test image."))
    if d.label_conflicts:
        out.append(("check", f"{d.label_conflicts} image(s) appear with two different labels. They are listed in ClearML under Plots, “Data check”."))
    if d.epochs and d.best_epoch:
        n = len(d.epochs)
        if n >= 5 and d.best_epoch >= n - 1:
            out.append(("check", f"The best epoch is {d.best_epoch} of {n}, so the model was still improving. More epochs may help."))
        last = d.epochs[-1]
        low = min(e["val_loss"] for e in d.epochs)
        if n >= 5 and last["val_loss"] > 1.3 * low and last["train_loss"] < last["val_loss"]:
            out.append(("check", f"The validation loss ended at {last['val_loss']:.3f}, after a low of {low:.3f}: the model started to learn the training images by heart. The weights of epoch {d.best_epoch} are the ones saved as best."))
    return sorted(out, key=lambda f: f[0] == "good")


def render(d: ReportData, max_mistakes: int = 24) -> str:
    final = d.results[-1]
    # with two classes the one people look for, else the one found least
    rows = [r for r in final.per_class() if r["images"]]
    wanted = [r for r in rows if d.sweep and r["class"] == d.classes[d.sweep.positive]]
    worst = wanted[0] if wanted else min(rows, key=lambda r: r["recall"])
    tiles = [
        (pct(final.accuracy), f"accuracy, {final.name}"),
        (f"{final.macro_f1:.3f}", f"macro F1, {final.name}"),
        (f"{worst['found']} of {worst['images']}", f"“{worst['class']}” found, {final.name}"),
    ]
    if len(d.results) > 1:
        tiles.insert(2, (f"{d.results[0].macro_f1:.3f}", f"macro F1, {d.results[0].name}"))
    if d.epochs:
        tiles.append((f"{d.best_epoch} of {len(d.epochs)}", "best epoch"))
    if d.epoch_time.get("images_per_s"):
        tiles.append((f"{d.epoch_time['images_per_s']:,.0f}", "training images per second"))

    p = [f"<h1>{esc(d.title)}</h1><p class='muted'>{esc(d.subtitle)}</p>"]
    p.append('<div class="tiles">' + "".join(f'<div class="card tile"><b>{esc(v)}</b><span>{esc(n)}</span></div>' for v, n in tiles) + "</div>")
    p.append('<div class="card"><ul class="find">' + "".join(f'<li class="{"g" if k == "good" else "w"}"><b>{"OK" if k == "good" else "Check"}</b><span style="color:var(--ink)">{esc(t)}</span></li>' for k, t in findings(d)) + "</ul></div>")

    p.append("<h2>Results per class</h2>")
    p.append('<div class="grid2">')
    for r in d.results:
        rows = [[c["class"], f"{c['images']:,}", f"{c['found']:,}", pct(c["precision"]), pct(c["recall"]), "–" if c["f1"] != c["f1"] else f"{c['f1']:.3f}"] for c in r.per_class()]
        p.append(f'<div class="card"><h3>{esc(r.name.capitalize())}: {pct(r.accuracy)} accuracy, loss {r.loss:.3f}</h3>' + table(["Class", "Images", "Found", "Precision", "Recall", "F1"], rows) + "</div>")
    if len(d.classes) <= 12:
        for r in d.results:
            p.append(f'<div class="card"><h3>Confusion matrix, {esc(r.name)}</h3>{confusion_table(r.confusion(), d.classes)}</div>')
    p.append("</div>")
    p.append("<p class='muted' style='margin-top:10px'>Precision: how many of the answers for this class are right. Recall: how many images of this class are found.</p>")

    if d.sweep and d.sweep.best:
        name, s = d.classes[d.sweep.positive], d.sweep
        p.append(f"<h2>Threshold for “{esc(name)}”</h2>")
        text = f"The model answers “{esc(name)}” from a score of 0.5. On the validation images {'no other threshold is better' if s.best.value == 0.5 else f'the best F1 is at <b>{s.best.value:.2f}</b>'}: {s.best.missed} missed and {s.best.false_alarms} false alarms."
        if d.test_at_best:
            text += f" On the test images that threshold gives {d.test_at_best.missed} missed and {d.test_at_best.false_alarms} false alarms."
        p.append(f"<p>{text} Lower it when a miss costs more than a false alarm.</p>")
        p.append('<div class="grid2"><div class="card"><h3>Precision and recall by threshold, validation</h3>' + line_chart({"precision": [t.precision for t in s.points], "recall": [t.recall for t in s.points]}, [t.value for t in s.points], "threshold", y_range=(0, 1), mark=s.best.value, mark_name=f"best F1 {s.best.value:.2f}") + "</div>")
        shown = s.points[1::2]
        if s.best not in shown:
            shown = sorted(shown + [s.best], key=lambda t: t.value)
        p.append('<div class="card">' + table(["Threshold", "Precision", "Recall", "Missed", "False alarms"], [[f"{t.value:.2f}", pct(t.precision), pct(t.recall), t.missed, t.false_alarms] for t in shown], numeric_from=0, pick=shown.index(s.best)) + "</div></div>")

    if d.epochs:
        x = list(range(1, len(d.epochs) + 1))
        mark = dict(mark=d.best_epoch, mark_name=f"best epoch {d.best_epoch}") if d.best_epoch else {}

        def col(key):
            return [e.get(key, float("nan")) for e in d.epochs]

        p.append('<h2>Training</h2><div class="grid2">')
        p.append('<div class="card"><h3>Accuracy</h3>' + line_chart({"validation": col("val_acc"), "training": col("train_acc")}, x, "epoch", **mark) + "</div>")
        p.append('<div class="card"><h3>Loss</h3>' + line_chart({"validation": col("val_loss"), "training": col("train_loss")}, x, "epoch", **mark) + "</div>")
        p.append('<div class="card"><h3>Learning rate at the end of each epoch</h3>' + line_chart({"learning rate": col("lr")}, x, "epoch", digits=6) + "</div>")
        t = d.epoch_time
        if t:
            loop = max(0.0, t["total"] - t["data wait"] - t["train step"] - t["validation"])
            p.append(f'<div class="card"><h3>Where a median epoch of {t["total"]:.1f} s goes</h3>' + share_bar({"training steps": t["train step"], "waiting for data": t["data wait"], "validation": t["validation"], "metrics and logging": loop}) + "<p class='muted'>A large “waiting for data” means the data loader is the limit: raise DATALOADER_WORKERS. Large “training steps” mean the GPU is the limit, or shared with other jobs.</p></div>")
        p.append("</div>")

    for r in reversed(d.results):
        wrong = r.mistakes()
        if len(wrong):
            p.append(f"<h2>Wrong answers, {esc(r.name)}: {len(wrong):,} of {len(r.labels):,}</h2><p>The most confident first. A confident wrong answer is often a wrong label, so check these before changing the model.</p>")
            p.append('<div class="gallery">' + "".join(
                f'<figure><img loading="lazy" alt="" src="{thumbnail(r.paths[i])}"><figcaption>true <b>{esc(d.classes[r.labels[i]])}</b>, answer <b>{esc(d.classes[r.predicted[i]])}</b> {pct(r.probs[i].max(), 0)}<br><small>{esc(r.paths[i].split("/")[-1])}</small></figcaption></figure>'
                for i in wrong[:max_mistakes]) + "</div>")

    p.append("<h2>Data</h2>")
    head = ["Class", "Training"] + [r.name.capitalize() for r in d.results]
    rows = [[c, f"{d.train_counts.get(c, 0):,}"] + [f"{int((r.labels == i).sum()):,}" for r in d.results] for i, c in enumerate(d.classes)]
    rows.append(["Total", f"{sum(d.train_counts.values()):,}"] + [f"{len(r.labels):,}" for r in d.results])
    p.append(f'<div class="card">{table(head, rows)}</div>')
    p.append("<h2>Settings</h2>")
    p.append('<div class="grid2"><div class="card">' + table(["Parameter", "Value"], [[k, v] for k, v in d.params.items()], numeric_from=9) + '</div><div class="card">' + table(["Machine", ""], [[k, v] for k, v in d.machine.items()], numeric_from=9) + "</div></div>")
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(d.title)}</title><style>{CSS}</style></head><body><main>{"".join(p)}</main><div id="tip"></div><script>{JS}</script></body></html>'
