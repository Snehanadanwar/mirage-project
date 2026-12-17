"""Build report.html: a single self-contained web page with every result table and chart.

    python scripts/make_report.py        # -> report.html (open it in any browser, works offline)
                                         #    and site/index.html (the website deployed on Vercel)

Useful as a backup during the viva: it needs no Python, no models and no internet to view.
"""
import base64
import importlib.util
import io
import json
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MIRAGE_LITE", "1")  # the report only reads results; keep model loading light

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import app  # noqa: E402  (re-uses the dashboard's plotting functions)

spec = importlib.util.spec_from_file_location("make_tables", os.path.join(ROOT, "scripts", "make_tables.py"))
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def fig_html(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def report_card_df():
    rows = []
    for mod in ("text", "image", "audio", "video"):
        r = mt.load(mod, mt.AUDIT[mod])
        t = (r or {}).get("test", {})
        cond = mt.shifted_conditions(mod)
        ood = [m for _, m, k in cond if k == "ood"]
        per = [m for _, m, k in cond if k == "perturb"]
        allm = ood + per
        worst = min((m["auc"] for m in allm if m.get("auc") is not None), default=None)
        rows.append({"Branch": mod, "Detector": app.NICE.get(mt.AUDIT[mod], mt.AUDIT[mod]),
                     "AUC clean %": pct(t.get("auc")), "AUC OOD (mean) %": pct(mt._mean([m.get("auc") for m in ood])),
                     "AUC perturbed (mean) %": pct(mt._mean([m.get("auc") for m in per])),
                     "Reliability gap %": pct(t["auc"] - worst) if (t.get("auc") is not None and worst is not None) else "–",
                     "Conformal coverage clean %": pct(t.get("cp_coverage")),
                     "Coverage under shift (mean) %": pct(mt._mean([m.get("cp_coverage") for m in allm])),
                     "Coverage (worst) %": pct(min((m.get("cp_coverage", 1) for m in allm), default=None)) if allm else "–",
                     "False accusation under shift %": pct(mt._mean([m.get("cp_false_accusation") for m in allm]))})
    return pd.DataFrame(rows)


def main():
    bench = os.path.join(mt.RES, "system", "benchmark.json")
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MIRAGE results</title>
<style>body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:1150px;margin:auto;padding:20px;color:#222}}
h1{{margin-bottom:0}} h2{{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:40px}}
table{{border-collapse:collapse;font-size:13px;margin:10px 0}} td,th{{border:1px solid #ccc;padding:4px 8px;text-align:center}}
th{{background:#f3f3f3}} img{{max-width:49%;vertical-align:top}} .note{{color:#666;font-size:13px}}
.scroll{{overflow-x:auto}} #live a{{display:inline-block;margin-top:14px;padding:10px 18px;background:#e8590c;color:#fff;
border-radius:6px;text-decoration:none;font-weight:600}} @media (max-width:800px){{img{{max-width:100%}}}}</style>
<script src="config.js"></script></head><body>
<h1>MIRAGE: results report</h1>
<div id="live"></div>
<script>if (window.MIRAGE_LIVE_APP_URL) document.getElementById("live").innerHTML =
  '<a href="' + encodeURI(window.MIRAGE_LIVE_APP_URL) + '" target="_blank" rel="noopener">Try the live detector &rarr;</a>';</script>
<p class="note">Multi-modal Identification of Realistic AI-Generated Evidence · generated {date.today()} from <code>results/</code></p>
<h2>Cross-modal reliability report card</h2>
<p class="note">Strongest detector per modality. "Conformal coverage" should be ≥95% when the 95% guarantee holds;
"under shift" = unseen domains/generators/attacks/methods and post-processing.</p>
<div class="scroll">{report_card_df().to_html(index=False)}</div>
<h2>Does the conformal guarantee survive distribution shift?</h2>{fig_html(app.conformal_plot())}"""]
    for mod in ("text", "image", "audio", "video"):
        table = app.metrics_table(mod)
        parts.append(f'<h2>{mod.capitalize()}</h2><div class="scroll">{table.to_html(index=False)}</div>')
        if "info" in table.columns:
            continue
        tags = list(app.load_results(mod))
        main = app.MAIN[mod] if app.MAIN[mod] in tags else tags[0]
        parts.append(fig_html(app.roc_plot(mod)) + fig_html(app.reliability_plot(mod, main)))
        parts.append(fig_html(app.robustness_plot(mod)) + fig_html(app.generalisation_plot(mod)))
    if os.path.exists(bench):
        b = json.load(open(bench))
        parts.append(f"<h2>CPU deployment cost ({b['threads']} CPU threads)</h2>" + pd.DataFrame(b["rows"]).to_html(index=False))
    parts.append("</body></html>")
    os.makedirs(os.path.join(ROOT, "site"), exist_ok=True)
    for out in (os.path.join(ROOT, "report.html"), os.path.join(ROOT, "site", "index.html")):
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(parts))
        print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
