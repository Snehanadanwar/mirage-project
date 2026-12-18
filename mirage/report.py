"""Authenticity report: turns the output of Forensics.analyze() into HTML.

render(result)                  -> HTML fragment (shown in the app)
render(result, standalone=True) -> complete self-contained HTML file (the downloadable evidence report)
Every piece of user content (text, transcript, metadata) is HTML-escaped.
"""
import base64
import datetime as _dt
import io
from html import escape

VERDICT_STYLE = {"likely synthetic": ("AI-generated", "#dc2626"), "likely authentic": ("Genuine", "#16a34a"),
                 "uncertain": ("Not sure", "#d97706")}
LEAN_STYLE = {"AI": "#dc2626", "human": "#16a34a", "neutral": "#6b7280"}
STATUS_ICON = {"ok": ("✔", "#16a34a"), "warn": ("⚠", "#dc2626"), "info": ("ℹ", "#2563eb"),
               "AI": ("⚠", "#dc2626"), "human": ("✔", "#16a34a")}
NAMES = {"text": "Text", "image": "Image", "audio": "Speech", "video": "Video",
         "video picture": "Video – picture", "video voice": "Video – voice"}

CSS = """
.mr{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#111827;line-height:1.45}
.mr h2{font-size:1.15rem;margin:1.2rem 0 .5rem}.mr h3{font-size:1rem;margin:.9rem 0 .35rem;color:#374151}
.mr .card{border:1px solid #e5e7eb;border-radius:12px;padding:14px 16px;margin:10px 0;background:#fff}
.mr .pill{display:inline-block;padding:2px 10px;border-radius:999px;color:#fff;font-weight:600;font-size:.85rem}
.mr .bar{height:10px;background:#e5e7eb;border-radius:6px;overflow:hidden;margin:4px 0 8px}
.mr .bar>div{height:100%}.mr .muted{color:#6b7280;font-size:.85rem}
.mr table{border-collapse:collapse;width:100%;font-size:.88rem}.mr td,.mr th{padding:4px 6px;border-bottom:1px solid #f3f4f6;text-align:left}
.mr .big{font-size:2.2rem;font-weight:700}.mr .sent{padding:1px 2px;border-radius:3px}
.mr .grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:2px;max-width:330px;position:relative}
.mr .grid3 div{aspect-ratio:1;display:flex;align-items:center;justify-content:center;font-weight:700;color:#fff;
 text-shadow:0 0 3px #000;font-size:.9rem}
.mr .imgwrap{position:relative;max-width:330px}.mr .imgwrap img{width:100%;display:block;border-radius:6px}
.mr .imgwrap .grid3{position:absolute;inset:0;max-width:none}
.mr .tl{display:flex;gap:2px;align-items:flex-end;height:46px;margin:4px 0}.mr .tl div{flex:1;border-radius:2px 2px 0 0}
.mr code{font-size:.78rem;word-break:break-all}
"""


def _pct(p):
    return f"{100 * float(p):.0f}%"


def _heat(p, alpha=0.55):
    """Green (genuine) -> amber -> red (AI) background for a probability."""
    p = max(0.0, min(1.0, float(p)))
    r, g = (int(220 * min(1, 2 * p)) + 20, int(170 * min(1, 2 * (1 - p))) + 20)
    return f"rgba({r},{g},40,{alpha})"


def _pill(v):
    label, col = VERDICT_STYLE.get(v, (v, "#6b7280"))
    return f'<span class="pill" style="background:{col}">{escape(label)}</span>'


def _bar(p, col=None):
    col = col or _heat(p, 1)
    return f'<div class="bar"><div style="width:{100 * float(p):.1f}%;background:{col}"></div></div>'


def _findings(items):
    rows = []
    for status, txt in items:
        ic, col = STATUS_ICON.get(status, ("•", "#6b7280"))
        rows.append(f'<div><span style="color:{col};font-weight:700">{ic}</span> {escape(str(txt))}</div>')
    return "".join(rows)


# ----------------------------------------------------------------------------- sections
def _trust(r):
    tr = r.get("trust") or {}
    lvl = tr.get("level", "unknown")
    col = {"high": "#16a34a", "low": "#dc2626"}.get(lvl, "#6b7280")
    msg = {"high": "Passed: the input looks like what the detector was trained on, and the verdict is stable",
           "low": "Failed: the verdict is withheld or should not be relied on",
           "unknown": "Not checked"}[lvl if lvl in ("high", "low") else "unknown"]
    out = f'<h3>Trust check</h3><div><b style="color:{col}">{escape(msg)}</b></div>'
    if tr.get("reasons"):
        out += _findings([("warn", x) for x in tr["reasons"]])
    if tr.get("familiarity_pct") is not None and tr.get("familiar"):
        out += '<div class="muted">Familiar input (similar to the training data).</div>'
    if tr.get("variant_p"):
        out += '<div class="muted">AI probability after small changes: ' + ", ".join(
            f"{escape(k)} {_pct(v)}" for k, v in tr["variant_p"].items()) + "</div>"
    return out


def _attribution(r):
    a = r.get("attribution")
    if not a:
        return ""
    rows = "".join(f"<tr><td>{escape(str(n))}</td><td style='width:55%'>{_bar(p, '#6366f1')}</td><td>{_pct(p)}</td></tr>"
                   for n, p in a["top"])
    return (f'<h3>Who made it?</h3><div>Most likely: <b>{escape(str(a["best"]))}</b></div>'
            f'<table>{rows}</table><div class="muted">Chosen among: {escape(", ".join(map(str, a["known_classes"])))}. '
            'A generator outside this list is reported as "unknown / newer tool".</div>')


def _signals(r):
    sig = r.get("signals")
    if not sig:
        return ""
    rows = []
    for label, v, hr, ar, lean, strength in sig:
        fmt = (lambda x: f"{x:.3g}")  # noqa: E731
        rng = f"{fmt(hr[0])}–{fmt(hr[1])}" if hr else "–"
        arng = f"{fmt(ar[0])}–{fmt(ar[1])}" if ar else "–"
        rows.append(f"<tr><td>{escape(label)}</td><td><b>{fmt(v)}</b></td><td>{rng}</td><td>{arng}</td>"
                    f"<td style='color:{LEAN_STYLE[lean]};font-weight:600'>{ {'AI': 'like AI', 'human': 'like human', 'neutral': 'in between'}[lean]}</td>"
                    f"<td class='muted'>{escape(strength)}</td></tr>")
    return ("<h3>Why? Measured signals</h3><table><tr><th>Signal</th><th>This input</th><th>Typical genuine</th>"
            "<th>Typical AI</th><th>Looks</th><th>Reliability</th></tr>" + "".join(rows) + "</table>"
            '<div class="muted">Ranges = middle 50% of genuine and AI examples from the reference data. '
            "Each signal alone is weak evidence; the verdict comes from the trained detector.</div>")


def _head(title, r):
    return (f'<div style="display:flex;justify-content:space-between;align-items:center"><h2 style="margin:0">'
            f'{escape(title)}</h2>{_pill(r["verdict"])}</div>'
            f'<div>AI probability <b>{_pct(r["p"])}</b></div>{_bar(r["p"])}')


def _text(r):
    out = _head("Text", r) + _trust(r) + _attribution(r)
    loc = r.get("localisation")
    if loc:
        spans = " ".join(f'<span class="sent" style="background:{_heat(s["p"], 0.35)}" title="AI {_pct(s["p"])}">'
                         f'{escape(s["sentence"])}</span>' for s in loc)
        out += ('<h3>Where? Sentence by sentence</h3><div class="muted">Red = more AI-like, green = more human-like '
                '(hover a sentence for its value).</div>' + f'<div style="margin-top:6px">{spans}</div>')
    return out + _signals(r)


def _image(r, thumb=None):
    out = _head("Image", r) + _trust(r) + _attribution(r)
    loc = r.get("localisation")
    if loc:
        cells = "".join(f'<div style="background:{_heat(c["p"], 0.45)}">{_pct(c["p"])}</div>' for c in loc)
        grid = f'<div class="grid3">{cells}</div>'
        if thumb:
            grid = f'<div class="imgwrap"><img src="{thumb}" alt="analysed image">{grid}</div>'
        le = r.get("local_edit") or {}
        out += ("<h3>Where? Region by region</h3><div class=\"muted\">How AI-like each ninth of the image is "
                "compared with the others (50% = typical for this image; red = stands out).</div>" + grid)
        if le:
            out += (f'<div class="muted">Most AI-like region: {escape(le["region"])}. Region scores are a rough guide '
                    "(the right region is found about 4 times more often than by chance in our tests).</div>")
    if r.get("provenance"):
        out += "<h3>Provenance metadata</h3>" + _findings(r["provenance"])
    out += _signals(r)
    if r.get("sha256"):
        out += f'<div class="muted">SHA-256: <code>{r["sha256"]}</code></div>'
    return out


def _timeline(points, key_t, label):
    if not points:
        return ""
    bars = "".join(f'<div style="height:{max(6, 100 * pt["p"]):.0f}%;background:{_heat(pt["p"], 1)}" '
                   f'title="{label} {pt[key_t]:.1f}s: AI {_pct(pt["p"])}"></div>' for pt in points)
    t0, t1 = points[0][key_t], points[-1].get("end", points[-1][key_t])
    return (f'<div class="tl">{bars}</div><div class="muted" style="display:flex;justify-content:space-between">'
            f"<span>{t0:.1f} s</span><span>{t1:.1f} s</span></div>")


def _audio(r, title="Speech"):
    out = _head(title, r) + _trust(r) + _attribution(r)
    loc = r.get("localisation")
    if loc and len(loc) > 1:
        out += "<h3>Where? Second by second</h3>" + _timeline(loc, "start", "from")
        worst = max(loc, key=lambda s: s["p"])
        out += f'<div class="muted">Most AI-like part: {worst["start"]:.1f}–{worst["end"]:.1f} s ({_pct(worst["p"])}).</div>'
    out += _signals(r)
    if r.get("sha256"):
        out += f'<div class="muted">SHA-256: <code>{r["sha256"]}</code></div>'
    return out


def _video(r):
    out = (f'<div style="display:flex;justify-content:space-between;align-items:center"><h2 style="margin:0">Video</h2>'
           f'{_pill(r["verdict"])}</div><div>What kind of fake? <b>{escape(r["type"])}</b></div>')
    pic = r.get("picture")
    if pic:
        out += (f'<h3>Picture: AI probability {_pct(pic["p"])} {_pill(pic["verdict"])}</h3>'
                + _timeline(pic["timeline"], "t", "frame at"))
        if (pic.get("trust") or {}).get("reasons"):
            out += _findings([("warn", x + ": picture verdict withheld") for x in pic["trust"]["reasons"]])
    if r.get("face_swap"):
        out += f'<h3>Face-swap model: {_pct(r["face_swap"]["p"])} {_pill(r["face_swap"]["verdict"])}</h3>'
    c = r.get("consistency") or {}
    if c.get("findings"):
        out += "<h3>Cross-modal consistency (picture vs. voice vs. lips vs. transcript)</h3>" + _findings(c["findings"])
    tr = c.get("transcript")
    if tr and tr.get("heard"):
        out += f'<div class="muted">Heard in the video: “{escape(tr["heard"])}”</div>'
    if r.get("voice"):
        out += '<div class="card" style="background:#fafafa">' + _audio(r["voice"], "Voice in the video") + "</div>"
    else:
        out += '<div class="muted">No audio track: voice checks skipped.</div>'
    out += f'<div class="muted">Duration {r["duration"]:.1f} s · SHA-256: <code>{r["sha256"]}</code></div>'
    return out


def _summary(s):
    if not s:
        return ""
    a = s["authenticity"]
    col = "#16a34a" if a >= 70 else ("#d97706" if a >= 30 else "#dc2626")
    comp = "".join(f"<tr><td>{escape(NAMES.get(k, k))}</td><td style='width:55%'>{_bar(p)}</td><td>{_pct(p)}</td></tr>"
                   for k, p in s["components"].items())
    low = (f'<div style="color:#dc2626">⚠ Low trust for: {escape(", ".join(NAMES.get(m, m) for m in s["low_trust"]))}. '
           "Treat those results with caution.</div>") if s.get("low_trust") else ""
    return (f'<div class="card"><div style="display:flex;gap:24px;align-items:center;flex-wrap:wrap">'
            f'<div><div class="muted">Authenticity score</div><div class="big" style="color:{col}">{a:.0f}/100</div></div>'
            f'<div><div class="muted">Overall verdict</div>{_pill(s["verdict"])}</div>'
            f'<div><div class="muted">Most suspicious part</div><b>{escape(NAMES.get(s["most_suspicious"], s["most_suspicious"]))}</b>'
            f' ({_pct(s["most_suspicious_p"])} AI)</div></div>'
            f'<h3>AI probability per part</h3><table>{comp}</table>{low}'
            '<div class="muted">Authenticity = 100 × chance that no part is AI-generated. "Not sure" means the evidence '
            "does not reach the 95% confidence level, or a trust check failed.</div></div>")


LIMITS = ("Results are statistical estimates, not proof. Detectors can miss content from newer generators and can be "
          "fooled by heavy editing or re-recording. Measured signals and metadata can be faked. Use this report as one "
          "piece of evidence together with human judgement and the context of the content.")


def thumbnail(img, size=360):
    """Small JPEG data-URI of a PIL image (embedded in the report)."""
    im = img.convert("RGB").copy()
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def render(result, standalone=False, thumb=None, models=None):
    parts = result.get("parts", {})
    body = [_summary(result.get("summary"))]
    for m, fn in (("text", _text), ("image", lambda r: _image(r, thumb)), ("audio", _audio), ("video", _video)):
        if m in parts:
            body.append(f'<div class="card">{fn(parts[m])}</div>')
    if not parts:
        body.append('<div class="card">Nothing to analyse yet: add text, an image, speech or a video.</div>')
    html = f'<div class="mr">{"".join(body)}<div class="muted" style="margin-top:8px">{escape(LIMITS)}</div></div>'
    if not standalone:
        return f"<style>{CSS}</style>{html}"
    when = _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    mods = "".join(f"<li>{escape(k)}: {escape(str(v))}</li>" for k, v in (models or {}).items())
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>MIRAGE authenticity report</title>'
            f'<style>body{{max-width:900px;margin:24px auto;padding:0 16px;background:#f9fafb}}{CSS}</style></head>'
            f'<body><div class="mr"><h1 style="margin-bottom:0">MIRAGE authenticity report</h1>'
            f'<div class="muted">Generated {escape(when)} on this computer (offline). The SHA-256 fingerprints identify '
            "the exact files that were analysed.</div></div>" + html
            + (f'<div class="mr"><h3>Models used</h3><ul class="muted">{mods}</ul></div>' if mods else "")
            + "</body></html>")
