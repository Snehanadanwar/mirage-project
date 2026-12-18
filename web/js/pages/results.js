// Results dashboard: verdict, evidence, modality visualisations, metadata, actions.
// Every finding shown here comes from the analysis record returned by the server (no invented evidence).
import { api } from "../api.js";
import { captureFrames, drawWave } from "../media.js";
import { store } from "../store.js";
import {
  MODS, badge, button, clear, emptyState, fmtBytes, fmtDate, fmtTime, gauge, h, heat, icon, notice, partKey, pct,
  sectionHead, skeleton, toast, toneColor, verdictInfo,
} from "../ui.js";

export async function render(root, params) {
  const id = params[0];
  const holder = h("div", {}, skeleton(6, 22));
  root.append(holder);
  let rec = store.records.get(id);
  if (!rec) {
    try { rec = await api.record(id); store.records.set(id, rec); }
    catch (e) {
      clear(holder).append(h("div", { class: "card" }, emptyState("circle-help", "Result not available", e.message,
        button("Go to history", { icon: "history", onClick: () => { location.hash = "#/history"; } }))));
      return;
    }
  }
  clear(holder);
  holder.remove();
  build(root, rec);
}

function build(root, rec) {
  const mod = rec.modality, part = rec.result.parts[partKey(mod)] || {};
  const media = store.media.get(rec.id);
  const inconclusive = mod === "video" && part.type === "Inconclusive";
  const vi = verdictInfo(rec.verdict || part.verdict, { inconclusive });

  // ---------------------------------------------------------------- header + actions
  root.append(h("div", { class: "page-head", style: { display: "flex", justifyContent: "space-between", gap: "16px", flexWrap: "wrap", alignItems: "flex-end" } },
    h("div", {}, h("a", { href: `#/analyze/${mod}`, class: "muted", style: { display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "13px", marginBottom: "10px" } },
      icon("arrow-right", 14), "Back to Analyze"),
      h("h1", {}, "Analysis results"),
      h("p", {}, `${MODS[mod].title} · ${rec.label || "untitled"} · ${fmtDate(rec.created)}`)),
    actions(rec)));
  root.querySelector(".page-head a .icon").style.transform = "rotate(180deg)";

  // ---------------------------------------------------------------- A. verdict
  const p = part.p ?? rec.p ?? 0.5;
  const tr = part.trust || {};
  const vcard = h("section", { class: `card verdict-card tone-${vi.tone}` }, gauge(p, vi.tone));
  const sub = verdictText(vi, part, mod);
  const kv = [
    ["Content type", MODS[mod].title],
    ["AI probability", pct(p, 1)],
    ["Human probability", pct(1 - p, 1)],
    ["Decision rule", "95% conformal", "AI-generated or Genuine is only said when the calibrated score clears a threshold that keeps false accusations near 5% on data like the training set; otherwise “Not sure”."],
  ];
  if (mod === "video") kv.push(["Voice", part.voice ? verdictInfo(part.voice.verdict).short : "No audio track"],
    ["Picture", part.picture ? ((part.picture.trust?.reasons || []).length ? "Withheld (low resolution)" : verdictInfo(part.picture.verdict).short) : "–"]);
  else kv.push(["Trust check", tr.level === "low" ? "Low" : tr.level === "high" ? "Passed" : "Not available",
    "Familiarity with the training data and stability of the verdict under small changes."]);
  if (rec.result.summary?.authenticity !== undefined) kv.push(["Authenticity score", `${Math.round(rec.result.summary.authenticity)} / 100`, "100 × the chance that no part is AI-generated."]);
  if (mod === "text" && part.n_words !== undefined) kv.push(["Words", String(part.n_words)]);
  if (rec.duration_ms) kv.push(["Processing time", fmtTime(rec.duration_ms / 1000)]);
  vcard.append(h("div", {},
    h("div", { class: "label" }, "Final classification"),
    h("div", { class: "v-title", style: { color: `var(--${vi.tone === "neutral" ? "text" : vi.tone})` } }, vi.label),
    h("p", { class: "v-sub" }, sub),
    h("div", { class: "prob-split", "aria-hidden": "true" },
      h("i", { style: { width: `${100 * p}%`, background: "var(--danger)" } }), h("i", { style: { width: `${100 * (1 - p)}%`, background: "var(--success)" } })),
    h("div", { class: "legend" }, h("span", {}, `AI ${pct(p)}`), h("span", {}, `Human ${pct(1 - p)}`)),
    h("div", { class: "kv" }, kv.slice(0, 8).map(([k, v, tip]) => h("div", { "data-tip": tip || null }, h("span", { class: "label" }, k), h("b", {}, v)))),
    h("div", { class: "caveat" }, icon("info", 14), "A detector score is evidence, not proof. New AI tools can evade detection, and genuine content is occasionally flagged.")));
  root.append(vcard);

  // ---------------------------------------------------------------- C. visualisation (shown before the evidence list)
  const vis = { text: textVis, image: imageVis, speech: audioVis, audio: audioVis, video: videoVis }[mod](rec, part, media);
  if (vis) root.append(h("section", { class: "section" }, vis));

  // ---------------------------------------------------------------- B. evidence
  const ev = evidence(rec, part);
  root.append(h("section", { class: "section" }, sectionHead("Evidence and explanations",
    "What the analysis measured. Click a finding to see the details and the model output."),
    ev.length ? h("div", { class: "evidence" }, ev.map(evCard)) : h("div", { class: "card" }, emptyState("info", "No additional findings", "The detector returned a score but no further evidence for this input."))));

  // ---------------------------------------------------------------- D. metadata
  root.append(h("section", { class: "section" }, sectionHead("Analysis details"), h("div", { class: "card pad" }, metaGrid(rec, part))));

  // ---------------------------------------------------------------- E. actions (again at the end)
  root.append(h("section", { class: "section" }, h("div", { class: "card pad", style: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "16px", flexWrap: "wrap" } },
    h("div", {}, h("div", { class: "card-title" }, icon("file-down", 17), "Export or continue"),
      h("div", { class: "muted", style: { fontSize: "13px", marginTop: "4px" } },
        rec.saved ? "This analysis is saved in your local history." : "History saving is off: this result is kept only until you close the app.")),
    actions(rec))));
}

function verdictText(vi, part, mod) {
  const reasons = [...(part.trust?.reasons || []), ...(part.picture?.trust?.reasons || [])];
  if (mod === "video" && part.type) {
    const base = { danger: "At least one part of the video is confidently AI-generated.", success: "The picture and the voice look genuine and match each other.",
      warning: "MIRAGE could not reach a confident answer for this video.", neutral: "The checks did not point clearly either way." }[vi.tone];
    return `${part.type}. ${base}${reasons.length ? ` ${reasons[0]}.` : ""}`;
  }
  if (vi.tone === "danger") return "The detector is confident this is AI-generated. On data like its training set, genuine content is wrongly flagged at most about 5% of the time.";
  if (vi.tone === "success") return "The detector is confident this is genuine. This is not proof: content from brand-new AI tools can look genuine to it.";
  if (reasons.length) return `MIRAGE withheld a confident answer. ${reasons[0]}.`;
  return "The score is in the grey zone: MIRAGE cannot decide while keeping its 5% error guarantee, so a person should check this item.";
}

function actions(rec) {
  return h("div", { class: "actions-bar" },
    button("Download PDF Report", { variant: "primary", icon: "printer", tip: "Opens the report and your browser's print dialog: choose “Save as PDF”.",
      onClick: () => window.open(api.printUrl(rec.id), "_blank", "noopener") }),
    h("a", { class: "btn", href: api.reportUrl(rec.id, true), "data-tip": "Self-contained HTML report with SHA-256 fingerprints" }, icon("download", 17), "HTML report"),
    button("Copy Results", { icon: "copy", onClick: () => copyResults(rec) }),
    button("Analyze Another", { icon: "scan-search", onClick: () => { location.hash = `#/analyze/${rec.modality}`; } }),
    button("View History", { variant: "ghost", icon: "history", onClick: () => { location.hash = "#/history"; } }));
}

async function copyResults(rec) {
  const part = rec.result.parts[partKey(rec.modality)] || {};
  const lines = [`MIRAGE analysis (${fmtDate(rec.created)})`, `Content: ${MODS[rec.modality].title} – ${rec.label || ""}`,
    `Verdict: ${verdictInfo(rec.verdict).label}`, `AI probability: ${pct(part.p, 1)} · Human probability: ${pct(1 - part.p, 1)}`];
  if (part.type) lines.push(`Type: ${part.type}`);
  if (part.attribution) lines.push(`Likely source: ${part.attribution.best}`);
  for (const r of [...(part.trust?.reasons || []), ...(part.picture?.trust?.reasons || [])]) lines.push(`Note: ${r}`);
  for (const [, t] of part.consistency?.findings || []) lines.push(`Check: ${t}`);
  lines.push(`Model: ${rec.model}`);
  if (part.sha256) lines.push(`SHA-256: ${part.sha256}`);
  try { await navigator.clipboard.writeText(lines.join("\n")); toast("Results copied to the clipboard", "success"); }
  catch { toast("Could not access the clipboard in this browser.", "danger"); }
}

// ------------------------------------------------------------------ evidence
function evidence(rec, part) {
  const out = [];
  const trust = (t, title = "Trust check") => {
    if (!t || (t.familiar == null && t.stable == null && !(t.reasons || []).length)) return;
    const low = (t.reasons || []).length > 0;
    const lines = [];
    if (t.familiar != null) lines.push(t.familiar ? "Familiar: the input resembles the data the detector was trained on."
      : t.familiarity_info_only ? "Recorded differently from the studio training data (normal for laptop and phone microphones). Shown for information only: in our tests this check flagged almost every real laptop recording, so it does not change the verdict."
      : "Unfamiliar: the input is unlike the training data, so the score is less reliable.");
    if (t.stable != null) lines.push(t.stable ? "Stable: the verdict did not change when the input was slightly modified." : "Fragile: the verdict changed when the input was slightly modified.");
    const outp = [];
    if (t.familiarity_pct != null) outp.push(`familiarity percentile: ${t.familiarity_pct.toFixed(0)} (unfamiliar above 95)`);
    for (const [k, v] of Object.entries(t.variant_p || {})) outp.push(`P(AI) when ${k}: ${pct(v, 1)}`);
    out.push({ title: `${title}: ${low ? "verdict withheld" : "passed"}`, tone: low ? "warning" : "success", icon: low ? "triangle-alert" : "shield-check",
      text: [...(t.reasons || []).map((r) => r + "."), ...lines], strength: low ? "Affects the verdict" : null, output: outp.join("\n"), open: low });
  };
  const attribution = (a, what) => {
    if (!a) return;
    const known = a.best !== "unknown / newer tool";
    out.push({ title: `Likely source: ${a.best}`, tone: known ? "info" : "neutral", icon: "fingerprint",
      text: [known ? `Among the ${what} MIRAGE knows, this one matches best.` : `No known ${what.replace(/s$/, "")} matched confidently (below 40%), so MIRAGE does not guess.`,
        "Attribution was correct about 7 times in 10 in our tests; treat it as a hint."],
      strength: `top match ${pct(a.top?.[0]?.[1])}`, output: (a.top || []).map(([n, q]) => `${n}: ${pct(q, 1)}`).join("\n") });
  };
  const signals = (sigs) => {
    for (const [label, value, hr, ar, lean, strength] of sigs || []) {
      const tone = lean === "AI" ? "danger" : lean === "human" ? "success" : "neutral";
      const txt = [`Measured value: ${fmtNum(value)}.`];
      if (hr && ar) txt.push(`Typical genuine range ${fmtNum(hr[0])}–${fmtNum(hr[1])}; typical AI range ${fmtNum(ar[0])}–${fmtNum(ar[1])}.`);
      txt.push(lean === "neutral" ? "This value does not lean clearly either way." : `This value is closer to ${lean === "AI" ? "AI-generated" : "genuine"} examples.`);
      out.push({ title: `${label}`, sub: lean === "neutral" ? "neutral" : `leans ${lean === "AI" ? "AI" : "human"}`, tone, icon: "activity", text: txt,
        strength, range: hr && ar ? { v: value, hr, ar } : null, signal: true });
    }
  };
  trust(part.trust);
  attribution(part.attribution, { text: "language-model families", image: "image generators", speech: "speech-synthesis systems", audio: "speech-synthesis systems" }[rec.modality] || "generators");
  for (const [st, t] of part.provenance || []) {
    out.push({ title: t, tone: st === "AI" ? "danger" : st === "human" ? "success" : "info", icon: st === "info" ? "info" : "file",
      text: ["From the file's metadata (EXIF / XMP / C2PA). Metadata can be removed or faked, so it is supporting evidence only."], strength: "Metadata" });
  }
  if (part.local_edit) {
    out.push({ title: `Most AI-like region: ${part.local_edit.region}`, tone: "info", icon: "locate",
      text: ["The 3×3 grid view shows each region relative to the others. In our tests the most AI-like region was the edited one 39% of the time (chance: 11%), so use it as a rough guide."],
      output: `gap to the median region: ${fmtNum(part.local_edit.gap)} (logit)` });
  }
  if (rec.modality === "video") {
    const pic = part.picture;
    if (pic && (pic.trust?.reasons || []).length) out.push({ title: "Picture score withheld", tone: "warning", icon: "triangle-alert", open: true,
      text: pic.trust.reasons.map((r) => r + "."), strength: "Affects the verdict", output: `picture P(AI) (not counted): ${pct(pic.p, 1)}` });
    for (const [st, t] of part.consistency?.findings || []) {
      out.push({ title: t.split(":")[0], sub: st === "warn" ? "mismatch" : st === "ok" ? "consistent" : "information", tone: st === "warn" ? "danger" : st === "ok" ? "success" : "info",
        icon: st === "warn" ? "triangle-alert" : st === "ok" ? "circle-check" : "info", text: [t + "."], open: st === "warn",
        output: consistencyOut(t, part.consistency) });
    }
    if (part.voice) { trust(part.voice.trust, "Voice trust check"); attribution(part.voice.attribution, "speech-synthesis systems"); }
    if (part.consistency?.transcript?.heard) out.push({ title: "What MIRAGE heard (offline speech-to-text)", tone: "info", icon: "audio-lines",
      text: ["Whisper-tiny transcript of the first 20 seconds. Small mishearings are normal, so only large differences are flagged."],
      output: part.consistency.transcript.heard });
  }
  signals(part.signals);
  return out;
}

function consistencyOut(t, c) {
  if (/^Lips/.test(t) && c.lip_sync) return `sync score: ${fmtNum(c.lip_sync.score)}\nestimated audio offset: ${(1000 * c.lip_sync.offset_s).toFixed(0)} ms`;
  if (/^Same voice/.test(t) && c.voice_similarity != null) return `lowest window similarity: ${fmtNum(c.voice_similarity)}`;
  if (/^Transcript/.test(t) && c.transcript) return `word error rate: ${pct(c.transcript.wer)}`;
  if (/^Blink/.test(t) && c.blink_rate != null) return `blinks per minute: ${fmtNum(c.blink_rate)}`;
  return null;
}

function fmtNum(v) {
  if (v === null || v === undefined) return "–";
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
}

function evCard(e) {
  const body = h("div", { class: "ev-body" }, e.text.map((t) => h("p", {}, t)));
  if (e.range) body.append(rangeBar(e.range));
  if (e.output) body.append(h("div", { class: "label", style: { margin: "10px 0 6px" } }, "Model output"), h("div", { class: "ev-out" }, e.output));
  return h("details", { class: `ev tone-${e.tone}`, open: e.open || null },
    h("summary", {}, h("span", { class: "ev-ico" }, icon(e.icon, 16)),
      h("span", {}, h("div", { class: "ev-title" }, e.title), e.sub ? h("div", { class: "faint", style: { fontSize: "12px" } }, e.sub) : null),
      e.strength ? h("span", { class: "badge tone-neutral", style: { marginLeft: "auto" } }, e.strength) : h("span", { style: { marginLeft: "auto" } }),
      h("span", { class: "chev" }, icon("chevron-right", 16))), body);
}

function rangeBar({ v, hr, ar }) {
  const lo = Math.min(v, hr[0], ar[0]), hi = Math.max(v, hr[1], ar[1]), pad = (hi - lo) * 0.08 || 1;
  const x = (u) => `${(100 * (u - lo + pad)) / (hi - lo + 2 * pad)}%`;
  const w = (a, b) => `calc(${x(b)} - ${x(a)})`;
  return h("div", {}, h("div", { class: "range" }, h("div", { class: "track" }),
    h("div", { class: "h", style: { left: x(hr[0]), width: w(hr[0], hr[1]) } }), h("div", { class: "a", style: { left: x(ar[0]), width: w(ar[0], ar[1]) } }),
    h("div", { class: "pin", style: { left: x(v) }, title: `this input: ${fmtNum(v)}` })),
    h("div", { class: "legend" }, h("span", { style: { color: "#86EFAC" } }, "■ genuine range"), h("span", {}, "│ this input"), h("span", { style: { color: "#FCA5A5" } }, "■ AI range")));
}

// ------------------------------------------------------------------ visualisations
function textVis(rec, part) {
  const loc = part.localisation;
  const card = h("div", { class: "card pad" });
  const head = sectionHead("Sentence analysis", loc ? "Each sentence is coloured by how AI-like its surrounding 3-sentence window reads. Hover a sentence for its score."
    : "Sentence highlighting needs at least three sentences.", h("div", { class: "scale" }, "human", h("i"), "AI"));
  if (loc) {
    const body = h("div", { class: "hl-text" }, loc.map((s, i) => [h("span", { style: { background: heat(s.p, 0.55) }, title: `AI-like: ${pct(s.p)}`, tabindex: "0" }, s.sentence), i < loc.length - 1 ? " " : ""]));
    const top = [...loc].sort((a, b) => b.p - a.p).slice(0, 3);
    card.append(body, h("hr", { class: "divider" }), h("div", { class: "label", style: { marginBottom: "8px" } }, "Most AI-like sentences"),
      h("div", { class: "grid", style: { gap: "8px" } }, top.map((s) => h("div", { style: { display: "flex", gap: "12px", alignItems: "baseline" } },
        h("span", { class: "mono", style: { color: toneColor(s.p), minWidth: "42px" } }, pct(s.p)), h("span", { class: "muted", style: { fontSize: "13.5px" } }, s.sentence)))));
  } else card.append(h("div", { class: "hl-text" }, rec.text || ""));
  return [head, card];
}

function imageVis(rec, part, media) {
  const src = media?.url || rec.thumb;
  if (!src) return null;
  const loc = part.localisation;
  const wrap = h("div", { class: "img-compare" });
  let mode = "side";
  const frame = (overlay) => {
    const f = h("div", { class: "img-frame" }, h("img", { src, alt: overlay ? "Image with region scores" : "Original image" }));
    if (overlay && loc) {
      const maxP = Math.max(...loc.map((c) => c.p));
      f.append(h("div", { class: "grid9" }, loc.map((c) => h("div", { class: c.p === maxP ? "top" : "", style: { background: heat(c.p, 0.6) }, title: `relative AI-likeness: ${pct(c.p)}` }, pct(c.p)))));
    }
    return f;
  };
  const paint = () => {
    clear(wrap);
    wrap.className = `img-compare${mode === "overlay" ? " overlay" : ""}`;
    if (mode === "side") wrap.append(h("div", {}, frame(false), h("div", { class: "cap" }, "Original")), h("div", {}, frame(true), h("div", { class: "cap" }, "Region map (relative to this image's typical region)")));
    else wrap.append(h("div", {}, frame(true)));
  };
  const tabs = h("div", { class: "tabs", role: "group", "aria-label": "View" });
  const mk = (k, l) => h("button", { "aria-pressed": String(mode === k), onclick: () => { mode = k; tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === mode))); paint(); }, dataset: { k } }, l);
  if (loc) tabs.append(mk("side", "Side by side"), mk("overlay", "Overlay"));
  paint();
  return [sectionHead("Image analysis", loc ? "Each ninth of the image is scored separately and shown relative to the others. White outline: most AI-like region (a rough guide)."
    : "Region scores need an image of at least 96 pixels.", loc ? tabs : null), h("div", { class: "card pad" }, wrap)];
}

function audioVis(rec, part, media) {
  const loc = part.localisation || [];
  const dur = rec.file?.duration_s || (loc.length ? loc[loc.length - 1].end : 0);
  const card = h("div", { class: "card pad" });
  const canvas = h("canvas", { class: "wave", style: { height: "120px", cursor: media ? "pointer" : "default" }, "aria-label": "Waveform with AI-likeness per window" });
  card.append(canvas);
  let audio = null;
  const draw = () => rec.waveform && drawWave(canvas, rec.waveform, { segments: loc, duration: dur, progress: audio && audio.duration ? audio.currentTime / audio.duration : null });
  if (rec.waveform) requestAnimationFrame(draw); else card.append(h("div", { class: "faint" }, "Waveform not available."));
  if (media) {
    audio = h("audio", { src: media.url, controls: true, style: { width: "100%", marginTop: "12px" } });
    audio.addEventListener("timeupdate", draw);
    canvas.addEventListener("click", (e) => { if (audio.duration) audio.currentTime = (e.offsetX / canvas.clientWidth) * audio.duration; });
    card.append(audio);
  } else card.append(h("div", { class: "faint", style: { fontSize: "12.5px", marginTop: "8px" } }, "Playback is available right after an analysis; the audio file itself is not stored."));
  window.addEventListener("resize", draw);
  if (loc.length) {
    const max = Math.max(...loc.map((s) => s.p));
    card.append(h("hr", { class: "divider" }), h("div", { class: "label", style: { marginBottom: "10px" } }, "Windows (4 s each)"),
      h("div", { class: "grid", style: { gap: "8px" } }, loc.map((s) => h("div", { class: "bar-row", style: { gridTemplateColumns: "110px 1fr 52px" } },
        h("button", { class: "mono", style: { background: "none", border: 0, color: s.p === max ? "var(--text)" : "var(--muted)", cursor: media ? "pointer" : "default", textAlign: "left", padding: 0 },
          onclick: () => { if (audio) { audio.currentTime = s.start; audio.play(); } } }, `${s.start.toFixed(1)}–${s.end.toFixed(1)} s`),
        h("div", { class: "bar" }, h("i", { style: { width: `${100 * s.p}%`, background: toneColor(s.p) } })),
        h("span", { class: "mono", style: { textAlign: "right" } }, pct(s.p))))));
  }
  return [sectionHead("Audio timeline", "The recording is scored in 4-second windows. Red shading marks AI-like windows, green genuine-like ones."), card];
}

function videoVis(rec, part, media) {
  const pic = part.picture, nodes = [];
  const card = h("div", { class: "card pad" });
  let video = null;
  if (media) { video = h("video", { src: media.url, controls: true, preload: "metadata", style: { width: "100%", maxHeight: "420px", borderRadius: "8px", background: "#000" } }); card.append(video); }
  if (pic?.timeline?.length) {
    const withheld = (pic.trust?.reasons || []).length > 0;
    const dur = part.duration || pic.timeline[pic.timeline.length - 1].t;
    const max = Math.max(...pic.timeline.map((f) => f.p));
    const tl = h("div", { class: "timeline", role: "group", "aria-label": "AI probability per frame" }, pic.timeline.map((f) =>
      h("button", { style: { height: `${Math.max(6, 100 * f.p)}%`, background: withheld ? "rgba(148,163,184,.35)" : toneColor(f.p), outline: f.p === max && !withheld ? "1px solid #fff" : "none" },
        "data-tip": `${f.t.toFixed(1)} s · P(AI) ${pct(f.p)}`, "aria-label": `Frame at ${f.t.toFixed(1)} seconds, AI probability ${pct(f.p)}`,
        onclick: () => { if (video) { video.currentTime = f.t; video.pause(); } } })));
    card.append(h("hr", { class: "divider" }), h("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
      h("div", { class: "label" }, "Picture: AI probability per frame"), withheld ? h("span", { class: "badge tone-warning" }, "withheld") : badge(pic.verdict)),
      withheld ? notice("warn", "triangle-alert", "Frame scores are shown for information only. ", pic.trust.reasons[0] + ".") : null,
      tl, h("div", { class: "t-axis" }, h("span", {}, "0 s"), h("span", {}, `${dur.toFixed(1)} s`)));
    if (media) {
      const thumbs = h("div", { class: "thumbs" }, pic.timeline.map(() => h("div", { class: "skel", style: { aspectRatio: "16/10" } })));
      card.append(thumbs);
      captureFrames(media.url, pic.timeline.map((f) => f.t)).then((frames) => {
        clear(thumbs);
        frames.forEach((fr, i) => {
          const f = pic.timeline[i];
          thumbs.append(h("figure", { style: { borderColor: f.p === max && !withheld ? "#fff" : "transparent" }, onclick: () => { video.currentTime = f.t; } },
            h("img", { src: fr.url, alt: `Frame at ${f.t.toFixed(1)} s` }), h("figcaption", {}, h("span", {}, `${f.t.toFixed(1)}s`), h("span", { style: { color: withheld ? "#CBD5E1" : toneColor(f.p) } }, pct(f.p)))));
        });
      });
    }
  }
  const vloc = part.voice?.localisation || [];
  if (vloc.length) {
    card.append(h("hr", { class: "divider" }), h("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
      h("div", { class: "label" }, "Voice: AI probability per 4-second window"), badge(part.voice.verdict)),
      h("div", { class: "timeline", style: { height: "70px" } }, vloc.map((s) => h("button", { style: { height: `${Math.max(6, 100 * s.p)}%`, background: toneColor(s.p) },
        "data-tip": `${s.start.toFixed(1)}–${s.end.toFixed(1)} s · P(AI) ${pct(s.p)}`, onclick: () => { if (video) { video.currentTime = s.start; } } }))));
  } else if (!part.voice) card.append(h("hr", { class: "divider" }), notice("", "info", "No audio track was found, so the voice and lip-sync checks were skipped."));
  if (!media && !pic) return null;
  if (!media) card.prepend(h("div", { class: "faint", style: { fontSize: "12.5px", marginBottom: "10px" } }, "Video playback and frame previews are available right after an analysis; the video itself is not stored."));
  nodes.push(sectionHead("Video analysis", "Click a bar to jump to that moment. The picture, the voice and their agreement are checked separately."), card);
  return nodes;
}

// ------------------------------------------------------------------ metadata
function metaGrid(rec, part) {
  const f = rec.file || {};
  const items = [["Model", rec.model], ["Analysed", fmtDate(rec.created)], ["Processing time", rec.duration_ms ? fmtTime(rec.duration_ms / 1000) : "–"],
    ["Mode", rec.lite ? "Lite (CPU, light models)" : "Full"], ["Saved in history", rec.saved ? "Yes (this computer only)" : "No (session only)"]];
  if (rec.filename) items.push(["File", rec.filename]);
  if (f.bytes) items.push(["Size", fmtBytes(f.bytes)]);
  if (f.width) items.push(["Dimensions", `${f.width} × ${f.height} px`]);
  if (f.duration_s) items.push(["Duration", fmtTime(f.duration_s)]);
  if (f.format) items.push(["Format", String(f.format).toUpperCase()]);
  if (f.sample_rate) items.push(["Sample rate", `${f.sample_rate} Hz${f.converted ? " (converted with ffmpeg)" : ""}`]);
  if (f.words) items.push(["Length", `${f.words} words · ${f.characters} characters`]);
  if (f.frames_read) items.push(["Frames read", `${f.frames_read}${part.fps ? ` at ${part.fps.toFixed(0)} fps` : ""}`]);
  const md = part.metadata || {};
  if (md.camera) items.push(["Camera (EXIF)", md.camera]);
  if (md.software) items.push(["Software (EXIF)", md.software]);
  if (rec.transcript) items.push(["Claimed transcript", rec.transcript]);
  const grid = h("div", { class: "meta-grid" }, items.map(([k, v]) => h("div", {}, h("span", { class: "label" }, k), h("b", {}, v || "–"))));
  const sha = part.sha256 || rec.sha256;
  if (sha) grid.append(h("div", { style: { gridColumn: "1 / -1" } }, h("span", { class: "label" }, "SHA-256 fingerprint"),
    h("div", { style: { display: "flex", alignItems: "center", gap: "8px", marginTop: "4px" } }, h("code", { class: "mono", style: { wordBreak: "break-all", color: "#CBD5E1" } }, sha),
      button("", { variant: "ghost", size: "sm", icon: "copy", tip: "Copy fingerprint", onClick: () => navigator.clipboard.writeText(sha).then(() => toast("Fingerprint copied", "success")) }))));
  return grid;
}
