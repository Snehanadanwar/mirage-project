// Reusable UI building blocks. User-provided strings only ever go through textContent (never innerHTML).
import { ICONS } from "./icons.js";

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  append(el, children);
  return el;
}

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

export function icon(name, size = 18) {
  const span = document.createElement("span");
  span.className = "icon";
  span.style.width = span.style.height = size + "px";
  span.setAttribute("aria-hidden", "true");
  // ICONS is static markup bundled with the app (validated when generated), not user data
  span.innerHTML = `<svg viewBox="0 0 24 24">${ICONS[name] || ICONS["circle-help"]}</svg>`;
  return span;
}

export function button(label, { icon: ic, variant = "", onClick, tip, size = "", type = "button", disabled, aria } = {}) {
  return h("button", {
    class: `btn ${variant} ${size} ${label ? "" : "icon-only"}`.trim(), type, onclick: onClick,
    "data-tip": tip, disabled, "aria-label": aria || (label ? null : tip),
  }, ic ? icon(ic, size === "sm" ? 15 : 17) : null, label || null);
}

export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

// ------------------------------------------------------------------ verdicts and numbers
export const MODS = {
  text:   { title: "Text",   icon: "file-text",   desc: "Essays, posts, answers: is it written by a language model?" },
  image:  { title: "Image",  icon: "image",       desc: "Photos and pictures from diffusion models and GANs." },
  speech: { title: "Speech", icon: "mic",         desc: "Record your voice or a call and check for voice cloning." },
  audio:  { title: "Audio",  icon: "audio-lines", desc: "Uploaded voice notes and recordings with spoken words." },
  video:  { title: "Video",  icon: "video",       desc: "Talking videos: picture, voice, lip-sync and words." },
};
const PART = { text: "text", image: "image", speech: "audio", audio: "audio", video: "video" };
export const partKey = (m) => PART[m];

export function verdictInfo(v, opts = {}) {
  if (opts.inconclusive) return { label: "Inconclusive", tone: "neutral", icon: "circle-help", short: "Inconclusive" };
  switch (v) {
    case "likely synthetic": return { label: "Likely AI-generated", tone: "danger", icon: "triangle-alert", short: "AI-generated" };
    case "likely authentic": return { label: "Likely human / genuine", tone: "success", icon: "circle-check", short: "Genuine" };
    case "uncertain": return { label: "Not sure", tone: "warning", icon: "circle-help", short: "Not sure" };
    default: return { label: "Inconclusive", tone: "neutral", icon: "circle-help", short: "Inconclusive" };
  }
}

export function badge(v, opts) {
  const i = verdictInfo(v, opts);
  return h("span", { class: `badge tone-${i.tone}` }, icon(i.icon, 13), i.short);
}

export const pct = (p, d = 0) => (p === null || p === undefined || Number.isNaN(p)) ? "–" : `${(100 * p).toFixed(d)}%`;

// colour for a probability: green (human) -> grey -> red (AI)
export function heat(p, alpha = 0.5) {
  const a = Math.max(0, Math.min(1, p));
  if (a >= 0.5) return `rgba(239,68,68,${(alpha * (a - 0.5) * 2).toFixed(3)})`;
  return `rgba(34,197,94,${(alpha * (0.5 - a) * 2).toFixed(3)})`;
}
export const toneColor = (p) => p >= 0.66 ? "var(--danger)" : p <= 0.34 ? "var(--success)" : "var(--warning)";

export function fmtBytes(n) {
  if (!n && n !== 0) return "–";
  const u = ["B", "KB", "MB", "GB"]; let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
}
export function fmtTime(s) {
  if (s === null || s === undefined) return "–";
  const m = Math.floor(s / 60), r = s - 60 * m;
  return m ? `${m}:${r.toFixed(0).padStart(2, "0")}` : `${r.toFixed(1)} s`;
}
export function fmtDate(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}
export function ago(iso) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return fmtDate(iso);
}

// ------------------------------------------------------------------ feedback
export function toast(msg, tone = "info", ms = 3200) {
  const icons = { info: "info", success: "circle-check", danger: "circle-x", warning: "triangle-alert" };
  const t = h("div", { class: `toast tone-${tone}` }, icon(icons[tone] || "info", 18), h("span", {}, msg));
  document.getElementById("toasts").appendChild(t);
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 220); }, ms);
}

export function confirmDialog(title, text, confirmLabel = "Delete", tone = "danger") {
  return new Promise((resolve) => {
    const dlg = h("dialog", { class: "modal", "aria-labelledby": "dlg-t" });
    const done = (v) => { dlg.close(); dlg.remove(); resolve(v); };
    dlg.append(
      h("h3", { id: "dlg-t" }, title), h("p", {}, text),
      h("div", { class: "btn-row", style: { justifyContent: "flex-end" } },
        button("Cancel", { variant: "ghost", onClick: () => done(false) }),
        button(confirmLabel, { variant: tone === "danger" ? "danger" : "primary", onClick: () => done(true) })));
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); done(false); });
    document.body.appendChild(dlg);
    dlg.showModal();
    dlg.querySelector(".btn.danger, .btn.primary").focus();
  });
}

export function emptyState(ic, title, text, action) {
  return h("div", { class: "empty" }, icon(ic, 34), h("h3", {}, title), h("p", {}, text), action || null);
}
export function notice(kind, ic, ...content) {
  return h("div", { class: `notice ${kind}` }, icon(ic, 16), h("div", {}, ...content));
}
export function skeleton(lines = 3, height = 14) {
  return h("div", { class: "grid", style: { gap: "10px" } },
    Array.from({ length: lines }, (_, i) => h("div", { class: "skel", style: { height: height + "px", width: `${100 - i * 12}%` } })));
}

export function sectionHead(title, sub, right) {
  return h("div", { class: "section-head" }, h("div", {}, h("h2", {}, title), sub ? h("p", {}, sub) : null), right || null);
}

// circular probability gauge (SVG built with DOM APIs)
export function gauge(p, tone, caption = "AI probability") {
  const NS = "http://www.w3.org/2000/svg", r = 88, c = 2 * Math.PI * r;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 200 200");
  const mk = (stroke, dash) => {
    const el = document.createElementNS(NS, "circle");
    Object.entries({ cx: 100, cy: 100, r, fill: "none", stroke, "stroke-width": 12, "stroke-linecap": "round" })
      .forEach(([k, v]) => el.setAttribute(k, v));
    if (dash !== undefined) { el.setAttribute("stroke-dasharray", `${dash} ${c}`); el.style.transition = "stroke-dasharray .9s cubic-bezier(.2,.7,.2,1)"; }
    return el;
  };
  svg.append(mk("rgba(148,163,184,0.12)"));
  const arc = mk(`var(--${tone === "neutral" ? "neutral" : tone})`, 0);
  svg.append(arc);
  requestAnimationFrame(() => requestAnimationFrame(() => arc.setAttribute("stroke-dasharray", `${Math.max(0.004, p) * c} ${c}`)));
  return h("div", { class: "gauge", role: "img", "aria-label": `${caption} ${pct(p)}` },
    svg, h("div", { class: "val" }, h("div", {}, h("b", {}, pct(p)), h("small", {}, caption))));
}
