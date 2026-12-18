import { api } from "../api.js";
import { store } from "../store.js";
import { MODS, ago, badge, button, clear, emptyState, h, icon, sectionHead, skeleton } from "../ui.js";

export async function render(root) {
  const go = (m) => { location.hash = `#/analyze/${m}`; };
  root.append(
    h("section", { class: "hero" },
      h("div", { class: "eyebrow" }, icon("shield-check", 14), "Offline multimodal authenticity analysis"),
      h("h1", {}, "Not everything you see is ", h("em", {}, "real.")),
      h("p", {}, "Uncover AI-generated and manipulated content with multimodal intelligence. Analyze text, images, speech, audio and video in one place."),
      h("div", { class: "btn-row" },
        button("Start Analysis", { variant: "primary", size: "lg", icon: "scan-search", onClick: () => go(store.draft.modality) }),
        button("Explore Technology", { size: "lg", icon: "layers", onClick: () => { location.hash = "#/about"; } }))),
  );

  const cards = h("div", { class: "grid g5" });
  const paint = () => {
    clear(cards);
    const av = store.status?.available || {};
    for (const [m, info] of Object.entries(MODS)) {
      const off = store.status?.state === "ready" && !av[m];
      cards.append(h("button", { class: `mod-card${off ? " off" : ""}`, onclick: () => go(m), "aria-label": `${info.title} detection` },
        h("span", { class: "mod-ico" }, icon(info.icon, 19)),
        h("h3", {}, `${info.title} Detection`), h("p", {}, info.desc),
        h("span", { class: "mod-go" }, off ? "Not installed" : "Analyze", icon("arrow-right", 14))));
    }
  };
  paint();
  const unsub = store.onStatus(paint);
  root.append(h("section", { class: "section" }, sectionHead("What would you like to check?", "Pick a content type to open its analysis workspace."), cards));

  // activity from the real, locally saved history
  const act = h("section", { class: "section" }, sectionHead("Your activity", store.status?.public ? "Not recorded in the public demo." : "Counted from the analyses saved on this computer."));
  const body = h("div", {}, skeleton(4, 18));
  act.append(body);
  root.append(act);
  api.stats().then((s) => {
    clear(body);
    if (!s.total) {
      body.append(h("div", { class: "card" }, emptyState("activity", "No analyses yet",
        s.saving ? "Your first analysis will appear here. History is stored only on this computer."
          : store.status?.public ? "The public demo does not record analyses. Try one now."
          : "History saving is turned off in Settings, so nothing is counted here.",
        button("Run your first analysis", { variant: "primary", icon: "scan-search", onClick: () => go("text") }))));
      return;
    }
    const max = Math.max(1, ...Object.values(s.by_modality));
    body.append(h("div", { class: "grid g3 activity" },
      h("div", { class: "card stat" }, h("div", { class: "label" }, "Total analyses"), h("div", { class: "num" }, String(s.total)),
        h("div", { class: "btn-row", style: { marginTop: "12px", gap: "6px" } },
          badge("likely synthetic"), h("span", { class: "muted" }, String(s.by_verdict["likely synthetic"])),
          badge("likely authentic"), h("span", { class: "muted" }, String(s.by_verdict["likely authentic"])),
          badge("uncertain"), h("span", { class: "muted" }, String(s.by_verdict["uncertain"])))),
      h("div", { class: "card pad" }, h("div", { class: "label", style: { marginBottom: "14px" } }, "By content type"),
        h("div", { class: "bars" }, Object.entries(MODS).map(([m, i]) => h("div", { class: "bar-row" },
          h("span", { class: "muted" }, i.title),
          h("div", { class: "bar" }, h("i", { style: { width: `${(100 * (s.by_modality[m] || 0)) / max}%` } })),
          h("span", { style: { textAlign: "right" } }, String(s.by_modality[m] || 0)))))),
      h("div", { class: "card pad" }, h("div", { class: "label", style: { marginBottom: "6px" } }, "Recent analyses"),
        s.recent.map((r) => h("div", { class: "list-row", role: "link", tabindex: "0",
          onclick: () => { location.hash = `#/results/${r.id}`; },
          onkeydown: (e) => { if (e.key === "Enter") location.hash = `#/results/${r.id}`; } },
          icon(MODS[r.modality]?.icon || "file", 16), h("span", { class: "list-title" }, r.label || MODS[r.modality]?.title),
          badge(r.verdict), h("span", { class: "faint", style: { fontSize: "12px", whiteSpace: "nowrap" } }, ago(r.created)))),
        h("div", { style: { marginTop: "10px" } }, button("View all history", { variant: "ghost", size: "sm", icon: "history", onClick: () => { location.hash = "#/history"; } })))));
  }).catch((e) => { clear(body); body.append(h("div", { class: "notice err" }, icon("circle-x", 16), e.message)); });

  const steps = [
    ["Add content", "Paste text, drop an image, record or upload speech, or add a talking video."],
    ["Detect", "A detector trained for that content type scores it; the score is calibrated into an honest probability."],
    ["Decide safely", "A conformal rule answers AI-generated, Genuine or Not sure, keeping false accusations near 5%."],
    ["Explain", "Trust check, likely source, where the AI-like parts are, measured reasons, and video cross-checks."],
  ];
  root.append(h("section", { class: "section" }, sectionHead("How MIRAGE works", store.status?.public ? "The same checks run on the demo server." : "Everything runs on this computer: no cloud, no upload."),
    h("div", { class: "grid g4 steps" }, steps.map(([t, d], i) => h("div", { class: "card step" },
      h("div", { class: "n" }, String(i + 1)), h("h4", {}, t), h("p", {}, d))))));
  return unsub;
}
