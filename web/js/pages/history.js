import { api } from "../api.js";
import { store } from "../store.js";
import { MODS, badge, button, clear, confirmDialog, emptyState, fmtDate, fmtTime, h, icon, notice, pct, skeleton, toast, toneColor } from "../ui.js";

export async function render(root) {
  root.append(h("div", { class: "page-head" }, h("h1", {}, "Analysis history"),
    h("p", {}, store.status?.public ? "Not available in the public demo." : "Every analysis saved on this computer. Nothing is uploaded anywhere.")));
  const body = h("div", {}, skeleton(6, 26));
  root.append(body);

  let data;
  try { data = await api.history(); }
  catch (e) { clear(body).append(notice("err", "circle-x", e.message)); return; }
  const items = data.items;
  const f = { q: "", mod: "all", when: "all", sort: "new" };

  clear(body);
  if (store.status?.public) body.append(h("div", { style: { marginBottom: "16px" } }, notice("info", "info", "This is the public online demo: results are not saved or listed here, so other visitors never see your files. Use “Download PDF” on a result to keep it.")));
  else if (!data.saving) body.append(h("div", { style: { marginBottom: "16px" } }, notice("info", "info", "History saving is turned off, so new analyses are not added here. ",
    h("a", { href: "#/settings", style: { textDecoration: "underline" } }, "Change this in Settings"), ".")));

  const search = h("input", { class: "input", type: "search", placeholder: "Search by file name or text…", "aria-label": "Search history" });
  const when = h("select", { class: "select", "aria-label": "Date filter" },
    [["all", "Any time"], ["1", "Last 24 hours"], ["7", "Last 7 days"], ["30", "Last 30 days"]].map(([v, l]) => h("option", { value: v }, l)));
  const sort = h("select", { class: "select", "aria-label": "Sort" },
    [["new", "Newest first"], ["old", "Oldest first"], ["ai", "Most AI-like first"], ["human", "Most human-like first"]].map(([v, l]) => h("option", { value: v }, l)));
  const chips = h("div", { class: "btn-row", style: { gap: "6px" }, role: "group", "aria-label": "Filter by content type" });
  const paintChips = () => {
    clear(chips);
    for (const [k, l] of [["all", "All"], ...Object.entries(MODS).map(([m, i]) => [m, i.title])]) {
      chips.append(h("button", { class: "chip", "aria-pressed": String(f.mod === k), onclick: () => { f.mod = k; paintChips(); paint(); } },
        k !== "all" ? icon(MODS[k].icon, 14) : null, l));
    }
  };
  search.addEventListener("input", () => { f.q = search.value.toLowerCase(); paint(); });
  when.addEventListener("change", () => { f.when = when.value; paint(); });
  sort.addEventListener("change", () => { f.sort = sort.value; paint(); });

  const tableBox = h("div", { class: "card" });
  const count = h("span", { class: "faint", style: { fontSize: "13px" } });
  body.append(h("div", { class: "toolbar" }, h("div", { class: "input-icon" }, icon("search", 16), search), when, sort),
    h("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px", marginBottom: "14px", flexWrap: "wrap" } }, chips, count),
    tableBox);
  paintChips();

  function filtered() {
    const now = Date.now();
    let r = items.filter((m) => (f.mod === "all" || m.modality === f.mod)
      && (!f.q || `${m.label || ""} ${m.filename || ""} ${m.model || ""}`.toLowerCase().includes(f.q))
      && (f.when === "all" || now - new Date(m.created).getTime() <= Number(f.when) * 86400e3));
    const by = { new: (a, b) => b.created.localeCompare(a.created), old: (a, b) => a.created.localeCompare(b.created),
      ai: (a, b) => (b.p ?? 0) - (a.p ?? 0), human: (a, b) => (a.p ?? 1) - (b.p ?? 1) }[f.sort];
    return r.sort(by);
  }

  function paint() {
    clear(tableBox);
    const rows = filtered();
    count.textContent = `${rows.length} of ${items.length} analyses`;
    if (!items.length) return tableBox.append(emptyState("history", "No analyses yet", "Results you analyse will be listed here so you can reopen their reports.",
      button("Start an analysis", { variant: "primary", icon: "scan-search", onClick: () => { location.hash = "#/analyze"; } })));
    if (!rows.length) return tableBox.append(emptyState("search", "No matches", "Try a different search or filter."));
    const open = (id) => { location.hash = `#/results/${id}`; };
    tableBox.append(h("div", { class: "table-wrap" }, h("table", { class: "table" },
      h("thead", {}, h("tr", {}, ["Content", "Verdict", "AI probability", "Date", "Time", ""].map((t) => h("th", { scope: "col" }, t)))),
      h("tbody", {}, rows.map((m) => h("tr", {},
        h("td", {}, h("div", { class: "cell-main" }, h("span", { class: "mod-ico", style: { width: "30px", height: "30px" } }, icon(MODS[m.modality]?.icon || "file", 15)),
          h("div", { style: { minWidth: 0 } }, h("div", { class: "t" }, m.label || MODS[m.modality]?.title),
            h("div", { class: "faint t", style: { fontSize: "12px" }, title: m.video_type || null }, m.video_type || MODS[m.modality]?.title)))),
        h("td", {}, badge(m.verdict, { inconclusive: m.video_type === "Inconclusive" })),
        h("td", {}, h("div", { class: "pbar" }, h("div", { class: "bar" }, h("i", { style: { width: `${100 * (m.p ?? 0)}%`, background: toneColor(m.p ?? 0.5) } })), h("span", { class: "mono" }, pct(m.p)))),
        h("td", { class: "muted", style: { whiteSpace: "nowrap" } }, fmtDate(m.created)),
        h("td", { class: "muted mono", style: { whiteSpace: "nowrap" } }, m.duration_ms ? fmtTime(m.duration_ms / 1000) : "–"),
        h("td", { style: { whiteSpace: "nowrap", textAlign: "right" } },
          button("View", { size: "sm", icon: "eye", onClick: () => open(m.id) }), " ",
          h("a", { class: "btn sm ghost icon-only", href: api.reportUrl(m.id, true), "data-tip": "Download report", "aria-label": "Download report" }, icon("download", 15)), " ",
          button("", { size: "sm", variant: "ghost", icon: "trash-2", tip: "Delete", onClick: async () => {
            if (!(await confirmDialog("Delete this analysis?", `“${m.label || "Untitled"}” and its report will be removed from this computer. This cannot be undone.`))) return;
            try {
              await api.remove(m.id);
              items.splice(items.indexOf(m), 1);
              store.records.delete(m.id);
              toast("Analysis deleted", "success");
              paint();
            } catch (e) { toast(e.message, "danger"); }
          } }))))))));
  }
  paint();
}
