import { api } from "../api.js";
import { store } from "../store.js";
import { MODS, button, clear, confirmDialog, h, icon, notice, sectionHead, skeleton, toast } from "../ui.js";

export async function render(root) {
  root.append(h("div", { class: "page-head" }, h("h1", {}, "Settings"), h("p", {}, "Preferences are stored on this computer.")));
  const body = h("div", {}, skeleton(5, 22));
  root.append(body);
  let st;
  try { st = await api.status(); store.setStatus(st); }
  catch (e) { clear(body).append(notice("err", "circle-x", e.message)); return; }
  clear(body);

  const toggle = (key, title, text) => {
    const inp = h("input", { type: "checkbox", role: "switch", "aria-label": title, disabled: !!st.public });
    inp.checked = !!st.settings[key];
    inp.addEventListener("change", async () => {
      try {
        const s = await api.saveSettings({ [key]: inp.checked });
        st.settings = s; store.setStatus({ ...store.status, settings: s });
        toast("Setting saved", "success");
      } catch (e) { inp.checked = !inp.checked; toast(e.message, "danger"); }
    });
    return h("div", { class: "set-row" }, h("div", { class: "txt" }, h("b", {}, title), h("span", {}, text)), h("label", { class: "switch" }, inp, h("span")));
  };

  if (st.public) body.append(h("div", { style: { marginBottom: "16px" } }, notice("info", "info", "This is the public online demo. Settings are fixed, and results are not saved or listed: only you can reopen a result, from its link, until the demo restarts. To keep a history, run MIRAGE on your own computer.")));
  body.append(h("section", {}, sectionHead("Analysis"), h("div", { class: "card pad" },
    toggle("stability", "Stability check", "Re-scores slightly changed copies of the input (typos, JPEG re-save, light noise) and withholds verdicts that flip. More reliable, a little slower."),
    toggle("save_history", "Save analysis history", "Keeps results and reports in a folder on this computer so you can reopen them. Uploaded files themselves are never kept."))));

  body.append(h("section", { class: "section" }, sectionHead("Data"), h("div", { class: "card pad" },
    st.public ? null : h("div", { class: "set-row" }, h("div", { class: "txt" }, h("b", {}, "History folder"), h("span", { class: "mono" }, st.data_dir))),
    h("div", { class: "set-row" }, h("div", { class: "txt" }, h("b", {}, "Clear history"), h("span", {}, `${st.history_count} saved analyses`)),
      button("Clear all", { variant: "danger", icon: "trash-2", disabled: !st.history_count || !!st.public, onClick: async (e) => {
        if (!(await confirmDialog("Clear all history?", `All ${st.history_count} saved analyses and their reports will be deleted from this computer. This cannot be undone.`, "Clear all"))) return;
        try { const r = await api.clearHistory(); store.records.clear(); toast(`${r.deleted} analyses deleted`, "success"); e.target.closest("button").disabled = true; }
        catch (err) { toast(err.message, "danger"); }
      } })))));

  body.append(h("section", { class: "section" }, sectionHead("System"), h("div", { class: "card pad" },
    h("div", { class: "set-row" }, h("div", { class: "txt" }, h("b", {}, "Status"), h("span", {}, st.state === "ready" ? "Detectors loaded" : st.state === "loading" ? "Loading detectors…" : `Error: ${st.error}`))),
    h("div", { class: "set-row" }, h("div", { class: "txt" }, h("b", {}, "Mode"), h("span", {}, st.lite ? "Lite: CPU only, light models, at most 4 threads (good for laptops)" : "Full"))),
    h("div", { class: "set-row" }, h("div", { class: "txt" }, h("b", {}, "Network"), h("span", {}, st.public ? "Public online demo: uploads are analysed and then deleted; nothing is stored." : "Runs offline on this computer; the page is only reachable at 127.0.0.1."))),
    Object.entries(MODS).map(([m, i]) => h("div", { class: "set-row" }, icon(i.icon, 17),
      h("div", { class: "txt" }, h("b", {}, i.title), h("span", {}, st.models[m] || "Not installed")))))));
}
