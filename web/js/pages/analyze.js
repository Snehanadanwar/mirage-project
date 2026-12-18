import { api } from "../api.js";
import { audioPeaks, drawWave } from "../media.js";
import { store } from "../store.js";
import { MODS, button, clear, fmtBytes, fmtTime, h, icon, notice, toast } from "../ui.js";

const EXT = {
  image: [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"],
  speech: [".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".webm", ".opus"],
  audio: [".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".webm", ".opus"],
  video: [".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"],
};
const ACCEPT = { image: "image/*", speech: "audio/*", audio: "audio/*,.m4a,.opus", video: "video/*,.mkv" };
const CHECKS = {
  text: ["Calibrated AI probability with a 95% conformal decision", "Which sentences read most AI-like",
    "Likely model family (OpenAI GPT, LLaMA, …) or “unknown”", "Measured style signals vs. human and AI ranges",
    "Trust check: is the verdict stable under small edits?"],
  image: ["AI probability from a detector trained on 7 image generators", "Which region looks most AI-like (3×3 grid)",
    "Likely generator (Stable Diffusion, Midjourney, …) or “unknown”", "Frequency traces of AI up-sampling",
    "Metadata: camera, editing software, AI-tool tags, C2PA, IPTC"],
  speech: ["Synthetic / cloned voice detection over the whole recording", "Timeline of the most AI-like seconds",
    "Type of speech synthesis or voice conversion, or “unknown”", "Pitch variation, pauses and spectral measurements",
    "Trust check: is the verdict stable with light noise or echo?"],
  audio: ["Synthetic / cloned voice detection for spoken audio", "Timeline of the most AI-like seconds",
    "Type of speech synthesis or voice conversion, or “unknown”", "Pitch variation, pauses and spectral measurements",
    "Note: built for speech. Music and sound effects are not supported."],
  video: ["Picture: 12 frames through the image detector", "Voice: the audio track through the speech detector",
    "Lips vs. voice sync, with the estimated offset", "Same voice throughout, and the words vs. your transcript",
    "Type of fake, e.g. “real footage with a cloned voice”"],
};

export async function render(root, params) {
  const d = store.draft;
  if (params[0] && MODS[params[0]]) d.modality = params[0];
  let busy = false;

  root.append(h("div", { class: "page-head" }, h("h1", {}, "Analyze your content"),
    h("p", {}, "Choose a content type to begin authenticity analysis.")));

  const tabs = h("div", { class: "mod-tabs", role: "group", "aria-label": "Content type" });
  const ws = h("div", { class: "card workspace", style: { position: "relative" } });
  const side = h("aside", { class: "card pad" });
  root.append(tabs, h("div", { class: "split" }, ws, side));

  const setMod = (m) => { if (busy) return; d.modality = m; history.replaceState(null, "", `#/analyze/${m}`); paint(); };

  function paint() {
    clear(tabs);
    for (const [m, i] of Object.entries(MODS)) {
      tabs.append(h("button", { class: "mod-tab", "aria-pressed": String(d.modality === m), onclick: () => setMod(m) },
        h("span", { class: "mod-ico" }, icon(i.icon, 17)),
        h("span", {}, h("b", {}, i.title), h("small", {}, { text: "Paste or type", image: "JPG · PNG · WebP", speech: "Record or upload",
          audio: "WAV · MP3 · M4A", video: "MP4 · WebM · MOV" }[m]))));
    }
    paintSide();
    clear(ws);
    const st = store.status;
    if (st && st.state === "ready" && !st.available[d.modality]) {
      ws.append(notice("warn", "triangle-alert", `No ${MODS[d.modality].title.toLowerCase()} detector is installed on this computer. Run setup_windows.bat again, or pick another content type.`));
      return;
    }
    ({ text: textUI, image: () => fileUI("image"), speech: speechUI, audio: () => fileUI("audio"), video: () => fileUI("video") })[d.modality]();
  }

  function paintSide() {
    clear(side);
    const model = store.status?.models?.[d.modality];
    side.append(h("div", { class: "card-title" }, icon("scan-eye", 17), "What MIRAGE checks"),
      h("ul", { class: "side-list" }, CHECKS[d.modality].map((c) => h("li", {}, icon("circle-check", 15), c))),
      h("hr", { class: "divider" }),
      h("div", { class: "label" }, "Model"), h("div", { style: { marginTop: "4px", fontSize: "13.5px" } }, model || (store.status?.state === "loading" ? "Loading…" : "–")),
      h("div", { class: "notice", style: { marginTop: "16px" } }, icon("lock", 15),
        h("div", {}, store.status?.public ? "Sent to the demo server, analysed, then deleted. Results are not saved." : "Analysed on this computer. Files are deleted right after analysis; only the results are kept in History.")));
  }

  // ------------------------------------------------------------------ text
  function textUI() {
    const min = store.status?.min_text_words || 40;
    const ta = h("textarea", { class: "textarea", placeholder: "Paste an essay, an answer, a post or an article…", "aria-label": "Text to analyse" });
    ta.value = d.text;
    const count = h("span", { class: "muted", style: { fontSize: "13px" } });
    const go = button("Analyze text", { variant: "primary", icon: "scan-search" });
    const upd = () => {
      const n = ta.value.trim() ? ta.value.trim().split(/\s+/).length : 0;
      d.text = ta.value;
      count.textContent = `${n} word${n === 1 ? "" : "s"} · ${ta.value.length.toLocaleString()} characters`;
      count.style.color = n && n < min ? "var(--warning)" : "";
      count.title = n && n < min ? `Below ${min} words MIRAGE answers “Not sure”: there is too little evidence.` : "";
      go.disabled = !n || notReady();
    };
    ta.addEventListener("input", upd);
    go.addEventListener("click", () => run({ modality: "text", text: ta.value }));
    ws.append(ta, h("div", { class: "ws-foot" },
      h("div", {}, count, h("div", { class: "faint", style: { fontSize: "12px" } }, `At least ${min} words gives a reliable answer.`)),
      h("div", { class: "btn-row" }, button("Clear", { variant: "ghost", icon: "x", onClick: () => { ta.value = ""; upd(); ta.focus(); } }), go)));
    upd();
    setTimeout(() => ta.focus(), 50);
  }

  // ------------------------------------------------------------------ files (image / audio / video)
  function fileUI(m) {
    const slot = d.files[m];
    if (!slot) return ws.append(dropZone(m));
    const { file, url, info } = slot;
    const details = [fmtBytes(file.size), file.type || file.name.split(".").pop().toUpperCase()];
    if (info.width) details.push(`${info.width}×${info.height}`);
    if (info.duration) details.push(fmtTime(info.duration));
    const preview = h("div", { class: "preview" });
    if (m === "image") preview.append(h("img", { src: url, alt: "Preview of the selected image" }));
    if (m === "video") preview.append(h("video", { src: url, controls: true, preload: "metadata" }));
    if (m === "audio") audioPreview(preview, slot);
    const picker = hiddenInput(m);
    ws.append(preview, h("div", { class: "file-card" },
      h("span", { class: "mod-ico" }, icon(MODS[m].icon, 17)),
      h("div", { class: "meta" }, h("div", { class: "name" }, file.name), h("div", { class: "sub" }, details.join(" · "))),
      picker,
      button("Replace", { variant: "ghost", size: "sm", icon: "rotate-ccw", onClick: () => picker.click() }),
      button("", { variant: "ghost", size: "sm", icon: "trash-2", tip: "Remove file", onClick: () => { d.files[m] = null; paint(); } })));
    let tr = null;
    if (m === "video") {
      tr = h("textarea", { class: "textarea", style: { minHeight: "80px", fontSize: "14px" }, id: "tr",
        placeholder: "Optional: the words the video is supposed to say (a caption or quote). MIRAGE transcribes the audio offline and compares." });
      tr.value = d.transcript;
      tr.addEventListener("input", () => { d.transcript = tr.value; });
      ws.append(h("div", { class: "field", style: { marginTop: "16px" } }, h("label", { for: "tr" }, "What is said in the video (optional)"), tr));
    }
    const go = button(`Analyze ${MODS[m].title.toLowerCase()}`, { variant: "primary", icon: "scan-search", disabled: notReady(),
      onClick: () => run({ modality: m, file, transcript: m === "video" ? tr.value.trim() : undefined }) });
    ws.append(h("div", { class: "ws-foot" }, h("span", { class: "faint", style: { fontSize: "12.5px" } },
      m === "video" ? "The first 20 seconds are analysed. Videos take longer on a laptop." : "Up to 25 MB."), go));
  }

  function hiddenInput(m) {
    const inp = h("input", { type: "file", accept: ACCEPT[m], class: "sr-only", tabindex: "-1", "aria-hidden": "true" });
    inp.addEventListener("change", () => { if (inp.files[0]) take(m, inp.files[0]); });
    return inp;
  }

  function dropZone(m) {
    const inp = hiddenInput(m);
    const z = h("div", { class: "drop", tabindex: "0", role: "button", "aria-label": `Choose a ${m} file` },
      icon("cloud-upload", 34), h("h3", {}, `Drop ${m === "image" ? "an image" : m === "audio" ? "an audio file" : "a video"} here`),
      h("p", {}, `${EXT[m].map((e) => e.slice(1).toUpperCase()).filter((e, i, a) => a.indexOf(e) === i).slice(0, 6).join(", ")} · up to 25 MB`),
      button("Browse files", { icon: "file", onClick: (e) => { e.stopPropagation(); inp.click(); } }), inp);
    z.addEventListener("click", () => inp.click());
    z.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inp.click(); } });
    z.addEventListener("dragover", (e) => { e.preventDefault(); z.classList.add("over"); });
    z.addEventListener("dragleave", () => z.classList.remove("over"));
    z.addEventListener("drop", (e) => { e.preventDefault(); z.classList.remove("over"); if (e.dataTransfer.files[0]) take(m, e.dataTransfer.files[0]); });
    return z;
  }

  async function take(m, file, extra = {}) {
    const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
    if (!EXT[m].includes(ext)) return toast(`This file type is not supported. Use ${EXT[m].map((e) => e.slice(1).toUpperCase()).join(", ")}.`, "danger", 4500);
    if (file.size > 25 * 1024 * 1024) return toast("This file is larger than 25 MB.", "danger");
    if (!file.size) return toast("This file is empty.", "danger");
    const old = d.files[m];
    if (old && old.url && !isUsed(old.url)) URL.revokeObjectURL(old.url);
    const url = URL.createObjectURL(file), info = {};
    if (m === "image") await new Promise((r) => { const im = new Image(); im.onload = () => { info.width = im.naturalWidth; info.height = im.naturalHeight; r(); }; im.onerror = r; im.src = url; });
    if (m === "video") await new Promise((r) => { const v = document.createElement("video"); v.preload = "metadata";
      v.onloadedmetadata = () => { info.duration = v.duration; info.width = v.videoWidth; info.height = v.videoHeight; r(); }; v.onerror = r; v.src = url; });
    let peaks = null;
    if (m === "audio" || m === "speech") { peaks = await audioPeaks(file); if (peaks) info.duration = peaks.duration; }
    d.files[m] = { file, url, info, peaks, ...extra };
    paint();
  }
  const isUsed = (url) => [...store.media.values()].some((x) => x.url === url);

  function audioPreview(box, slot) {
    box.style.display = "block"; box.style.background = "var(--bg-2)"; box.style.padding = "14px";
    const audio = h("audio", { src: slot.url, controls: true, style: { width: "100%", marginTop: "10px" } });
    if (slot.peaks) {
      const c = h("canvas", { class: "wave", "aria-label": "Waveform" });
      box.append(c);
      const draw = () => drawWave(c, slot.peaks.peaks, { progress: audio.duration ? audio.currentTime / audio.duration : null });
      requestAnimationFrame(draw);
      audio.addEventListener("timeupdate", draw);
      c.addEventListener("click", (e) => { if (audio.duration) audio.currentTime = (e.offsetX / c.clientWidth) * audio.duration; });
    } else box.append(h("div", { class: "faint", style: { fontSize: "12.5px" } }, "Waveform preview is not available for this format in your browser; it will still be analysed."));
    box.append(audio);
  }

  // ------------------------------------------------------------------ speech: record or upload
  let rec = null, chunks = [], timer = null, stream = null;
  function speechUI() {
    const slot = d.files.speech;
    const canRec = !!(navigator.mediaDevices && window.MediaRecorder);
    const state = h("div", {}, h("b", {}, "Record your voice"), h("div", { class: "muted", style: { fontSize: "13px" } },
      canRec ? "Speak naturally for 5–20 seconds. Your browser will ask for microphone permission." : "Recording is not supported in this browser; upload a file instead."));
    const btn = h("button", { class: "rec-btn", "aria-label": "Start recording", disabled: !canRec }, icon("mic", 22));
    const time = h("span", { class: "mono muted", style: { marginLeft: "auto" } });
    btn.addEventListener("click", () => (rec ? stopRec() : startRec(btn, state, time)));
    ws.append(h("div", { class: "rec" }, btn, state, time));
    ws.append(h("div", { class: "or" }, "or"));
    if (!slot) ws.append(dropZone("speech"));
    else {
      const prev = h("div", { class: "preview" });
      audioPreview(prev, slot);
      const picker = hiddenInput("speech");
      ws.append(prev, h("div", { class: "file-card" }, h("span", { class: "mod-ico" }, icon(slot.recorded ? "mic" : "audio-lines", 17)),
        h("div", { class: "meta" }, h("div", { class: "name" }, slot.recorded ? "Microphone recording" : slot.file.name),
          h("div", { class: "sub" }, [fmtBytes(slot.file.size), slot.info.duration ? fmtTime(slot.info.duration) : null].filter(Boolean).join(" · "))),
        picker, button("Upload instead", { variant: "ghost", size: "sm", icon: "cloud-upload", onClick: () => picker.click() }),
        button("", { variant: "ghost", size: "sm", icon: "trash-2", tip: "Remove", onClick: () => { d.files.speech = null; paint(); } })),
        h("div", { class: "ws-foot" }, h("span", { class: "faint", style: { fontSize: "12.5px" } }, "The whole recording is scanned in 4-second windows."),
          button("Analyze speech", { variant: "primary", icon: "scan-search", disabled: notReady(), onClick: () => run({ modality: "speech", file: slot.file }) })));
    }
  }

  async function startRec(btn, state, time) {
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch { return toast("Microphone permission was denied or no microphone was found.", "danger", 4500); }
    chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      const type = rec.mimeType || "audio/webm", ext = type.includes("ogg") ? "ogg" : "webm";
      const file = new File(chunks, `recording.${ext}`, { type });
      rec = null; clearInterval(timer);
      take("speech", file, { recorded: true });
    };
    rec.start();
    const t0 = Date.now();
    btn.classList.add("on"); btn.setAttribute("aria-label", "Stop recording");
    clear(btn).append(icon("square", 18));
    clear(state).append(h("b", {}, "Recording…"), h("div", { class: "muted", style: { fontSize: "13px" } }, "Press the button again to stop."));
    timer = setInterval(() => { time.textContent = fmtTime((Date.now() - t0) / 1000); }, 200);
  }
  function stopRec() { if (rec && rec.state !== "inactive") rec.stop(); }

  // ------------------------------------------------------------------ run
  function notReady() { return !store.status || store.status.state !== "ready"; }

  async function run(payload) {
    if (notReady()) return toast("The detectors are still loading. Try again in a few seconds.", "warning");
    busy = true;
    const t0 = Date.now();
    const label = h("p", {});
    const tick = () => { label.textContent = `${Math.round((Date.now() - t0) / 1000)} s elapsed · ${payload.modality === "video"
      ? "videos usually take 20–90 s on a laptop" : "usually a few seconds"}`; };
    tick();
    const iv = setInterval(tick, 500);
    const overlay = h("div", { class: "busy", role: "status" }, h("div", {}, h("div", { class: "ring" }),
      h("h3", {}, "Analysing…"), h("p", {}, "Running the detector, the trust check and the forensic checks."), label));
    ws.append(overlay);
    try {
      const recd = await api.analyze(payload);
      store.records.set(recd.id, recd);
      const slot = d.files[payload.modality];
      if (slot) store.media.set(recd.id, { url: slot.url, kind: payload.modality });
      toast("Analysis complete", "success");
      location.hash = `#/results/${recd.id}`;
    } catch (e) {
      overlay.remove();
      toast(e.message, "danger", 5000);
    } finally { clearInterval(iv); busy = false; }
  }

  paint();
  const unsub = store.onStatus(() => { if (!busy) paint(); });
  return () => { unsub(); stopRec(); clearInterval(timer); };
}
