// All calls to the local MIRAGE server. Presentation code never builds URLs or parses errors itself.
const HDR = { "X-MIRAGE": "1" }; // required by the server for anything that changes state (blocks cross-site requests)

async function call(method, url, body, isForm = false) {
  const opts = { method, headers: { ...HDR } };
  if (body !== undefined) {
    if (isForm) opts.body = body;
    else { opts.body = JSON.stringify(body); opts.headers["Content-Type"] = "application/json"; }
  }
  let res;
  try { res = await fetch(url, opts); }
  catch { throw new Error("Cannot reach the MIRAGE server. Is the black start window still open?"); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
  return data;
}

export const api = {
  status: () => call("GET", "/api/status"),
  stats: () => call("GET", "/api/stats"),
  history: () => call("GET", "/api/history"),
  record: (id) => call("GET", `/api/history/${encodeURIComponent(id)}`),
  remove: (id) => call("DELETE", `/api/history/${encodeURIComponent(id)}`),
  clearHistory: () => call("DELETE", "/api/history"),
  saveSettings: (s) => call("PUT", "/api/settings", s),
  analyze: ({ modality, text, file, filename, transcript }) => {
    const fd = new FormData();
    fd.append("modality", modality);
    if (text) fd.append("text", text);
    if (transcript) fd.append("transcript", transcript);
    if (file) fd.append("file", file, filename || file.name);
    return call("POST", "/api/analyze", fd, true);
  },
  reportUrl: (id, download = false) => `/report/${encodeURIComponent(id)}${download ? "?download=1" : ""}`,
  printUrl: (id) => `/report/${encodeURIComponent(id)}/print`,
};
