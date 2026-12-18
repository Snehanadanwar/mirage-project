// Session state shared by the pages (kept in memory only; the server owns the saved history).
export const store = {
  status: null,              // /api/status
  draft: {                   // inputs the user is working on, kept while switching pages
    modality: "text", text: "", transcript: "",
    files: { image: null, speech: null, audio: null, video: null },
  },
  records: new Map(),        // id -> analysis record (cache)
  media: new Map(),          // id -> {url, kind} object URL of the analysed file, for previews in this session
  listeners: new Set(),
  setStatus(s) { this.status = s; this.listeners.forEach((f) => f(s)); },
  onStatus(f) { this.listeners.add(f); return () => this.listeners.delete(f); },
};
