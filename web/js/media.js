// Browser-side media helpers: waveform peaks, waveform drawing, video frame capture.

export async function audioPeaks(file, n = 480) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  const ctx = new Ctx();
  try {
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const ch = buf.getChannelData(0), step = Math.max(1, Math.floor(ch.length / n)), out = [];
    let max = 1e-9;
    for (let i = 0; i < n; i++) {
      let m = 0;
      for (let j = i * step; j < Math.min(ch.length, (i + 1) * step); j++) m = Math.max(m, Math.abs(ch[j]));
      out.push(m); max = Math.max(max, m);
    }
    return { peaks: out.map((v) => v / max), duration: buf.duration, sampleRate: buf.sampleRate };
  } catch { return null; } finally { ctx.close(); }
}

// segments: [{start, end, p}] shaded behind the waveform; progress: 0..1 playhead
export function drawWave(canvas, peaks, { segments = [], duration = 0, progress = null } = {}) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth || 600, hgt = canvas.clientHeight || 96;
  canvas.width = w * dpr; canvas.height = hgt * dpr;
  const g = canvas.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, hgt);
  if (duration > 0) {
    for (const s of segments) {
      const x0 = (s.start / duration) * w, x1 = (s.end / duration) * w, a = s.p;
      g.fillStyle = a >= 0.5 ? `rgba(239,68,68,${0.08 + 0.32 * (a - 0.5) * 2})` : `rgba(34,197,94,${0.08 + 0.25 * (0.5 - a) * 2})`;
      g.fillRect(x0, 0, Math.max(1, x1 - x0), hgt);
    }
  }
  const n = peaks.length, bw = w / n, mid = hgt / 2;
  for (let i = 0; i < n; i++) {
    const v = Math.max(0.02, peaks[i]) * (hgt * 0.42);
    const played = progress !== null && i / n <= progress;
    g.fillStyle = played ? "#C4B5FD" : "rgba(148,163,184,0.55)";
    g.fillRect(i * bw, mid - v, Math.max(1, bw - 1), 2 * v);
  }
  if (progress !== null) {
    g.fillStyle = "#fff";
    g.fillRect(progress * w, 0, 1.5, hgt);
  }
}

// grab small JPEG thumbnails of a video at given times (seconds); returns [{t, url}]
export function captureFrames(src, times, width = 240) {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    v.muted = true; v.preload = "auto"; v.src = src; v.playsInline = true;
    const out = []; let i = 0;
    const canvas = document.createElement("canvas");
    const next = () => {
      if (i >= times.length) { resolve(out); v.removeAttribute("src"); v.load(); return; }
      v.currentTime = Math.min(times[i], Math.max(0, (v.duration || times[i]) - 0.05));
    };
    v.addEventListener("loadeddata", next, { once: true });
    v.addEventListener("seeked", () => {
      const r = v.videoHeight / v.videoWidth || 0.625;
      canvas.width = width; canvas.height = Math.round(width * r);
      canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
      out.push({ t: times[i], url: canvas.toDataURL("image/jpeg", 0.75) });
      i++; next();
    });
    v.addEventListener("error", () => resolve(out), { once: true });
    setTimeout(() => resolve(out), 15000);
  });
}
