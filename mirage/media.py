"""Small media helpers: read video frames with timestamps and extract a video's audio track (no GPU needed).

The audio track is decoded with the ffmpeg binary that ships inside the `imageio-ffmpeg` wheel, so nothing has to
be installed system-wide (also on Windows).
"""
import os
import subprocess
import tempfile

import numpy as np


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_audio(video_path, sr=16000):
    """Write the video's audio track as a mono WAV and return its path, or None if the video has no audio."""
    fd, out = tempfile.mkstemp(suffix=".wav", prefix="mirage_")
    os.close(fd)
    cmd = [ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-i", str(video_path), "-vn", "-ac", "1",
           "-ar", str(sr), "-f", "wav", out]
    proc = subprocess.run(cmd, capture_output=True, timeout=300)
    if proc.returncode != 0 or os.path.getsize(out) < 1000:
        os.remove(out)
        return None
    return out


def read_frames(video_path, fps=10.0, max_seconds=30.0, max_side=640, info=None):
    """Frames (RGB uint8) sampled at `fps` from the first `max_seconds`, with their timestamps in seconds.
    Frames are downscaled to at most `max_side` pixels (memory); `info` (a dict) receives the native size."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(native / fps)))
    frames, times, i = [], [], 0
    while True:
        ok = cap.grab()
        if not ok or i / native > max_seconds:
            break
        if i % step == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            h, w = bgr.shape[:2]
            if info is not None:
                info["width"], info["height"] = w, h
            if max(h, w) > max_side:
                s = max_side / max(h, w)
                bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            times.append(i / native)
        i += 1
    cap.release()
    duration = (n_total / native) if n_total else (times[-1] if times else 0.0)
    return frames, np.array(times), float(duration)


def audio_envelope(wav, sr, times, win=0.1):
    """RMS loudness of `wav` around each timestamp (seconds), for lip-sync analysis."""
    half = int(sr * win / 2)
    idx = (np.asarray(times) * sr).astype(int)
    return np.array([np.sqrt(np.mean(wav[max(0, i - half):i + half] ** 2) + 1e-12) if i < len(wav) else 0.0
                     for i in idx])
