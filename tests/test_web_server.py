"""Web app (server.py + mirage/service.py): security guard, ID checks and a full analyze -> history -> report flow."""
import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

TEXT = ("Furthermore, it is important to note that overall, in summary, additionally this is crucial. " * 6).strip()
H = {"X-MIRAGE": "1"}


@pytest.fixture(scope="module")
def client(trained):
    import server
    from mirage.forensics import Forensics
    from mirage.system import Mirage

    m = Mirage(tags={"text": "tfidf", "image": "cnn", "audio": "melcnn", "video": "frame"}, device="cpu")
    server.svc.M, server.svc.F, server.svc.state = m, Forensics(m, stability=False), "ready"
    return TestClient(server.app, base_url="http://127.0.0.1")


def test_default_bind_is_loopback(monkeypatch):
    import server

    monkeypatch.delenv("MIRAGE_HOST", raising=False)
    monkeypatch.delenv("SPACE_ID", raising=False)
    assert server.server_host() == "127.0.0.1"


def test_guard_blocks_missing_header_and_foreign_host(client):
    assert client.post("/api/analyze", data={"modality": "text", "text": TEXT}).status_code == 403
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 403
    r = client.get("/api/status")
    assert r.status_code == 200 and r.json()["state"] == "ready"
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY" and r.headers["cache-control"] == "no-store"


def test_bad_ids_and_extensions_are_rejected(client):
    assert client.get("/api/history/../../etc").status_code == 404
    assert client.get("/api/history/zzzz").status_code == 404
    assert client.delete("/api/history/notanid", headers=H).status_code == 404
    r = client.post("/api/analyze", headers=H, data={"modality": "image"},
                    files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400


def test_text_flow_history_report_delete(client):
    r = client.post("/api/analyze", headers=H, data={"modality": "text", "text": TEXT})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["verdict"] in ("likely synthetic", "likely authentic", "uncertain") and len(rec["id"]) == 32
    assert any(i["id"] == rec["id"] for i in client.get("/api/history").json()["items"])
    assert client.get(f"/api/history/{rec['id']}").json()["modality"] == "text"
    rep = client.get(f"/report/{rec['id']}")
    assert rep.status_code == 200 and "MIRAGE" in rep.text
    assert '/static/js/print.js' in client.get(f"/report/{rec['id']}/print").text
    assert client.get("/api/stats").json()["total"] >= 1
    assert client.delete(f"/api/history/{rec['id']}", headers=H).json()["deleted"]
    assert client.get(f"/api/history/{rec['id']}").status_code == 404


def test_image_and_audio_uploads(client, image_folder, audio_folder):
    img = os.path.join(image_folder, "test", "FAKE", "0.png")
    with open(img, "rb") as f:
        r = client.post("/api/analyze", headers=H, data={"modality": "image"}, files={"file": ("a.png", f, "image/png")})
    assert r.status_code == 200, r.text
    wav = os.path.join(audio_folder, "test", "real", "0.wav")
    with open(wav, "rb") as f:
        r = client.post("/api/analyze", headers=H, data={"modality": "audio"}, files={"file": ("a.wav", f, "audio/wav")})
    assert r.status_code == 200, r.text
    assert len(r.json()["waveform"]) > 0


def test_settings_saving_and_public_mode(client, monkeypatch):
    assert client.put("/api/settings", headers=H, json={"save_history": False}).json()["save_history"] is False
    rec = client.post("/api/analyze", headers=H, data={"modality": "text", "text": TEXT}).json()
    assert client.get(f"/api/history/{rec['id']}").status_code == 200  # kept for this session only
    assert not os.path.exists(os.path.join(os.environ["MIRAGE_DATA_DIR"], "history", f"{rec['id']}.json"))
    client.put("/api/settings", headers=H, json={"save_history": True})

    # public demo (Hugging Face Space): nothing listed or saved, settings locked
    import mirage.service as S

    monkeypatch.setattr(S, "PUBLIC", True)
    rec = client.post("/api/analyze", headers=H, data={"modality": "text", "text": TEXT}).json()
    assert client.get("/api/history").json()["items"] == []
    assert client.get(f"/api/history/{rec['id']}").status_code == 200  # only via its own random id
    assert not os.path.exists(os.path.join(os.environ["MIRAGE_DATA_DIR"], "history", f"{rec['id']}.json"))
    assert client.put("/api/settings", headers=H, json={"save_history": True}).status_code == 403
    assert client.delete("/api/history", headers=H).status_code == 403
    assert client.get("/api/status").json()["data_dir"] is None
