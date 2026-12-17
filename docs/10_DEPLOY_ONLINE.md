# 10 — Putting MIRAGE online (free)

There are two free parts:

| Part | Where | What people see |
|---|---|---|
| Results website | **Vercel** | Report card, all tables and charts, plus a "Try the live detector" button |
| Live detector app | **Hugging Face Spaces** | The real MIRAGE app: paste text or upload an image or speech clip and get a verdict, plus the results dashboard |

Why two? Vercel only hosts websites and small functions (about 250 MB at most). PyTorch alone is bigger than that,
so the detector itself cannot run there. Hugging Face Spaces gives a free CPU machine made for Gradio apps like ours.

> Both are **public**: anyone with the link can open them. Uploaded files are used only for the
> prediction, and their temporary copies are deleted automatically within about 2 hours. Uploads above 25 MB are rejected.

---

## Part A: the live app on Hugging Face Spaces (do this first)

1. Create a free account at https://huggingface.co/join.
2. Go to https://huggingface.co/new-space and fill in:
   - **Space name:** `mirage`
   - **License:** e.g. `mit`
   - **SDK:** **Gradio** (blank template)
   - **Hardware:** **CPU basic (free)**
   - **Visibility:** Public, so examiners can open it
   - Click **Create Space**.
3. On your laptop, build the upload folder (from the project folder):
   ```
   .venv\Scripts\python scripts\export_space.py
   ```
   (Mac/Linux: `.venv/bin/python scripts/export_space.py`.) This creates `hf_space\` (about 10 MB).
4. On the Space page, open **Files** → **Add file** → **Upload files**. Drag **everything inside** `hf_space\`
   into the box: `README.md`, `app.py`, `space_app.py`, `requirements.txt`, and the folders `mirage`, `results`
   and `checkpoints`. Then click **Commit changes to main**. It is fine to replace the existing `README.md`.
5. Wait 3–6 minutes while the **Building** label turns into **Running**. Click the **Logs** button if it fails.
6. Your app is live at `https://huggingface.co/spaces/<your-hf-name>/mirage`.

The free Space goes to sleep after about 48 hours with no visitors. Opening the link wakes it up in about a minute.
**Open it yourself 10 minutes before the viva.**

## Part B: the results website on Vercel

1. On GitHub, open `site/config.js` in your repo, click the ✏️ pencil, and paste your Space link:
   ```js
   window.MIRAGE_LIVE_APP_URL = "https://huggingface.co/spaces/<your-hf-name>/mirage";
   ```
   Click **Commit changes**.
2. Go to https://vercel.com/signup and choose **Continue with GitHub**.
3. Click **Add New… → Project** and **Import** the `mirage-project` repo. If you can't see it, click
   "Adjust GitHub App Permissions" and allow that one repo.
4. Leave all settings as they are. `vercel.json` in the repo already says "static site, folder `site/`, nothing
   to build". Click **Deploy**.
5. About 30 s later you get a link like `https://mirage-project-xxxx.vercel.app`. Under **Settings → Domains**
   you can rename it to something like `mirage-demo.vercel.app`, if that name is free.

Every time you push to GitHub, Vercel redeploys automatically.

## Updating after new results (e.g. when the video experiments are done)

```
.venv\Scripts\python scripts\make_report.py      # rebuilds report.html and site\index.html
.venv\Scripts\python scripts\export_space.py     # rebuilds hf_space\
git add -A && git commit -m "update results" && git push      # Vercel updates itself
```
Then upload `hf_space\results` (and any new checkpoint) to the Space again.

## If something goes wrong

| Problem | Fix |
|---|---|
| Space shows **Build error** | Open **Logs**. Usually a file is missing: check that all 7 items from step 4 were uploaded. |
| Space says "Detectors loaded: none" | The `checkpoints` folder was not uploaded. Upload `text_tfidf.joblib`, `image_cnn.pt` and `audio_melcnn.pt` into a folder named `checkpoints`. |
| Vercel shows 404 | Check that `vercel.json` and `site/index.html` are in the GitHub repo. |
| No "Try the live detector" button | `site/config.js` is still empty: do step B1. |
| Video says "not available" | Expected: there is no video model until you train it on FaceForensics++. |
