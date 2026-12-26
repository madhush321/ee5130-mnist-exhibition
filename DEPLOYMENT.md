# Permanent Free Public URL — Deployment Guide

The Cloudflare Quick Tunnel (`*.trycloudflare.com`) is free and instant, **but** it only stays online while your laptop is turned on and rotates its URL whenever restarted.

For a **permanent, 24/7 free HTTPS URL** (`https://<your-app>.streamlit.app`) that stays online even when your PC is off, deploy this folder to **Streamlit Community Cloud** (no credit card required).

## Already Prepared for You
- Created `data/clu_sub_features.npz` (**2.69 MB**) so the app no longer needs the 142.77 MB `data/features_cache.npz` (which exceeds GitHub's 100 MB per-file limit).
- Added `.gitignore` excluding `data/features_cache.npz`, `data/ae_latent_d32.npz`, `bin/`, `report_qa_pages/`, and `__pycache__/`.
- Largest remaining file is `models/classification/knn.joblib` (**30.94 MB**), safely under GitHub's 100 MB limit.
- Added `requirements-cloud.txt` with Linux/cloud-compatible packages (`tensorflow-cpu`, no Windows-only nightly builds).

## 3-Step Deployment (Takes ~3 Minutes)
1. **Create a free GitHub repository** (e.g., `ee5130-mnist-exhibition`) at https://github.com/new.
2. **Push this project folder to GitHub**:
   ```powershell
   cd "c:\Users\ASUS\Desktop\New Folder\ee5130_mnist_project"
   git init
   git add .
   git commit -m "EE5130 MNIST Mini Exhibition"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/ee5130-mnist-exhibition.git
   git push -u origin main
   ```
   *(If deploying directly on Streamlit Community Cloud, temporarily copy `requirements-cloud.txt` to `requirements.txt` on the cloud branch, or swap it in the repo before deploying, and keep `requirements-local.txt` for Python 3.14 Windows.)*
3. **Deploy on Streamlit Community Cloud**:
   - Sign in at https://share.streamlit.io with GitHub.
   - Click **Create app** → select your repository, branch `main`, and main file path `streamlit_app.py`.
   - Under **Advanced settings**, choose **Python 3.11 or 3.12** (recommended for TensorFlow CPU compatibility).
   - Click **Deploy**. In ~2–3 minutes you will receive a **permanent free URL**:
     `https://<your-chosen-subdomain>.streamlit.app`

## Alternative: Permanent URL on Your Own PC (Free Cloudflare Named Tunnel)
If you own a domain on Cloudflare, you can run a permanent named tunnel with `bin\cloudflared.exe` (`cloudflared tunnel login` → `create` → `route dns`), pointing to `http://127.0.0.1:8501`. This keeps a fixed URL, though your PC still needs to stay on.
