# Deployment Guide (Free Public Domains for Thesis / Portfolio)

You can publish **NeuroVision AI** using free tiers on **Vercel** (`.vercel.app`) for the React + Vite frontend and **Render** (`.onrender.com`) for the FastAPI backend + PostgreSQL.

---

## 1. Recommended Free Online Database: Supabase (PostgreSQL + Image BLOBs)
To store **all case records AND uploaded MRI images / masks online** (reducing load on your laptop and preventing history loss):
1. Create a free project on [Supabase](https://supabase.com) (500 MB PostgreSQL free tier).
2. Go to **Project Settings → Database → Connection string (URI)** and copy the PostgreSQL URI.
3. Create `NeuroVisionAI/backend/.env` (from `.env.example`) and set:
   ```env
   DATABASE_URL=postgresql://postgres.<ref>:<YOUR_PASSWORD>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require
   ```
   *(The backend automatically normalizes `postgresql://` to `postgresql+psycopg://` and stores `scan_blob`, `preview_blob`, and `mask_blob` directly inside PostgreSQL.)*

---

## 2. Push to GitHub
Ensure `NeuroVisionAI/` is pushed to your GitHub repository (sensitive `storage/`, `datasets/`, `models/`, and `backend/venv/` are already excluded by `.gitignore`).

---

## 2. Deploy Backend on Render (`https://<your-app>.onrender.com`)
1. Sign in to [Render](https://render.com) with GitHub.
2. Click **New + → Blueprint** and select your repository.
3. Render automatically reads `NeuroVisionAI/render.yaml` and provisions:
   - **Web Service**: `neurovision-ai-api` (FastAPI, Python 3.10, health check `/api/v1/health`)
   - **PostgreSQL**: `neurovision-ai-db` (free tier)
4. Once deployed, copy your public backend URL (e.g., `https://neurovision-ai-api.onrender.com`).
   - Verify `/api/v1/health` and `/docs` open in your browser.
   - *Note*: Render free web services spin down after 15 minutes of inactivity and wake up on the first request (~30–50s).

---

## 3. Deploy Frontend on Vercel (`https://<your-app>.vercel.app`)
1. Sign in to [Vercel](https://vercel.com) with GitHub.
2. Click **Add New → Project** and import your repository.
3. Set **Root Directory** to `NeuroVisionAI/frontend`.
4. Vercel detects `vite` and `vercel.json` automatically.
5. Add **Environment Variable**:
   - `VITE_API_BASE_URL` = `https://neurovision-ai-api.onrender.com` *(no trailing slash)*
6. Click **Deploy**. Your thesis demo will be live at `https://<your-project>.vercel.app`!

---

## 4. Local Full-Stack with Docker Compose
```powershell
cd "c:\Users\chbhu\Desktop\Brain Tumor\NeuroVisionAI"
docker compose up --build
```
