# DermaCare AI

<p align="center">
  <img src="frontend/public/dermacare-logo.png" alt="DermaCare AI Logo"/>
</p>

A preliminary screening and self-care assistant for skin, hair and nail concerns.

> **Medical disclaimer:** DermaCare AI does not provide medical diagnoses. Any future output is
> informational, shows uncertainty, and is not a substitute for a qualified healthcare professional.

## Status

Initial setup only. Implemented: project structure, a React frontend shell, a FastAPI backend with a
health check, and frontend-to-backend wiring. No ML model exists yet and the app produces no predictions.

## Planned features

1. Upload skin, hair or nail images
2. ML image analysis (PyTorch)
3. Possible conditions with uncertainty information
4. Evidence-based self-care recommendations
5. Warnings on when to seek professional care
6. Screening history (PostgreSQL)
7. Screening reports

## Structure

```
frontend/   React + Vite + Ant Design
backend/    FastAPI app (app/main.py, app/routers/, tests/)
ml/         PyTorch code (placeholder)
```

## Run locally

Prerequisites: Node 20+, Python 3.10+.

Backend (from `backend/`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs. Health check: http://127.0.0.1:8000/api/health

Frontend (from `frontend/`, in a second terminal):

```powershell
npm install
copy .env.example .env
npm run dev
```

Open http://localhost:5173. The frontend calls the backend directly at `VITE_API_BASE_URL`
(default `http://localhost:8000`); the backend allows this origin through CORS.

Backend tests: run `pytest` in `backend/`.
