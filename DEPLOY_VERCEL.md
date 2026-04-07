# Deploy To Vercel (FastAPI)

## 1. Prerequisites

- GitHub repo already connected to Vercel
- Vercel project created from this repository

## 2. Required Environment Variables (Vercel Project Settings)

- `GEMINI_API_KEY`
- `GAMMA_API_KEY`
- `PIPELINE_WORKERS` (recommended: `1`)
- `GEMINI_CONCURRENCY` (recommended: `1`)
- `GAMMA_CONCURRENCY` (recommended: `1`)
- `MAX_FILES_PER_UPLOAD` (recommended: `50`)
- `SUPABASE_URL` (example: `https://<project-ref>.supabase.co`)
- `SUPABASE_ANON_KEY`
- `SUPABASE_BUCKET` (example: `tg-pdfs`)
- `SUPABASE_SERVICE_ROLE_KEY` (server-side only, never expose to browser)
- `SUPABASE_JOBS_TABLE` (optional, default: `tg_jobs`)

## 3. Deploy

### Dashboard

1. Open Vercel Dashboard
2. Import or open this project
3. Confirm `vercel.json` is detected
4. Add env vars
5. Deploy

### CLI

```bash
npm i -g vercel
vercel login
vercel --prod
```

## 4. Verify

- `/api/health`
- `/docs`
- `/`

## Notes

- Job state persistence now uses Supabase Postgres with per-job secret tokens, so end users do not need login.
- Apply SQL in [webtool/sql/supabase_jobs.sql](webtool/sql/supabase_jobs.sql) before production deploy.
- Uploads now go browser -> Supabase Storage -> API job enqueue to avoid Vercel payload size errors.
- Your Supabase bucket must allow client uploads with anon key (recommended: a dedicated bucket + strict storage policies).
