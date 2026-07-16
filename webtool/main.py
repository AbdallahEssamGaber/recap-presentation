import json
import logging
import os
import secrets
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape as xml_escape

import requests
from dotenv import load_dotenv
from fastapi import (BackgroundTasks, FastAPI, File, Form, HTTPException,
                     Query, UploadFile)
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               RedirectResponse, StreamingResponse)
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
WEBTOOL_DIR = Path(__file__).resolve().parent

# Support common local env file locations used in this repo.
load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / ".env.local")
load_dotenv(WEBTOOL_DIR / ".env")

from webtool.services.errors import ServiceError
from webtool.services.gamma_service import (create_generation,
                                            wait_for_completion)
from webtool.services.gemini_service import generate_text_from_pdf

app = FastAPI(title="PDF to Gemini to Gamma")

JOB_TTL_SECONDS = 3600
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
MAX_FILES_PER_UPLOAD = max(1, int(os.getenv("MAX_FILES_PER_UPLOAD", "50")))
ALLOWED_EXTENSIONS = {".pdf"}
ALLOWED_MIME_TYPES = {"application/pdf"}
PIPELINE_WORKERS = max(1, int(os.getenv("PIPELINE_WORKERS", "3")))
GEMINI_CONCURRENCY = max(1, int(os.getenv("GEMINI_CONCURRENCY", "2")))
GAMMA_CONCURRENCY = max(1, int(os.getenv("GAMMA_CONCURRENCY", "2")))
SUPABASE_URL = (os.getenv("SUPABASE_URL") or "").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY") or ""
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET") or ""
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or ""
SUPABASE_JOBS_TABLE = os.getenv("SUPABASE_JOBS_TABLE") or "tg_jobs"
SUPABASE_DB_TIMEOUT_SECONDS = float(os.getenv("SUPABASE_DB_TIMEOUT_SECONDS", "8"))

jobs: dict[str, dict] = {}
logger = logging.getLogger("webtool.pipeline")
jobs_condition = threading.Condition()
jobs_version = 0
pipeline_executor = ThreadPoolExecutor(max_workers=PIPELINE_WORKERS)
gemini_semaphore = threading.Semaphore(GEMINI_CONCURRENCY)
gamma_semaphore = threading.Semaphore(GAMMA_CONCURRENCY)

def _build_recap_gamma_prompt(recap_text: str) -> str:
    cleaned = (recap_text or "").strip()
    if not cleaned:
        raise ServiceError(
            provider="pipeline",
            code="empty_source_content",
            message="Gemini returned empty recap content.",
            retriable=False,
        )
    return "# مراجعة الجلسة\n\n" + cleaned


class StorageFileItem(BaseModel):
    filename: str
    file_url: str


class StorageUploadRequest(BaseModel):
    files: list[StorageFileItem]


class JobRefItem(BaseModel):
    job_id: str
    job_token: str


def _now() -> float:
    return time.time()


def _touch_jobs_locked() -> None:
    global jobs_version
    jobs_version += 1
    jobs_condition.notify_all()


def _cleanup_jobs() -> None:
    # Memory-only eviction. Without a database to restore evicted jobs from,
    # dropping them would lose the results entirely, so keep everything.
    if not _supabase_db_ready():
        return
    cutoff = _now() - JOB_TTL_SECONDS
    with jobs_condition:
        stale = []
        for job_id, data in jobs.items():
            status = data.get("status")
            is_terminal = _is_terminal_status(status)
            if is_terminal and data.get("updated_at", 0) < cutoff:
                stale.append(job_id)
        if not stale:
            return
        for job_id in stale:
            jobs.pop(job_id, None)
        _touch_jobs_locked()


def _update_job(job_id: str, **fields) -> None:
    patch_fields = dict(fields)
    patch_fields["updated_at"] = _now()

    job_token = None
    with jobs_condition:
        job = jobs.get(job_id)
        if job:
            job.update(fields)
            job["updated_at"] = patch_fields["updated_at"]
            job_token = job.get("job_token")
        elif fields.get("job_token"):
            job_token = fields.get("job_token")
        _touch_jobs_locked()

    if job_token:
        _db_update_job(job_id, str(job_token), patch_fields)


def _create_job(job_id: str, original_filename: str) -> str:
    job_token = _create_job_token()
    now_ts = _now()

    with jobs_condition:
        jobs[job_id] = {
            "id": job_id,
            "job_token": job_token,
            "status": "queued",
            "stage": "queued",
            "created_at": now_ts,
            "updated_at": now_ts,
            "original_filename": original_filename,
            "gamma_url": None,
            "export_url": None,
            "result_url": None,
            "error": None,
            "error_details": None,
        }
        _touch_jobs_locked()

    _db_insert_job(job_id, job_token, original_filename)
    return job_token


def _cleanup_temp_folder(temp_dir: str | None) -> None:
    if temp_dir and os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


def _validate_pdf(file: UploadFile) -> None:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Invalid content type. Only application/pdf is accepted.")


def _validate_pdf_name(name: str) -> None:
    ext = Path(name or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")


def _supabase_ready() -> bool:
    return bool(SUPABASE_URL and SUPABASE_ANON_KEY and SUPABASE_BUCKET)


def _supabase_db_ready() -> bool:
    return bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY and SUPABASE_JOBS_TABLE)


def _jobs_table_url() -> str:
    return f"{SUPABASE_URL}/rest/v1/{SUPABASE_JOBS_TABLE}"


def _jobs_db_headers(*, include_prefer: bool = False) -> dict[str, str]:
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }
    if include_prefer:
        headers["Prefer"] = "return=minimal"
    return headers


def _is_terminal_status(status: str | None) -> bool:
    return status in {"completed", "failed", "expired"}


def _parse_job_ref(value: str) -> tuple[str, str] | None:
    if not value or ":" not in value:
        return None
    job_id, job_token = value.split(":", 1)
    if not job_id or not job_token:
        return None
    return job_id, job_token


def _job_response_payload(job_id: str, data: dict) -> dict:
    row = dict(data)
    row.pop("job_token", None)
    row["job_id"] = job_id
    return row


def _create_job_token() -> str:
    return secrets.token_urlsafe(24)


def _db_insert_job(job_id: str, job_token: str, original_filename: str) -> None:
    if not _supabase_db_ready():
        return

    now_ts = _now()
    payload = {
        "id": job_id,
        "job_token": job_token,
        "status": "queued",
        "stage": "queued",
        "created_at": now_ts,
        "updated_at": now_ts,
        "original_filename": original_filename,
        "gamma_url": None,
        "export_url": None,
        "result_url": None,
        "error": None,
        "error_details": None,
    }
    try:
        response = requests.post(
            _jobs_table_url(),
            headers=_jobs_db_headers(include_prefer=True),
            json=payload,
            timeout=SUPABASE_DB_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except Exception:
        logger.exception("Failed to insert job %s into Supabase table %s", job_id, SUPABASE_JOBS_TABLE)


def _db_update_job(job_id: str, job_token: str, fields: dict) -> None:
    if not _supabase_db_ready() or not fields:
        return

    try:
        response = requests.patch(
            _jobs_table_url(),
            headers=_jobs_db_headers(include_prefer=True),
            params={
                "id": f"eq.{job_id}",
                "job_token": f"eq.{job_token}",
            },
            json=fields,
            timeout=SUPABASE_DB_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except Exception:
        logger.exception("Failed to update job %s in Supabase table %s", job_id, SUPABASE_JOBS_TABLE)


def _db_get_job(job_id: str, job_token: str) -> tuple[dict | None, bool]:
    """Return (row, query_ok). query_ok False means the lookup could not run
    (DB not configured or request failed), so a missing row is not authoritative."""
    if not _supabase_db_ready():
        return None, False

    try:
        response = requests.get(
            _jobs_table_url(),
            headers=_jobs_db_headers(),
            params={
                "select": "id,job_token,status,stage,created_at,updated_at,original_filename,gamma_url,export_url,result_url,error,error_details,gamma_generation_id",
                "id": f"eq.{job_id}",
                "job_token": f"eq.{job_token}",
                "limit": "1",
            },
            timeout=SUPABASE_DB_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        rows = response.json()
        if not rows:
            return None, True
        row = rows[0]
        row["id"] = row.get("id") or job_id
        return row, True
    except Exception:
        logger.exception("Failed to fetch job %s from Supabase table %s", job_id, SUPABASE_JOBS_TABLE)
        return None, False


def _get_job_data(job_id: str, job_token: str | None) -> tuple[dict | None, bool]:
    """Return (data, authoritative). When data is None, authoritative True means
    the job definitely does not exist; False means the lookup was inconclusive
    (e.g. transient DB error) and callers should not report the job as gone."""
    if not job_token:
        return None, True

    with jobs_condition:
        data = jobs.get(job_id)
        if data and data.get("job_token") == job_token:
            return dict(data), True

    row, query_ok = _db_get_job(job_id, job_token)
    if not row:
        return None, query_ok

    # Cache only terminal rows: non-terminal jobs are still being updated by the
    # process running the pipeline, so re-read them from the DB each time to
    # avoid serving a stale snapshot forever.
    if _is_terminal_status(row.get("status")):
        with jobs_condition:
            jobs[job_id] = dict(row)
            _touch_jobs_locked()

    return dict(row), True


def _job_download_name(job: dict, fallback: str = "gamma-result") -> str:
    original_name = job.get("original_filename") or f"{fallback}.pdf"
    safe_name = Path(original_name).name
    base_name = Path(safe_name).stem or fallback
    return f"RECAP-{base_name}.pdf"


def _xlsx_col_name(index: int) -> str:
    name = ""
    i = index
    while i > 0:
        i, rem = divmod(i - 1, 26)
        name = chr(65 + rem) + name
    return name


def _xlsx_inline_cell(col_index: int, row_index: int, value: str) -> str:
    col = _xlsx_col_name(col_index)
    safe_value = xml_escape(value or "")
    return (
        f'<c r="{col}{row_index}" t="inlineStr">'
        f'<is><t xml:space="preserve">{safe_value}</t></is>'
        "</c>"
    )


def _build_links_workbook(rows: list[dict[str, str]]) -> bytes:
    header = ["Name", "Gamma Link", "PPTX Link"]
    all_rows = [header] + [
        [row.get("name", ""), row.get("gamma_link", ""), row.get("pdf_link", "")]
        for row in rows
    ]

    sheet_rows: list[str] = []
    for r_idx, row_values in enumerate(all_rows, start=1):
        cells = "".join(
            _xlsx_inline_cell(c_idx, r_idx, str(value or ""))
            for c_idx, value in enumerate(row_values, start=1)
        )
        sheet_rows.append(f'<row r="{r_idx}">{cells}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        + "".join(sheet_rows)
        + "</sheetData>"
        "</worksheet>"
    )

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""
    package_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Gamma Links" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>"""
    workbook_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
  <fills count="1"><fill><patternFill patternType="none"/></fill></fills>
  <borders count="1"><border/></borders>
  <cellStyleXfs count="1"><xf/></cellStyleXfs>
  <cellXfs count="1"><xf xfId="0"/></cellXfs>
</styleSheet>"""
    core = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>Gamma Links Export</dc:title>
  <dc:creator>iSchool Recap Tool</dc:creator>
</cp:coreProperties>"""
    app_props = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>iSchool Recap Tool</Application>
</Properties>"""

    out = BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", package_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("docProps/core.xml", core)
        zf.writestr("docProps/app.xml", app_props)
    return out.getvalue()



def _run_pipeline(job_id: str, pdf_path: str, temp_dir: str) -> None:
    logger.info("Starting recap job %s for file %s", job_id, os.path.basename(pdf_path))
    _update_job(job_id, status="processing", stage="gemini")
    logger.info("Recap job %s stage -> gemini", job_id)

    try:
        from webtool.services.gemini_service import RECAP_EXTRACTION_PROMPT
        with gemini_semaphore:
            recap_text = generate_text_from_pdf(pdf_path, prompt=RECAP_EXTRACTION_PROMPT)

        _update_job(job_id, stage="gamma_create")
        logger.info("Recap job %s stage -> gamma_create", job_id)

        gamma_prompt = _build_recap_gamma_prompt(recap_text)

        with gamma_semaphore:
            generation_id = create_generation(
                gamma_prompt,
                generation_format="presentation",
                additional_instructions=(
                    "أنشئ عرضاً تقديمياً احترافياً للطلاب باللغة العربية يتضمن أربعة أقسام بهذا الترتيب: "
                    "1) 'مراجعة المفاهيم' — شريحة لكل مفهوم (المصطلح عنواناً والتعريف في الجسم), "
                    "2) 'وقت الأسئلة والأجوبة' — شريحة واحدة فقط تُعلن عن وقت الأسئلة (بدون أي محتوى إضافي), "
                    "3) 'المشروع' — هدف المشروع ثم شرائح للخطوات, "
                    "4) 'شكراً' — شريحة ختامية واحدة. "
                    "احتفظ بجميع النصوص كما هي — لا تعيد صياغتها أو تحذف أي محتوى. "
                    "اجعل الشرائح واضحة وجذابة بصرياً."
                ),
            )
            _update_job(job_id, stage="gamma_poll", gamma_generation_id=generation_id)
            logger.info("Recap job %s stage -> gamma_poll (generation_id=%s)", job_id, generation_id)
            gamma_result = wait_for_completion(generation_id)

        _update_job(
            job_id,
            status="completed",
            stage="done",
            gamma_generation_id=generation_id,
            gamma_url=gamma_result.get("gamma_url"),
            export_url=gamma_result.get("export_url"),
            result_url=gamma_result.get("result_url"),
        )
        logger.info("Recap job %s -> done", job_id)
    except ServiceError as exc:
        logger.error(
            "ServiceError in recap job %s (provider=%s, code=%s, status=%s): %s | raw: %s",
            job_id, exc.provider, exc.code, exc.status_code, exc.message, exc.raw_error,
        )
        _update_job(job_id, status="failed", error=exc.message, error_details=exc.to_dict())
    except Exception as exc:
        logger.exception("Unexpected error in recap job %s", job_id)
        _update_job(
            job_id,
            status="failed",
            error="Unexpected recap pipeline error.",
            error_details={
                "provider": "pipeline",
                "code": "unexpected_error",
                "message": "Unexpected recap pipeline error.",
                "quota_exhausted": False,
                "retriable": False,
                "status_code": None,
                "raw_error": str(exc),
            },
        )
    finally:
        _cleanup_temp_folder(temp_dir)


def _run_pipeline_from_url(job_id: str, file_url: str, filename: str) -> None:
    temp_dir = tempfile.mkdtemp(prefix="pdf-gemini-gamma-url-")
    pdf_path = os.path.join(temp_dir, filename or f"{job_id}.pdf")
    try:
        total = 0
        with requests.get(file_url, stream=True, timeout=90) as response:
            response.raise_for_status()
            with open(pdf_path, "wb") as out:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_FILE_SIZE_BYTES:
                        raise ServiceError(
                            provider="pipeline",
                            code="input_file_too_large",
                            message="File too large. Max size is 25MB.",
                            retriable=False,
                        )
                    out.write(chunk)

        _run_pipeline(job_id, pdf_path, temp_dir)
    except ServiceError as exc:
        logger.error("Remote file pipeline error in job %s: %s", job_id, exc.message)
        _update_job(job_id, status="failed", error=exc.message, error_details=exc.to_dict())
        _cleanup_temp_folder(temp_dir)
    except Exception as exc:
        logger.exception("Remote file download failed for job %s", job_id)
        _update_job(
            job_id,
            status="failed",
            error="Failed to fetch uploaded file from storage.",
            error_details={
                "provider": "pipeline",
                "code": "storage_fetch_failed",
                "message": "Failed to fetch uploaded file from storage.",
                "quota_exhausted": False,
                "retriable": True,
                "status_code": None,
                "raw_error": str(exc),
            },
        )
        _cleanup_temp_folder(temp_dir)


def _run_batch_pipeline(batch_items: list[dict]) -> None:
    """Run an uploaded batch with controlled concurrency for better throughput."""
    total = len(batch_items)
    logger.info("Starting concurrent batch with %s jobs (workers=%s)", total, PIPELINE_WORKERS)
    futures = []
    for idx, item in enumerate(batch_items, start=1):
        job_id = item["job_id"]
        logger.info("Batch enqueue %s/%s -> job %s", idx, total, job_id)
        if item.get("source") == "storage":
            futures.append(
                pipeline_executor.submit(
                    _run_pipeline_from_url,
                    job_id,
                    item["file_url"],
                    item["filename"],
                )
            )
        else:
            futures.append(
                pipeline_executor.submit(
                    _run_pipeline,
                    job_id,
                    item["pdf_path"],
                    item["temp_dir"],
                )
            )
    for future in futures:
        future.result()
    logger.info("Concurrent batch completed: %s jobs processed", total)


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "templates" / "index.html")


@app.get("/ischool-logo.png")
def ischool_logo() -> FileResponse:
    return FileResponse(Path(__file__).parent / "templates" / "ischool-logo.png")


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "healthy"}


@app.get("/api/storage-config")
def storage_config() -> dict:
    return {
        "enabled": _supabase_ready(),
        "supabase_url": SUPABASE_URL,
        "supabase_anon_key": SUPABASE_ANON_KEY,
        "supabase_bucket": SUPABASE_BUCKET,
    }


@app.post("/api/upload")
async def upload_pdf(background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)) -> dict:
    _cleanup_jobs()
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files in one request. Maximum allowed is {MAX_FILES_PER_UPLOAD}.",
        )

    created_jobs: list[dict] = []
    batch_items: list[dict] = []
    for file in files:
        _validate_pdf(file)

        job_id = str(uuid.uuid4())
        temp_dir = tempfile.mkdtemp(prefix="pdf-gemini-gamma-")
        pdf_path = os.path.join(temp_dir, file.filename or f"{job_id}.pdf")

        total = 0
        with open(pdf_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_FILE_SIZE_BYTES:
                    _cleanup_temp_folder(temp_dir)
                    raise HTTPException(status_code=413, detail="File too large. Max size is 25MB.")
                out.write(chunk)

        job_token = _create_job(job_id, file.filename or f"{job_id}.pdf")

        batch_items.append(
            {
                "source": "local",
                "job_id": job_id,
                "pdf_path": pdf_path,
                "temp_dir": temp_dir,
            }
        )
        created_jobs.append({"job_id": job_id, "job_token": job_token, "filename": file.filename or f"{job_id}.pdf"})

    background_tasks.add_task(_run_batch_pipeline, batch_items)

    return {
        "status": "queued",
        "count": len(created_jobs),
        "jobs": created_jobs,
        "job_ids": [item["job_id"] for item in created_jobs],
    }


@app.post("/api/upload-from-storage")
def upload_from_storage(background_tasks: BackgroundTasks, payload: StorageUploadRequest) -> dict:
    _cleanup_jobs()
    if not payload.files:
        raise HTTPException(status_code=400, detail="No files were provided.")
    if len(payload.files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files in one request. Maximum allowed is {MAX_FILES_PER_UPLOAD}.",
        )

    created_jobs: list[dict] = []
    batch_items: list[dict] = []

    for item in payload.files:
        _validate_pdf_name(item.filename)
        if not item.file_url:
            raise HTTPException(status_code=400, detail="Missing file_url for one of the files.")

        job_id = str(uuid.uuid4())
        job_token = _create_job(job_id, item.filename)
        created_jobs.append({"job_id": job_id, "job_token": job_token, "filename": item.filename})
        batch_items.append(
            {
                "source": "storage",
                "job_id": job_id,
                "filename": item.filename,
                "file_url": item.file_url,
            }
        )

    background_tasks.add_task(_run_batch_pipeline, batch_items)
    return {
        "status": "queued",
        "count": len(created_jobs),
        "jobs": created_jobs,
        "job_ids": [item["job_id"] for item in created_jobs],
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, job_token: str = Query(default="")) -> JSONResponse:
    _cleanup_jobs()
    payload, authoritative = _get_job_data(job_id, job_token)
    if not payload:
        if not authoritative:
            raise HTTPException(status_code=503, detail="Job status is temporarily unavailable. Try again.")
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(_job_response_payload(job_id, payload))


@app.get("/api/stream/jobs")
def stream_jobs(job_refs: list[str] = Query(default=[])) -> StreamingResponse:
    refs: list[JobRefItem] = []
    for value in job_refs:
        parsed = _parse_job_ref(value)
        if not parsed:
            continue
        refs.append(JobRefItem(job_id=parsed[0], job_token=parsed[1]))

    if not refs:
        raise HTTPException(status_code=400, detail="No valid job references provided.")

    def event_stream():
        last_seen_version = -1
        while True:
            with jobs_condition:
                if jobs_version == last_seen_version:
                    jobs_condition.wait(timeout=20)
                current_version = jobs_version

            snapshot = []
            for ref in refs:
                data, authoritative = _get_job_data(ref.job_id, ref.job_token)
                if not data:
                    # Only report a job as gone when we know for sure. A transient
                    # lookup failure must not flip a running job to a dead state
                    # in the UI, so skip it and keep the client's last known state.
                    if authoritative:
                        snapshot.append(
                            {
                                "job_id": ref.job_id,
                                "status": "failed",
                                "stage": "failed",
                                "error": "Job not found. It may have been lost after a server restart.",
                                "error_details": None,
                                "gamma_url": None,
                                "result_url": None,
                            }
                        )
                    continue
                snapshot.append(_job_response_payload(ref.job_id, data))

            payload = {
                "version": current_version,
                "jobs": snapshot,
            }
            last_seen_version = current_version

            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}/download")
def download_result(job_id: str, job_token: str = Query(default="")):
    _cleanup_jobs()
    payload, authoritative = _get_job_data(job_id, job_token)
    if not payload:
        if not authoritative:
            raise HTTPException(status_code=503, detail="Job status is temporarily unavailable. Try again.")
        raise HTTPException(status_code=404, detail="Job not found.")

    if payload.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Job is not completed yet.")

    download_url = payload.get("export_url") or payload.get("result_url")
    if not download_url:
        raise HTTPException(status_code=404, detail="Result URL is missing.")

    try:
        response = requests.get(download_url, stream=True, timeout=60)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "application/pdf")
        download_name = _job_download_name(payload)
        encoded_name = quote(download_name)
        disposition = f"attachment; filename*=UTF-8''{encoded_name}"
        return StreamingResponse(
            response.iter_content(chunk_size=8192),
            media_type=content_type,
            headers={"Content-Disposition": disposition},
        )
    except Exception:
        return RedirectResponse(download_url)


@app.get("/api/download-all")
def download_all_results(job_refs: list[str] = Query(default=[])):
    _cleanup_jobs()
    if not job_refs:
        raise HTTPException(status_code=400, detail="No job references provided.")

    completed_jobs = []
    for value in job_refs:
        parsed = _parse_job_ref(value)
        if not parsed:
            continue
        job_id, job_token = parsed
        data, _authoritative = _get_job_data(job_id, job_token)
        if data and data.get("status") == "completed":
            completed_jobs.append((job_id, dict(data)))

    if not completed_jobs:
        raise HTTPException(status_code=409, detail="No completed jobs available for download.")

    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for idx, (_job_id, data) in enumerate(completed_jobs, start=1):
            download_url = data.get("export_url") or data.get("result_url")
            if not download_url:
                continue

            try:
                response = requests.get(download_url, timeout=90)
                response.raise_for_status()
                filename = _job_download_name(data, fallback=f"gamma-result-{idx}")
                zip_file.writestr(filename, response.content)
            except Exception:
                continue

    zip_buffer.seek(0)
    if zip_buffer.getbuffer().nbytes == 0:
        raise HTTPException(status_code=502, detail="Failed to fetch completed PDFs for zip download.")

    zip_name = f"RECAP-all-{int(_now())}.zip"
    encoded_name = quote(zip_name)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
    )


@app.get("/api/export-links.xlsx")
def export_links_excel(job_refs: list[str] = Query(default=[])):
    _cleanup_jobs()
    if not job_refs:
        raise HTTPException(status_code=400, detail="No job references provided.")

    rows: list[dict[str, str]] = []
    for value in job_refs:
        parsed = _parse_job_ref(value)
        if not parsed:
            continue
        job_id, job_token = parsed
        data, _authoritative = _get_job_data(job_id, job_token)
        if not data:
            continue
        gamma_link = data.get("gamma_url") or ""
        pdf_link = data.get("export_url") or data.get("result_url") or ""
        if not gamma_link and data.get("status") != "completed":
            continue
        rows.append(
            {
                "name": data.get("original_filename") or f"{job_id}.pdf",
                "gamma_link": gamma_link,
                "pdf_link": pdf_link,
            }
        )

    if not rows:
        raise HTTPException(status_code=409, detail="No valid jobs with exportable links found.")

    workbook_bytes = _build_links_workbook(rows)
    filename = f"gamma-links-{int(_now())}.xlsx"
    encoded_name = quote(filename)
    return StreamingResponse(
        BytesIO(workbook_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
    )
