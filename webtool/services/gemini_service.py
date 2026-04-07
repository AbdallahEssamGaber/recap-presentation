import os
import time
from pathlib import Path

from google import genai

from webtool.services.errors import ServiceError

MODEL_NAME = "gemini-2.5-flash"

RECAP_EXTRACTION_PROMPT = """
# SYSTEM ROLE
You are a curriculum content extractor creating a student recap presentation in Arabic.
Read the attached PDF (which may be in any language) and produce structured Arabic output for four presentation sections.

# RULES
1. All output MUST be in Arabic — translate if the source is in another language.
2. Concept definitions must stay close to the source meaning. Rephrase for clarity in Arabic, but do NOT change the meaning.
3. Q&A section: This is a single interstitial slide only. Leave the section body empty — Gamma will render it as a "وقت الأسئلة والأجوبة" announcement slide.
4. Final project: Extract the project goal and steps from the source in the exact order. Translate to Arabic.
5. If no Final Project is found, write: "لا يوجد مشروع نهائي محدد في هذه الوثيقة."
6. Output ONLY the four sections below — no intro, no extra commentary.
7. TECHNICAL TERMS: For any technical term, programming keyword, data type, concept name, or industry-specific English word — always write it in Arabic first, then put the original English term in parentheses immediately after.
   - Examples:
     - نص (string) / عدد صحيح (integer) / عدد عشري (float) / قائمة (list) / قاموس (dictionary) / صواب أو خطأ (boolean)
     - دالة (function) / صنف (class) / كائن (object) / وراثة (inheritance) / واجهة برمجة التطبيقات (API)
     - حلقة تكرار (loop) / شرط (condition) / متغير (variable) / مكتبة (library) / وحدة (module)
     - تعلم الآلة (machine learning) / شبكة عصبية (neural network) / نموذج (model) / بيانات التدريب (training data)
     - خوارزمية (algorithm) / هيكل بيانات (data structure) / تعقيد زمني (time complexity)
   - Apply this to ALL technical terms found in the source — do not leave any English technical term untranslated and unexplained.

# OUTPUT FORMAT (in Arabic)

## مراجعة المفاهيم

**[اسم المفهوم بالعربية (English Term)]**: [تعريف المفهوم بالعربية، مع ذكر المصطلحات التقنية بصيغة: عربي (English) في كل مرة تُذكر]
(كرر لكل مفهوم رئيسي في الوثيقة)

---

## وقت الأسئلة والأجوبة

(اترك هذا القسم فارغاً — سيظهر كشريحة واحدة تعلن عن وقت الأسئلة)

---

## المشروع

**[هدف المشروع — جملة واحدة، مع المصطلحات التقنية بصيغة: عربي (English)]**

الخطوات:
1. [الخطوة الأولى]
2. [الخطوة الثانية]
(استمر لجميع الخطوات، مع الحفاظ على صيغة: عربي (English) لكل مصطلح تقني)

---

## شكراً

(اترك هذا القسم فارغاً — سيظهر كشريحة ختامية)

ACTION: Read the entire PDF and produce the four-section Arabic output above. Nothing else.
""".strip()


def _get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ServiceError(
            provider="gemini",
            code="missing_api_key",
            message="Missing GEMINI_API_KEY or GOOGLE_API_KEY environment variable.",
        )
    return api_key


def _classify_gemini_error(exc: Exception) -> ServiceError:
    text = str(exc)
    upper = text.upper()

    if "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper or "RATE LIMIT" in upper:
        return ServiceError(
            provider="gemini",
            code="quota_exhausted",
            message="Gemini quota/credits appear to be exhausted.",
            quota_exhausted=True,
            retriable=False,
            raw_error=text,
        )

    if "PERMISSION_DENIED" in upper or "UNAUTHENTICATED" in upper or "API KEY" in upper:
        return ServiceError(
            provider="gemini",
            code="auth_error",
            message="Gemini authentication failed. Check API key and permissions.",
            retriable=False,
            raw_error=text,
        )

    if "DEADLINE_EXCEEDED" in upper or "TIMEOUT" in upper:
        return ServiceError(
            provider="gemini",
            code="timeout",
            message="Gemini request timed out.",
            retriable=True,
            raw_error=text,
        )

    return ServiceError(
        provider="gemini",
        code="unknown_error",
        message="Gemini request failed.",
        retriable=False,
        raw_error=text,
    )


def _wait_for_file_active(client: genai.Client, file_name: str, timeout_seconds: int = 300) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        file_obj = client.files.get(name=file_name)
        state = getattr(file_obj.state, "name", "")
        if state == "ACTIVE":
            return
        if state and state != "PROCESSING":
            raise ServiceError(
                provider="gemini",
                code="file_processing_failed",
                message=f"Gemini file processing failed with state: {state}",
                retriable=False,
            )
        time.sleep(2)
    raise ServiceError(
        provider="gemini",
        code="timeout",
        message="Timed out waiting for Gemini file processing.",
        retriable=True,
    )


def generate_text_from_pdf(pdf_path: str, prompt: str | None = None) -> str:
    path = Path(pdf_path)
    if not path.exists():
        raise ServiceError(
            provider="gemini",
            code="input_file_missing",
            message=f"PDF not found: {pdf_path}",
            retriable=False,
        )

    try:
        client = genai.Client(api_key=_get_api_key())
        uploaded = client.files.upload(file=str(path))
        _wait_for_file_active(client, uploaded.name)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[uploaded, prompt or RECAP_EXTRACTION_PROMPT],
        )

        text = getattr(response, "text", None)
        if not text:
            raise ServiceError(
                provider="gemini",
                code="empty_response",
                message="Gemini returned an empty response.",
                retriable=False,
            )
        return text
    except ServiceError:
        raise
    except Exception as exc:
        raise _classify_gemini_error(exc) from exc
