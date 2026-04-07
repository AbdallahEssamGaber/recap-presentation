import os
import time

import requests

from webtool.services.errors import ServiceError

GAMMA_CREATE_URL = "https://public-api.gamma.app/v1.0/generations"


def _headers() -> dict:
    api_key = os.getenv("GAMMA_API_KEY")
    if not api_key:
        raise ServiceError(
            provider="gamma",
            code="missing_api_key",
            message="Missing GAMMA_API_KEY environment variable.",
        )
    return {
        "accept": "application/json",
        "Content-Type": "application/json",
        "X-API-KEY": api_key,
    }


def _classify_gamma_http_error(exc: requests.HTTPError) -> ServiceError:
    response = exc.response
    status = response.status_code if response is not None else None
    body = ""
    if response is not None:
        try:
            body = response.text
        except Exception:
            body = ""

    body_upper = body.upper()

    if status in (429, 402) or "QUOTA" in body_upper or "CREDIT" in body_upper:
        return ServiceError(
            provider="gamma",
            code="quota_exhausted",
            message="Gamma quota/credits appear to be exhausted.",
            quota_exhausted=True,
            retriable=False,
            status_code=status,
            raw_error=body or str(exc),
        )

    if status in (401, 403):
        return ServiceError(
            provider="gamma",
            code="auth_error",
            message="Gamma authentication failed. Check API key and permissions.",
            retriable=False,
            status_code=status,
            raw_error=body or str(exc),
        )

    if status in (408, 500, 502, 503, 504):
        return ServiceError(
            provider="gamma",
            code="upstream_unavailable",
            message="Gamma service is temporarily unavailable.",
            retriable=True,
            status_code=status,
            raw_error=body or str(exc),
        )

    return ServiceError(
        provider="gamma",
        code="http_error",
        message="Gamma request failed.",
        retriable=False,
        status_code=status,
        raw_error=body or str(exc),
    )


def _classify_gamma_request_error(exc: Exception) -> ServiceError:
    text = str(exc)
    upper = text.upper()
    if "TIMEOUT" in upper:
        return ServiceError(
            provider="gamma",
            code="timeout",
            message="Gamma request timed out.",
            retriable=True,
            raw_error=text,
        )
    return ServiceError(
        provider="gamma",
        code="network_error",
        message="Network error while contacting Gamma.",
        retriable=True,
        raw_error=text,
    )


def create_generation(
    input_text: str,
    *,
    generation_format: str = "presentation",
    text_mode: str = "preserve",
    additional_instructions: str | None = None,
) -> str:
    payload = {
        "inputText": input_text,
        "textMode": text_mode,
        "exportAs": "pptx",
        "cardSplit": "auto",
        "format": generation_format,
        "textOptions": {
            "tone": "educational, clear",
            "audience": "K12 students",
            "language": "ar",
        },
        "imageOptions": {
            "source": "aiGenerated",
            "model": "recraft-v3",
            "style": "flat illustration, minimal, simple shapes, blue color palette, blue accents, educational, no text, no words, no labels, no captions, no typography, no letters, no numbers, purely visual",
        },
        "cardOptions": {
            "dimensions": "pageless",
            "headerFooter": {
                "topRight": {
                    "type": "image",
                    "source": "custom",
                    "src": "https://cdn.gamma.app/e5jmuxzktm92csj/3adcd00b69d24139a0a29e805ab17f96/original/digital-logo.webp",
                    "size": "md"
                },
                "topLeft": {
                    "type": "image",
                    "source": "custom",
                    "src": "https://cdn.gamma.app/e5jmuxzktm92csj/d29a00596570478582009a169ce777b9/original/iSchool-Logo-colors-1.png",
                    "size": "sm"
                },
            }
        },
        "additionalInstructions": additional_instructions
        or "STRICTLY PRESERVE the original text. Do NOT rewrite, summarize, or change content. Maintain all formatting, including lists, tables, and spacing. The output should be a faithful conversion of the input text into a pageless PDF format. Do NOT omit any content or add any new content.",
    }

    try:
        response = requests.post(GAMMA_CREATE_URL, json=payload, headers=_headers(), timeout=60)
        response.raise_for_status()
        data = response.json()
        generation_id = data.get("generationId")
        if not generation_id:
            raise ServiceError(
                provider="gamma",
                code="missing_generation_id",
                message="Gamma did not return generationId.",
                retriable=False,
                raw_error=str(data),
            )
        return generation_id
    except ServiceError:
        raise
    except requests.HTTPError as exc:
        raise _classify_gamma_http_error(exc) from exc
    except requests.RequestException as exc:
        raise _classify_gamma_request_error(exc) from exc


def _extract_result_url(data: dict) -> str | None:
    return (
        data.get("exportUrl")
        or data.get("gammaUrl")
        or data.get("file_url")
        or data.get("url")
        or data.get("link")
        or (data.get("result") or {}).get("file_url")
        or (data.get("result") or {}).get("url")
    )


def _extract_gamma_url(data: dict) -> str | None:
    return data.get("gammaUrl") or (data.get("result") or {}).get("gammaUrl")


def _extract_export_url(data: dict) -> str | None:
    return data.get("exportUrl") or (data.get("result") or {}).get("exportUrl")


def wait_for_completion(generation_id: str, timeout_seconds: int = 1800, poll_seconds: int = 0) -> dict:
    poll_url = f"https://public-api.gamma.app/v1.0/generations/{generation_id}"
    deadline = time.time() + timeout_seconds
    adaptive_schedule = (3, 3, 5, 5, 8, 12, 18, 24)
    poll_index = 0

    while time.time() < deadline:
        try:
            response = requests.get(poll_url, headers=_headers(), timeout=30)
            response.raise_for_status()
            data = response.json()
            status = str(data.get("status", "")).upper()
        except requests.HTTPError as exc:
            raise _classify_gamma_http_error(exc) from exc
        except requests.RequestException as exc:
            raise _classify_gamma_request_error(exc) from exc

        if status == "COMPLETED":
            export_url = _extract_export_url(data)
            gamma_url = _extract_gamma_url(data)
            result_url = _extract_result_url(data)
            if not (export_url or gamma_url or result_url):
                raise ServiceError(
                    provider="gamma",
                    code="missing_result_url",
                    message="Gamma completed but no result URL was found.",
                    retriable=False,
                    raw_error=str(data),
                )
            return {
                "gamma_url": gamma_url,
                "export_url": export_url,
                "result_url": result_url,
            }

        if status == "ERROR":
            detail = str(data)
            upper = detail.upper()
            quota = "QUOTA" in upper or "CREDIT" in upper
            raise ServiceError(
                provider="gamma",
                code="generation_failed",
                message="Gamma generation failed.",
                quota_exhausted=quota,
                retriable=not quota,
                raw_error=detail,
            )

        delay = poll_seconds if poll_seconds > 0 else adaptive_schedule[min(poll_index, len(adaptive_schedule) - 1)]
        poll_index += 1
        time.sleep(delay)

    raise ServiceError(
        provider="gamma",
        code="timeout",
        message="Timed out waiting for Gamma generation.",
        retriable=True,
    )
