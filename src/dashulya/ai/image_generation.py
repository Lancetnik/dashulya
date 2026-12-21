"""OpenAI Images provider policy for generated conversation images."""

import asyncio
import base64
import binascii
import logging
from typing import Any

import httpx2 as httpx

from dashulya.domain.images import GeneratedImage
from dashulya.observability import exception_fields

logger = logging.getLogger(__name__)

IMAGE_GENERATION_URL = "https://api.openai.com/v1/images/generations"
IMAGE_GENERATION_TIMEOUT_SECONDS = 120
# Telegram rejects photos above 10 MB; the cheapest profile stays far below this.
IMAGE_OUTPUT_MAX_BYTES = 10_000_000
# Cheapest supported profile: lowest quality, low planning complexity, one image,
# no partial images, and the minimum square area above the API's 655,360 px floor
# (816x816 = 665,856 px).
IMAGE_REQUEST_PARAMETERS: dict[str, object] = {
    "quality": "low",
    "complexity": "low",
    "size": "816x816",
    "n": 1,
}
# Generic OpenAI-compatible gateways may not support complexity or non-standard sizes.
COMPATIBLE_IMAGE_REQUEST_PARAMETERS: dict[str, object] = {
    "quality": "low",
    "size": "1024x1024",
    "n": 1,
}


class OpenAIImageGenerator:
    """Request one image per call without automatic retries."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        model: str,
        url: str = IMAGE_GENERATION_URL,
        parameters: dict[str, object] | None = None,
        timeout: float = IMAGE_GENERATION_TIMEOUT_SECONDS,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._url = url
        self._parameters = dict(
            IMAGE_REQUEST_PARAMETERS if parameters is None else parameters
        )
        self._timeout = timeout

    async def generate(self, prompt: str) -> GeneratedImage:
        payload = {"model": self._model, "prompt": prompt, **self._parameters}
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                )
        except TimeoutError:
            logger.warning("Image generation request timed out")
            error_message = "Image generation request timed out."
            raise RuntimeError(error_message) from None
        except httpx.HTTPError as error:
            logger.warning(
                "Image generation request failed", extra=exception_fields(error)
            )
            error_message = "Image generation request failed."
            raise RuntimeError(error_message) from None
        if response.status_code != 200:
            logger.warning(
                "Image generation rejected",
                extra={
                    "status_code": response.status_code,
                    "error_category": _error_category(response.status_code),
                },
            )
            error_message = f"Image generation failed with status {response.status_code}."
            raise RuntimeError(error_message)
        return _parse_response(response)


def _error_category(status: int) -> str:
    if status in {400, 422}:
        return "invalid_request"
    if status in {401, 403}:
        return "authentication_error"
    if status == 404:
        return "not_found"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "provider_error"
    return "unknown"


def _parse_response(response: httpx.Response) -> GeneratedImage:
    try:
        data: Any = response.json()
    except ValueError:
        data = None
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("data"), list)
        or not data["data"]
    ):
        error_message = "Image generation returned no image."
        raise RuntimeError(error_message)
    item = data["data"][0]
    encoded = item.get("b64_json") if isinstance(item, dict) else None
    if not isinstance(encoded, str) or not encoded:
        error_message = "Image generation returned no image."
        raise RuntimeError(error_message)
    try:
        image = base64.b64decode(encoded, validate=True)
    except binascii.Error, ValueError:
        error_message = "Image generation returned unreadable image data."
        raise RuntimeError(error_message) from None
    if not image or len(image) > IMAGE_OUTPUT_MAX_BYTES:
        error_message = "Image generation returned an unusable image."
        raise RuntimeError(error_message)
    usage = data.get("usage")
    output_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
    return GeneratedImage(
        image,
        "image/png",
        output_tokens=output_tokens
        if isinstance(output_tokens, int)
        and not isinstance(output_tokens, bool)
        and output_tokens >= 0
        else None,
    )
