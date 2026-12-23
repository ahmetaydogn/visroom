"""İsteğe bağlı OpenAI uyumlu metin ve görsel sohbet istemcisi."""

import unicodedata

import httpx

from .config import Settings, get_settings


def ascii_header_value(value: str) -> str:
    """HTTP başlığına güvenle yazılabilen metin: "Visroom Görsel Hafıza" -> "Visroom Gorsel Hafiza".
    Satır sonu ve diğer kontrol karakterleri boşluğa döner, ASCII karşılığı olmayanlar atılır."""
    # "ı" harfinin ayrışımı yoktur. Diğer Türkçe harfler NFKD ile harf ve işarete ayrılır.
    text = unicodedata.normalize("NFKD", value.replace("ı", "i")).encode("ascii", "ignore").decode("ascii")
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def extract_text_content(content: object) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts = [
        part["text"] for part in content
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
    ]
    return "".join(parts) if parts else None


def chat_completion(
    messages: list[dict],
    *,
    model: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
    timeout: float = 120.0,
    settings: Settings | None = None,
) -> str:
    s = settings or get_settings()
    url = f"{s.cloud_api_base_url.rstrip('/')}/chat/completions"
    key = s.cloud_api_key.strip()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if referer := s.cloud_http_referer.strip():
        headers["HTTP-Referer"] = referer
    if title := ascii_header_value(s.cloud_app_title):
        headers["X-Title"] = title

    payload = {"model": model, "messages": messages, "stream": False}
    if s.cloud_reasoning_effort:
        payload["reasoning_effort"] = s.cloud_reasoning_effort
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        # Örneğin geçersiz bir HTTP başlığı hata metninde aynen yer alabilir.
        if key and key in str(exc):
            raise httpx.HTTPError("Bulut API isteği başarısız oldu") from None
        raise

    data = response.json()
    try:
        text = extract_text_content(data["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError):
        text = None
    if text is None or not text.strip():
        raise ValueError("Bulut API boş veya beklenmeyen içerik döndürdü")
    return text
