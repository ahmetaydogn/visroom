"""İsteğe bağlı OpenAI uyumlu metin ve görsel sohbet istemcisi."""

import logging
import time
import unicodedata
from dataclasses import dataclass

import httpx

from .config import Settings, get_settings

PROBE_TIMEOUT = 8.0
PROBE_PAUSE = 4.0  # sn: kısa kopmada hemen yerel modele geçilmesin
log = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Ölçüm boyunca sağlayıcının bildirdiği sayıları, yinelemeler dahil topla."""

    prompt: int = 0
    completion: int = 0
    total: int = 0
    missing: int = 0

    def add(self, usage: dict) -> None:
        def count(key: str) -> int | None:
            value = usage.get(key) if isinstance(usage, dict) else None
            return value if type(value) is int and value >= 0 else None

        prompt, completion, total = count("prompt_tokens"), count("completion_tokens"), count("total_tokens")
        self.prompt += prompt or 0
        self.completion += completion or 0
        if prompt is None or completion is None:
            self.missing += 1
        self.total += total if total is not None else (prompt or 0) + (completion or 0)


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
    usage: TokenUsage | None = None,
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
        data = response.json()
    except UnicodeError:
        # Kodlama hatasının repr çıktısı başlığın veya yanıtın tamamını içerebilir.
        raise ValueError("Bulut API isteğinde veya yanıtında geçersiz kodlama") from None
    except httpx.HTTPError as exc:
        # Örneğin geçersiz bir HTTP başlığı hata metninde aynen yer alabilir.
        if key and key in str(exc):
            raise httpx.HTTPError("Bulut API isteği başarısız oldu") from None
        raise

    if usage is not None:
        usage.add(data.get("usage", {}) if isinstance(data, dict) else {})
    try:
        text = extract_text_content(data["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError):
        text = None
    # Sağlayıcının geri yansıttığı anahtarı yanıta, kitap listesine veya başka bir isteğe taşıma.
    if text is None or not text.strip() or (key and key in text):
        raise ValueError("Bulut API boş veya beklenmeyen içerik döndürdü")
    return text


def vision_available(s: Settings) -> bool:
    """Ana görsel hizmet yanıt veriyor mu? Yalnızca sabit bir metin gönder, kullanıcı verisi gitmez.
    Kopan bağlantı, biten bakiye ve reddedilen anahtar aynı sonucu verir. İkinci deneme kısa kopmaları ayırır."""
    for attempt in range(2):
        if attempt:
            time.sleep(PROBE_PAUSE)
        try:
            chat_completion(
                [{"role": "user", "content": "Reply with exactly one word: ok"}], model=s.cloud_vlm_model,
                temperature=0, max_tokens=16, timeout=PROBE_TIMEOUT, settings=s,
            )
            return True
        except (httpx.HTTPError, OSError, KeyError, TypeError, ValueError) as exc:
            status = f", HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else ""
            log.warning("Bulut görsel hizmeti yanıt vermedi (%s%s)", type(exc).__name__, status)
    return False
