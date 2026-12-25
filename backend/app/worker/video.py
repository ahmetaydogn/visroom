"""Yerel videodan net ve farklı kareler seç, aynı eşyanın konum oylarını birleştir."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ..config import Settings
from ..media import frames_file
from ..models import Relation, Sighting
from ..spatial import SAME_OBJECT_IOU, Box, box_iou
from .vision import JobTimeoutException, open_image

log = logging.getLogger("visroom.worker.video")

FFMPEG_TIMEOUT = 120  # sn: takılan bir çözücü tek worker'ı iş süresi dolana kadar bekletmesin
FFPROBE_TIMEOUT = 10
THUMBNAIL_SIDE = 320  # sharpness_score'un çalışma boyutu: küçük kopyada netlik puanı değişmez


def stderr_summary(source: subprocess.CompletedProcess | subprocess.TimeoutExpired, limit: int = 500) -> str:
    """FFmpeg çıktısının sonundaki asıl hata satırlarını günlük için kısalt."""
    stderr = getattr(source, "stderr", None) or b""
    lines = [line.strip() for line in stderr.decode("utf-8", errors="replace").splitlines()]
    return " | ".join([line for line in lines if line][-5:])[-limit:] or "ayrıntı yok"


def read_creation_time(video_path: str | Path) -> datetime | None:
    """Videonun çekim zamanı, saat dilimsiz UTC. Üst veri veya ffprobe yoksa None."""
    if not Path(video_path).is_file():
        return None
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time:stream_tags=creation_time",
             "-of", "json", str(video_path)],
            capture_output=True, check=False, timeout=FFPROBE_TIMEOUT,
        )
        data = json.loads(result.stdout or b"{}")
        sections = [data.get("format") or {}, *(data.get("streams") or [])]
        raw = next((t for s in sections if (t := (s.get("tags") or {}).get("creation_time"))), None)
        if raw is None:
            return None
        value = datetime.fromisoformat(raw)
        return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        log.info("Videonun çekim zamanı okunamadı (%s)", type(exc).__name__)
        return None


def sharpness_score(image: Image.Image) -> float:
    """Küçültülmüş gri görüntüde Laplasyen varyansı ile netliği ölç."""
    gray = image.convert("L")
    if max(gray.size) > 320:
        gray.thumbnail((320, 320))
    g = np.asarray(gray, dtype=np.float32)
    h, w = g.shape
    if h < 3 or w < 3:
        return 0.0
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(np.var(lap))


def frame_signature(image: Image.Image, size: int = 32) -> np.ndarray:
    return np.asarray(image.convert("L").resize((size, size)), dtype=np.float32) / 255.0


def frame_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def select_keyframes(
    images: list[Image.Image], *, max_frames: int = 10, min_diff: float = 0.08, min_sharpness_ratio: float = 0.35,
) -> list[int]:
    """Önce en net kareyi seç, benzerlerini ele ve kalanları çekim sırasıyla döndür."""
    if not images or max_frames <= 0:
        return []
    scores = [sharpness_score(image) for image in images]
    signatures = [frame_signature(image) for image in images]
    # Aşırı ayrıntılı tek bir kare diğer net sahnelerin elenmesine yol açmasın.
    ref_peak = float(np.percentile(scores, 90)) if len(scores) >= 5 else max(scores)
    if ref_peak <= 0:
        ref_peak = max(scores)
    cutoff = min(ref_peak, ref_peak * min_sharpness_ratio) if ref_peak > 0 else 0.0
    candidates = [i for i, score in enumerate(scores) if score >= cutoff]
    selected: list[int] = []
    for i in sorted(candidates, key=lambda i: (-scores[i], i)):
        if all(frame_distance(signatures[i], signatures[j]) >= min_diff for j in selected):
            selected.append(i)
            if len(selected) == max_frames:
                break
    return sorted(selected)


def keyframe_options(settings: Settings, *, limit: int | None = None) -> dict[str, float | int]:
    """Tarama ve kurulum aynı adayları puanlar. Kurulum yalnızca seçim sayısını sınırlayabilir."""
    count = settings.video_max_frames
    return {
        "fps": settings.video_sample_fps, "max_candidates": settings.video_max_candidates,
        "max_frames": count if limit is None else min(count, limit),
        "min_diff": settings.video_min_frame_diff, "min_sharpness_ratio": settings.video_min_sharpness_ratio,
    }


def extract_keyframes(
    video_path: str | Path, *, fps: float = 2.0, max_candidates: int = 60, max_frames: int = 10,
    min_diff: float = 0.08, min_sharpness_ratio: float = 0.35, stream: bool = False, paths: list[Path] | None = None,
) -> list[Image.Image] | Iterator[Image.Image]:
    """Taramaya tüm RGB kareleri, kurulum için stream=True ile birer tam boy kare ver.
    Adaylar `sample_frames` ile önceden çıkarıldıysa `paths` olarak verilir, video yeniden çözülmez."""
    samples = sample_frames(video_path, (fps, max_candidates)) if paths is None else nullcontext([paths])
    frames = _iter_keyframes(samples, fps, max_frames, min_diff, min_sharpness_ratio)
    return frames if stream else list(frames)


def _iter_keyframes(
    samples: AbstractContextManager[list[list[Path]]], fps: float, max_frames: int, min_diff: float,
    min_sharpness_ratio: float,
) -> Iterator[Image.Image]:
    """Adayları küçük kopyalarla puanla. Yalnızca seçilenleri istendikçe tam boy aç."""
    with samples as (paths,):
        selected = select_keyframes(
            [_thumbnail(path) for path in paths],
            max_frames=max_frames, min_diff=min_diff, min_sharpness_ratio=min_sharpness_ratio,
        )
        for i in selected:
            frame = open_image(paths[i])
            frame.info["video_time"] = i / fps  # Seçilenler arasındaki sıra, aday sırasından farklıdır.
            frame.info["video_frame"] = paths[i]
            yield frame


def save_keyframes(target: Path, frames: list[bytes], options: dict[str, float | int]) -> None:
    """Seçilen karelerin özgün JPEG baytlarını, onları seçen ayarlarla birlikte sakla."""
    with ZipFile(target, "x") as archive:
        archive.writestr("options.json", json.dumps(options))
        for i, data in enumerate(frames):
            archive.writestr(f"{i:03}.jpg", data)


def take_keyframes(video_path: str | Path, options: dict[str, float | int]) -> list[Image.Image] | None:
    """Kurulumda seçilen kareleri bir kez kullan ve sil. Ayarlar değiştiyse veya dosya okunamıyorsa None döner,
    çağıran videoyu yeniden çözer."""
    path = frames_file(Path(video_path))
    try:
        with ZipFile(path) as archive:
            if json.loads(archive.read("options.json")) != options:
                return None
            names = sorted(name for name in archive.namelist() if name.endswith(".jpg"))
            return [open_image(BytesIO(archive.read(name))) for name in names] or None
    except FileNotFoundError:
        return None
    except JobTimeoutException:
        raise
    except Exception as exc:  # Bozuk dosya taramayı düşürmesin, özgün video duruyor.
        log.warning("Saklanan video kareleri okunamadı (%s)", type(exc).__name__)
        return None
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.warning("Saklanan video kareleri silinemedi", exc_info=True)


@contextmanager
def sample_frames(video_path: str | Path, *rates: tuple[float, int]) -> Iterator[list[list[Path]]]:
    """Videoyu bir kez çöz, istenen her (saniyedeki kare, en çok kare) çifti için ayrı JPEG listesi ver.
    Geçici dosyaları yalnızca kareleri kullanan işlem boyunca tut."""
    if not Path(video_path).is_file():
        raise FileNotFoundError(video_path)
    with tempfile.TemporaryDirectory() as directory:
        folders, outputs = [], []
        for i, (fps, count) in enumerate(rates):
            folder = Path(directory, str(i))
            folder.mkdir()
            folders.append(folder)
            outputs += ["-vf", f"fps={fps}", "-frames:v", str(count), "-q:v", "2", str(folder / "frame_%04d.jpg")]
        try:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-i", str(video_path), *outputs],
                capture_output=True, check=False, timeout=FFMPEG_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            log.warning("FFmpeg %d sn içinde bitmedi: %s", FFMPEG_TIMEOUT, stderr_summary(exc))
            raise RuntimeError("video kareleri zaman aşımı nedeniyle çıkarılamadı") from None
        samples = [sorted(folder.glob("frame_*.jpg")) for folder in folders]
        if result.returncode != 0 or not all(samples):
            log.warning("FFmpeg kare üretemedi (kod %s): %s", result.returncode, stderr_summary(result))
        if result.returncode != 0:
            raise RuntimeError("video kareleri çıkarılamadı")
        yield samples


def _thumbnail(path: Path) -> Image.Image:
    """Puanlama için küçük gri kopya. Tam boy görüntü ve dosyası hemen bırakılır."""
    with Image.open(path) as image:
        gray = image.convert("L")
    gray.thumbnail((THUMBNAIL_SIDE, THUMBNAIL_SIDE))
    return gray


def _location_votes(per_frame: list[list[Sighting]]) -> dict[int, dict[tuple, list[Sighting]]]:
    """Eşya -> (çapa, ilişki, raf katı, yığın sırası, yığın boyu) -> o konumu gören kayıtlar."""
    by_item: dict[int, dict[tuple, list[Sighting]]] = defaultdict(lambda: defaultdict(list))
    for sightings in per_frame:
        for sg in sightings:
            if sg.relation is None:
                continue
            detail = sg.detail or {}
            location = (
                sg.anchor_id, sg.relation, detail.get("shelf_level"),
                detail.get("stack_position"), detail.get("stack_size"),
            )
            by_item[sg.item_id][location].append(sg)
    return by_item


def _winning_votes(locations: dict[tuple, list[Sighting]]) -> tuple[list[Sighting], set[str]] | None:
    """En çok oy alan kayıtlar ve aralarında çelişen ayrıntı alanları. Çapa veya ilişki berabereyse None.
    Aynı kitaplıkta yalnızca raf katı (veya yığın sırası) berabereyse çapa bellidir, çelişen ayrıntı yazılmaz."""
    top = max(len(group) for group in locations.values())
    tied = {key: group for key, group in locations.items() if len(group) == top}
    if len(tied) == 1:
        return next(iter(tied.values())), set()
    places = {key[:2] for key in tied}
    if len(places) > 1 or next(iter(places))[1] != Relation.inside:
        return None
    dropped = set()
    if len({key[2] for key in tied}) > 1:
        dropped.add("shelf_level")
    if len({key[3:] for key in tied}) > 1:
        dropped.update(("stack_position", "stack_size"))
    return [sg for group in tied.values() for sg in group], dropped


def confirmed_items(per_frame: list[list[Sighting]]) -> set[int]:
    """Kare oylamasında "üstünde" veya "içinde" ile kazanan eşyalar. Zayıf "altında" ve "yanında" kararları ile
    berabere kalan konumlar kesinleşmiş sayılmaz. Kayıtları değiştirmez."""
    confirmed = set()
    for item_id, locations in _location_votes(per_frame).items():
        winner = _winning_votes(locations)
        if winner is not None and winner[0][0].relation in (Relation.on, Relation.inside):
            confirmed.add(item_id)
    return confirmed


def consolidate_video_sightings(per_frame: list[list[Sighting]]) -> list[Sighting]:
    """Her eşya için en çok oy alan tek konumu ve o konumun en güvenli kaydını seç."""
    located = []
    for item_id, locations in sorted(_location_votes(per_frame).items()):
        winner = _winning_votes(locations)
        if winner is None:
            votes = max(len(group) for group in locations.values())
            log.warning("Videoda eşya %s için çelişen konumlar eşit oy aldı (%d), kayıt atlandı", item_id, votes)
            continue
        supporters, dropped = winner
        best = max(supporters, key=lambda sg: sg.confidence)
        detail = {key: value for key, value in (best.detail or {}).items() if key not in dropped}
        best.detail = {**detail, "video_frames": len(supporters), "video_total_frames": len(per_frame)}
        located.append(best)
    return located


def video_twins(
    located: list[Sighting], per_frame: list[list[Sighting]], prompts: dict[int, set[str]], book_ids: set[int],
) -> dict[int, int]:
    """Oylamadan sonra elenecek kimlikleri, tutulacak ikizleriyle eşle. Kayıtları değiştirme."""
    candidates = [
        sg for sg in located if sg.item_id not in book_ids and sg.bbox and sg.anchor_id is not None
        and prompts.get(sg.item_id)
    ]
    if len(candidates) < 2:
        return {}

    # Konumu belirsiz bir kare bile iki farklı nesnenin birlikte görüldüğünü kanıtlayabilir.
    boxes = [{sg.item_id: Box(*sg.bbox) for sg in frame if sg.bbox} for frame in per_frame]
    kept: list[Sighting] = []
    dropped = {}
    # A ile B, B ile C ortak istemli olsa da A ile C bağımsız olabilir.
    # Yalnızca daha güçlü ve gerçekten tutulmuş bir kayıt başka birini eleyebilir.
    for sg in sorted(candidates, key=lambda s: (-s.detail["video_frames"], -s.confidence, s.item_id)):
        for other in kept:
            if sg.anchor_id != other.anchor_id or sg.relation != other.relation:
                continue
            a, b = sg.item_id, other.item_id
            if prompts[a].isdisjoint(prompts[b]):
                continue
            if any(a in frame and b in frame and box_iou(frame[a], frame[b]) < SAME_OBJECT_IOU for frame in boxes):
                continue
            dropped[a] = b
            break
        else:
            kept.append(sg)
    return dropped
