"""Yerel videodan net ve farklı kareler seç, aynı eşyanın konum oylarını birleştir."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..models import Sighting
from .vision import open_image

log = logging.getLogger("visroom.worker.video")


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


def extract_keyframes(
    video_path: str | Path, *, fps: float = 2.0, max_candidates: int = 60, max_frames: int = 10,
    min_diff: float = 0.08, min_sharpness_ratio: float = 0.35,
) -> list[Image.Image]:
    """FFmpeg'in geçici JPEG dosyalarından bağımsız, bellekteki RGB karelerini döndür."""
    if not Path(video_path).is_file():
        raise FileNotFoundError(video_path)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-i", str(video_path), "-vf", f"fps={fps}", "-frames:v",
             str(max_candidates), "-q:v", "2", str(tmp / "frame_%04d.jpg")],
            capture_output=True, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError("video kareleri çıkarılamadı")
        images = [open_image(path) for path in sorted(tmp.glob("frame_*.jpg"))]
        selected = select_keyframes(
            images, max_frames=max_frames, min_diff=min_diff, min_sharpness_ratio=min_sharpness_ratio,
        )
        return [images[i].copy() for i in selected]


def consolidate_video_sightings(per_frame: list[list[Sighting]]) -> list[Sighting]:
    """Her eşya için en çok oy alan tek konumu ve o konumun en güvenli kaydını seç."""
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

    located = []
    for item_id, locations in sorted(by_item.items()):
        groups = sorted(locations.values(), key=lambda group: (-len(group), -sum(s.confidence for s in group)))
        votes = len(groups[0])
        if len(groups) > 1 and votes == len(groups[1]):
            log.warning("Videoda eşya %s için çelişen konumlar eşit oy aldı (%d), kayıt atlandı", item_id, votes)
            continue
        best = max(groups[0], key=lambda sg: sg.confidence)
        best.detail = {**(best.detail or {}), "video_frames": votes, "video_total_frames": len(per_frame)}
        located.append(best)
    return located
