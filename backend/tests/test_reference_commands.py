"""Eski referansların kuyruğa alınması ve geliştirme seti ölçümü."""

from contextlib import nullcontext
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image
from redis.exceptions import RedisError

from app import degerlendir_referans as evaluation
from app import referans_kutulari as backfill
from app.config import get_settings
from app.models import EMBED_DIM, Item, ItemReference
from app.spatial import Box
from app.worker.vision import Detection


@pytest.fixture
def queue(db_session, monkeypatch):
    db_session.add(Item(name="Termos", detector_prompt="thermos", references=[
        ItemReference(id=8, image_path="a.jpg", embedding=[1.0] * EMBED_DIM),
        ItemReference(id=2, image_path="b.jpg", bbox=None),
        ItemReference(id=5, image_path="c.jpg", bbox=[0, 0, 100, 100]),
    ]))
    db_session.commit()
    monkeypatch.setattr(backfill, "SessionLocal", lambda: nullcontext(db_session))
    enqueue = Mock()
    monkeypatch.setattr(backfill, "enqueue_references", enqueue)
    return enqueue


def test_only_null_boxes_and_dry_run(queue, db_session, capsys):
    backfill.main(["--dry-run"])
    assert "Kutusu boş referans sayısı 2" in capsys.readouterr().out
    queue.assert_not_called()
    backfill.main([])
    queue.assert_called_once_with([2, 8])
    assert "2 referans eklendi" in capsys.readouterr().out
    assert db_session.get(ItemReference, 8).embedding[0] == 1
    assert not db_session.dirty

    for ref_id in (2, 8):
        db_session.get(ItemReference, ref_id).bbox = [0, 0, 10, 10]
    db_session.commit()
    backfill.main([])
    assert "Kutusu boş referans sayısı 0" in capsys.readouterr().out
    assert queue.call_count == 1


@pytest.mark.parametrize("error", [RedisError, OSError])
def test_queue_error_counts_remaining(queue, error):
    queue.side_effect = error("bağlantı kesildi")
    with pytest.raises(SystemExit, match="0 referans eklendi, 2 kaldı"):
        backfill.main([])
    queue.assert_called_once_with([2, 8])


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    folder = tmp_path / "termos"
    for name in ("referans", "pozitif", "negatif_zor"):
        directory = folder / name
        directory.mkdir(parents=True)
        for number in range(2):
            Image.new("RGB", (200, 100)).save(directory / f"{number}.png")
    s = get_settings()
    s.vlm_provider = "openai_compat"
    s.vlm_reference_search_enabled = True
    detector = Mock()
    detector.detect.return_value = [Detection("thermos", Box(40, 20, 90, 80), 0.9)]
    monkeypatch.setattr(evaluation, "local_detector", Mock(return_value=nullcontext(detector)))
    return folder


@pytest.mark.parametrize("marker", ["..", ".", "referans", "pozitif", "negatif_zor"])
def test_holdout_rejected_before_read_or_model(dataset, marker, monkeypatch):
    (dataset / marker / "_DOKUNMA.txt").touch()
    monkeypatch.setattr(evaluation, "open_media_image", Mock())
    with pytest.raises(ValueError, match="_DOKUNMA.txt"):
        evaluation.evaluate_reference(dataset, ["bottle"])
    evaluation.open_media_image.assert_not_called()
    evaluation.local_detector.assert_not_called()


@pytest.mark.parametrize("provider, enabled", [("ollama", True), ("openai_compat", False)])
def test_measurement_requires_cloud_opt_in(dataset, provider, enabled):
    get_settings().vlm_provider = provider
    get_settings().vlm_reference_search_enabled = enabled
    with pytest.raises(ValueError, match="VLM_REFERENCE_SEARCH_ENABLED"):
        evaluation.evaluate_reference(dataset, ["thermos"])
    evaluation.local_detector.assert_not_called()


def test_measurement_uses_scan_search_and_total_limit(dataset, monkeypatch, capsys):
    files = set(dataset.rglob("*"))
    search = Mock(wraps=evaluation.find_reference)
    monkeypatch.setattr(evaluation, "find_reference", search)
    hit = '{"found":true,"confidence":86,"box":[100,100,400,800]}'
    same = '{"same":true}'
    replies = ["bozuk", hit, same, hit, same, '{"found":false}']
    post = Mock(side_effect=[
        httpx.Response(
            200, request=httpx.Request("POST", "https://example.org"),
            json={"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 20, "completion_tokens": 3}},
        ) for text in replies
    ])
    monkeypatch.setattr(httpx, "post", post)
    evaluation.main([str(dataset), "--prompts", "Thermos, bottle", "--limit", "3"])
    output = capsys.readouterr().out
    assert "Doğru 1, kaçan 1, yanlış 1, doğru ret 0" in output
    assert "girdi 120, çıktı 18, toplam 138" in output
    assert post.call_count == 6 and search.call_count == 3
    for request in search.call_args_list:
        photo, name, refs = request.args
        assert photo.size == (200, 100) and name == "thermos"
        assert [r.size for r in refs] == [(50, 60), (50, 60)]
    assert set(dataset.rglob("*")) == files


def test_missing_token_data_reported(dataset, monkeypatch, capsys):
    post = Mock(return_value=httpx.Response(
        200, request=httpx.Request("POST", "https://example.org"),
        json={"choices": [{"message": {"content": '{"found":false}'}}], "usage": {"total_tokens": 7}},
    ))
    monkeypatch.setattr(httpx, "post", post)
    evaluation.evaluate_reference(dataset, ["thermos"], limit=1)
    output = capsys.readouterr().out
    assert "toplam 7" in output and "1 yanıtta tüm token sayılarını bildirmedi" in output


def test_unanswered_photos_do_not_count_as_correct_rejections_or_misses(dataset, monkeypatch, capsys):
    monkeypatch.setattr(httpx, "post", Mock(side_effect=httpx.ReadTimeout("gizli")))
    evaluation.evaluate_reference(dataset, ["thermos"], limit=2)
    output = capsys.readouterr().out
    assert "Doğru 0, kaçan 0, yanlış 0, doğru ret 0" in output
    assert "Ölçülemeyen 2 fotoğraf" in output and "gizli" not in output
