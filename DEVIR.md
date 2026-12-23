> [!WARNING]
> **ARŞİV / TARİHSEL DEVİR BELGESİ (17.12.2026)** — Bu dosya yalnızca ilk kurulum tarihçesidir, güncel kurallar için uygulamayın! Güncel mimari, 5 dokunulmamış test seti (`test1`, `test2`, `test_coklu_aci`, `test_odalar`, `test_kitaplik`) ve kurallar için `AGENTS.md` / `README.md` dosyalarını okuyun.

# Visroom: devir notu (17.12.2026)

Bu belge, projeyi devralan bir geliştiricinin ya da yapay zekâ ajanının (Antigravity, Claude Code vb.) **nereden
devam edeceğini** bilmesi için yazıldı. Önce bunu, sonra `CLAUDE.md` (kod haritası ve kurallar) ve `README.md`
(kurulum, yol haritası) dosyalarını oku.

---

## 1. Proje ne?

Bir odanın fotoğrafı yüklendiğinde, kullanıcı için önemli eşyaları tanıyıp konumlarını odadaki **sabit eşyalara**
(masa, sandalye, kitaplık, yatak, sehpa: "çapa") göre yorumlayan ve kaydeden yerel bir sistem. Örnek kayıt:
"termos, çalışma masasının üstünde, sandalyenin yanında, son görülme 14:00". Her eşya için **son görüldüğü yer**
ve **en sık görüldüğü yer** tutulur. Kullanıcı "Termosum nerede?" diye sorunca yerel bir LLM Türkçe cevap verir.

Kullanıcının istediği özellikler:
1. **Kişisel eşya kaydı:** "Bu benim termosum" diye referans fotoğraf yükleyip sonraki fotoğraflarda onu tanımak.
2. **Kitap yığını:** Sıralı liste (1. Karamazov Kardeşler, 2. Devlet, ...) ve hangi rafta, yığının neresinde olduğu.
3. **Soru-cevap:** "Termosum nerede?" → doğal Türkçe cevap, veritabanına dayanarak.
4. **Sonra:** sesle soru/kayıt (faster-whisper), video tarama (ffmpeg + ByteTrack), toplanan veriyle kendi modelini eğitmek, mobil.

## 2. Değişmez kısıtlar (kullanıcının kararları)

- **Her şey yerel.** Fotoğraf, ses ve video hiçbir bulut servisine gitmez. LLM ve VLM de yerel (Ollama).
- **Donanım:** RTX 4060 **Laptop**, 8 GB VRAM. Masaüstü uygulamaları zaten ~1.2 GB tutuyor. Modeller aynı anda
  değil **sırayla** yüklenir.
- Windows 11 + Docker Desktop (WSL2). Kullanıcı Python biliyor. Önce web, sonra mobil.
- **Kullanıcıyla çalışma şekli:** Türkçe konuş. Her adımı açıkla. Önemli kararlarda seçenekleri, artılarını ve
  eksilerini söyle, bir öneri yap ve **kullanıcı seçsin**. Kullanıcı öğrenmek istiyor; "yaptım bitti" yetmez.

## 3. Mimari

```
fotoğraf ─► FastAPI (api) ─► Redis kuyruğu (RQ) ─► GPU worker (tek, işleri sırayla yapar)
                                                    1. YOLOE-26s-seg (açık kelime tespit + maske), imgsz 1280
                                                    2. Depth Anything V2 Small (göreli derinlik / disparity)
                                                    3. DINOv2-small (benim eşyam eşleştirmesi, pgvector)  ← gerçekte DENENMEDİ
                                                    4. spatial.py: üstünde / altında / yanında / rafta / yığında
                                                    5. Belirsizse: Qwen3-VL 4B (Ollama) evet/hayır
                                                    ▼
                                          PostgreSQL + pgvector (sightings tablosu)
                                                    ▼
soru ─► textmatch (Türkçe ad eşleştirme) ─► whereabouts (son / en sık) ─► Qwen3 4B Instruct (Ollama) ─► cevap
```

Docker servisleri: `db` (pgvector/pg17), `redis`, `api` (uvicorn --reload), `worker` (rq, GPU), `ollama` (GPU).

| Model | Ne için | VRAM (yaklaşık) |
|---|---|---|
| `yoloe-26s-seg.pt` | Tespit + segmentasyon maskesi | ~0.3–1 GB |
| `depth-anything/Depth-Anything-V2-Small-hf` | Derinlik | ~0.5 GB |
| `facebook/dinov2-small` | Eşya gömmesi (384 boyut) | ~0.3 GB |
| `qwen3:4b-instruct-2507-q4_K_M` (Ollama) | Soru-cevap cümlesi | ~3.2 GB |
| `qwen3-vl:4b-instruct` (Ollama) | Belirsiz "üstünde mi?" | ~3.6 GB |

VRAM düzeni: worker VLM'e sormadan önce kendi modellerini boşaltır (`Vision.unload()`). Ollama
`OLLAMA_MAX_LOADED_MODELS=1` ile aynı anda tek model tutar, `OLLAMA_KEEP_ALIVE=2m` ile boşta modeli atar.

## 4. Çalıştırma (Windows, PowerShell)

```powershell
cd C:\Users\Ahmet\Desktop\visroom
docker compose up -d                      # Docker Desktop açık olmalı
docker compose ps                         # 5 servis "running"
docker compose logs -f worker             # her fotoğrafta tespitler ve VLM soruları
```

- Web arayüzü: http://localhost:8000 · API belgeleri: http://localhost:8000/docs
- `GET /observations/{id}/sightings`: bir fotoğrafta neyin nerede bulunduğu (hata ayıklama için).
- Betikler (`$env:PYTHONIOENCODING="utf-8"` ile):
  `backend\.venv\Scripts\python scripts\deneme.py data\ornek\oda1.webp` ·
  `backend\.venv\Scripts\python scripts\sor.py "Cüzdanım nerede?"`
- Birim testleri (GPU'suz, 37 test): `cd backend; .venv\Scripts\python -m pytest -q`
- **Doğruluk ölçümü** (DB'ye yazmaz, klasörde `beklenen.json` gerekir):
  `docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/test1 --vlm`

## 5. Şimdiye kadar yapılanlar (kronolojik)

**16.12.2026, kurulum ve ilk uçtan uca deneme** (commit `d7f2e41`):
- CUDA Toolkit kurulmadı, gerek yok: sürücü 595 + PyTorch'un kendi CUDA'sı yetiyor. Docker Desktop GPU'yu ek kurulum
  olmadan konteynerlere veriyor.
- Düzeltilen hatalar: db/redis hazır olmadan api'nin başlaması (healthcheck), YOLOE metin kodlayıcısının istediği
  `clip` paketi, UTC/İstanbul saat farkı ("bugün 14:00"), worker'ın imajdaki eski kodu çalıştırması
  (`PYTHONPATH=/srv`), ağırlıkların kalıcı volume'a inmesi.
- LLM: `qwen3:4b` sadece-düşünen sürüm çıktı (cevap 21–110 sn, düşünme metni sızıyordu) → `qwen3:4b-instruct-2507`
  (0.4–6 sn).
- Türkçe ad eşleştirme: tamlama eki ("masamın" ↔ "çalışma masası").
- **"Üstünde" kuralı yeniden yazıldı.** İlk kutu kuralı yukarıdan çekilmiş fotoğraflarda çalışmıyordu. Yeni kural
  maske + derinlik düzlemi + destek zinciri kullanıyor (bkz. bölüm 6).

**16.12.2026, farklı masalarla ölçüm** (commit `f9a267a`):
- Değerlendirme aracı `backend/app/degerlendir.py` yazıldı.
- 9 farklı masanın yakın çekiminde ilk ölçüm %35 çıktı; kural tek odaya aşırı uymuştu. Düzeltmeler:
  destek istemleri ayrı geçişte tespit ediliyor, masa parçaları (aynı düzlemdeyse) birleştiriliyor, eşanlamlı
  istemler eklendi, VLM yedeği eklendi.

**17.12.2026, dokunulmamış test seti** (commit edilmedi, sadece README satırı ve bu belge):
- Başka bir odadan 8 fotoğraf, **hiç ayar yapmadan** ölçüldü: 17'de 15. Etiketleri kullanıcı teyit etti.
- `embed_reference` artık eşanlamlı istemleri bölüyor (yarın ilk dokunulacak yerdi).

## 6. "Üstünde" nasıl bulunuyor (en çok emek giden kısım)

`backend/app/spatial.py`. Eşikler dosyanın başında. Her adım gerçek fotoğrafta ölçülerek seçildi:
1. **`surface_mask`:** Çapanın yüzeyi = maskenin, **üst %35'lik dilimine** uydurulan düzleme uyan pikselleri.
   Düzlem Depth Anything disparity'si üzerinde `d = a·x + b·y + c`; iğne deliği kamerada bir düzlemin ters derinliği
   pikselin afin fonksiyonudur. Üst dilim şart, çünkü YOLOE masa maskesine ayakları ve halıyı da katabiliyor
   (oda1'de halı tabladan büyüktü).
2. **`support_score`:** Eşyanın taban noktaları yüzeyin **dış bükey zarfında** mı ve taban derinliği düzleme uyuyor mu?
   Zarf içi oran düşükse ama düzlem uyumu çok iyiyse yine kabul (örtülü köşe).
3. **`support_chain` + `contact_score`:** Masada duranlar (klavye, kitap, şişe...; `support_prompts`) destek bölgesine
   eklenir. Eşya bu bölgeye kısa boşlukla değiyorsa ve aradaki **derinlik yolunda sıçrama yoksa** "üstünde" sayılır.
   Örnek: duvar dibindeki laptop, masa → klavye → laptop.
4. **`merge_parts`:** YOLOE geniş fotoğraflarda masayı 2-3 parça veriyor. Örtüşen ve **aynı düzlemdeki** parçalar
   birleştirilir; düzlem şartı, sehpayı masaya katmayı önlüyor.
5. **VLM yedeği** (`worker/vlm.py`): Geometri "üstünde" demediyse ve eşya masanın kutusuyla 2B'de örtüşüyorsa,
   kırmızı kutulu fotoğrafla Qwen3-VL'e evet/hayır sorulur. Geometri "üstünde" dediyse sorulmaz.

**Ölçülerek ELENEN fikirler** (tekrar denemeyin): temas şeridinin masa pikseli olması (dağınık masada çöküyor),
düzlemi bütün masaya uydurup uzak uca uzatmak (yatık açıda doğrusal değil), temas noktasında yerel düzlem
(dağınık yüzey düzlemsel değil), satır genişliğiyle ayakları kesmek (dağınıklık deliklerinde tetikleniyor),
piksellerin üst yarısına düzlem (büyük halı düzlemi çekiyor), "masa altı/üstü"nü disparity işaretiyle ayırmak
(işaret tutarsız).

## 7. Ölçüm düzeni ve sonuçlar

Fotoğraflar ve etiketler `data/` altında. **`.gitignore`'da, git'te yok**; aynı makinede duruyorlar.

| Set | Klasör | Kullanım | Sonuç |
|---|---|---|---|
| Kullanıcının odası, 4 foto | `data/ornek` | Ayar + regresyon | 13/13 |
| 9 farklı masa, yakın çekim | `data/masalar` | Ayar | Geometri %56 → +VLM **%84** (27/32) |
| **Başka oda, 8 foto** | **`data/test1`** | **SADECE ÖLÇÜM, AYAR YOK** | **15/17 (%88)** |

**Kural:** Bir değişiklikten sonra üç seti de ölç. `data/test1`'e bakarak eşik, kural ya da istem **ayarlama**;
o set gerçek başarıyı gösteren tek dürüst ölçüt. Örneklem hâlâ küçük (~20 foto).

`beklenen.json` biçimi: `{"foto.webp": {"laptop": "on", "backpack": "not_on"}, "_esyalar": {...}, "_istemler":
{"water bottle": "bottle, plastic bottle"}}`. Her eşya için en güvenli tespit değerlendirilir.

## 8. Bilinen sorunlar

- **Tespit, konumdan zayıf:**
  - Mikrofon (0/6) ve kulaklık kutusu hiçbir istemle bulunamıyor.
  - Yanlış eşya tespiti: test1/foto15'te olmayan bir "fare" 0.70 güvenle; masa2'de olmayan bir "cüzdan" 0.14 güvenle.
    Referans fotoğrafı olmayan bir eşya için pipeline o sınıfın en iyi tespitini alıyor.
  - Masa bazen hiç bulunamıyor: hutch'lı masa önden "shelf" görünüyor (test1/foto16). Bazen de yanlış bölge
    seçiliyor (masalar/masa6).
  - İstem kelimesi çok önemli: "water bottle" 3/6, "bottle" 6/6; "notebook" laptop ile karışıyor. Daha büyük YOLOE
    (26m/26l) daha iyi değil.
- **Konum:** Masanın arkasında kalan nesne (görünen alt kenarı masanın arka kenarı) 2B'de "masanın üstünde" gibi
  görünüyor (oda2 sandalye). Kadrajdan kesilmiş tabanlar ve yatık açıda düzlem varsayımı zayıf; VLM telafi ediyor.
- **Soğuk başlangıç:** Diskten ilk yüklemede LLM bir kez 98 sn, VLM bir kez 164 sn sürdü (WSL dosya önbelleği).
  VLM'e bir kez yeniden deneme eklendi.
- **Soru-cevap:** Küçük dilbilgisi kusurları ("Senin kulaklık"). İstem ayarıyla düzelir.
- **Hiç denenmeyenler:** DINOv2 "benim eşyam" eşleştirmesi (`item_references` tablosu boş), kitaplık / raf katı /
  yığın sırası gerçek fotoğrafta, "altında / yanında" doğruluğu (etiketler sadece on / not_on), ses, video.

## 9. Nereden devam edilecek (önerilen sıra, kullanıcıyla teyit edin)

1. **"Bu benim termosum" (referans fotoğraf + DINOv2).** Ana özellik #1 ve hiç denenmedi. Mevcut kod:
   `POST /items` (image ile) → `pipeline.embed_reference` (tespit + kırp + DINOv2 gömmesi) →
   `_process` içinde `matching.item_costs` + `assign_greedy`, eşik `MATCH_THRESHOLD=0.35` (kosinüs mesafesi,
   ayarlanmadı). Beklenen faydalar: kelimeyle bulunamayan eşyalar (mikrofon, kulaklık kutusu), yanlış eşya
   tespitlerinin elenmesi, iki benzer şişeyi ayırt etmek. Alternatif: YOLOE'nin görsel istem (visual prompt) desteği.
   Kullanıcıdan istenecek: eşyanın 1-2 yakın referans fotoğrafı + farklı yerlerde 5-8 fotoğraf + benzer bir eşya.
2. **Kitaplık, raf katı, kitap yığını** (özellik #2). `bookshelf` tespiti zayıf (0.21–0.44). Raf katı kutuyu eşit
   bölüyor, kitaplığın tamamı kadrajda değilse yanlış sayar. Yığın eşleşmesi şimdilik kitap sayısına göre;
   sonra sırt OCR'ı (PaddleOCR) ya da VLM.
3. Etiketli fotoğrafları 30-50'ye çıkarmak; dokunulmamış test setini büyütmek.
4. Sonra: ses (faster-whisper), video, mobil.

## 10. Açık kararlar (kullanıcıya sorun)

- Git: çalışma `gercek-foto-ayari` dalında; `main` sadece iskelet. Birleştirilsin mi? Uzak repo yok, push yapılmadı.
- Veritabanında sadece deneme kayıtları var ("yatak odası", "test masası", 31 gözlem). Gerçek kullanımdan önce sıfırlanabilir.
- Ollama'da kullanılmayan `qwen3:4b` (2.5 GB) silinebilir.

## 11. Ortam tuzakları (zaman kaybettirenler)

- Dockerfile'a `# syntax=docker/dockerfile:1` ekleme: derleme 50 dk askıda kaldı.
- `docker compose down -v` kullanma: veritabanıyla birlikte ~10 GB model önbelleğini de siler. `stop` kullan.
- Ağ yavaş ve kopabiliyor: büyük imaj çekimleri `unexpected EOF` ile düşebilir, tekrar dene.
- Git Bash'te: Türkçe `curl -d` bozuluyor (Python betiklerini kullan); `docker compose exec ... /data/...` için
  `MSYS_NO_PATHCONV=1` gerekir. PowerShell'de bu sorun yok.
- Worker kodu volume ile bağlı (`./backend/app` → `/srv/app`): Python değişikliği için yeniden derleme gerekmez,
  `docker compose restart worker` yeter. `pyproject.toml` değişirse `docker compose build`.
- `rq` her işi ayrı süreçte (fork) çalıştırır: modeller her fotoğrafta yeniden yüklenir (~8–12 sn/foto).
