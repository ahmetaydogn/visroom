# Web arayüzü

Bu belge `AGENTS.md` ve `CLAUDE.md` içindeki kısa kuralların ayrıntısıdır. Kod değişince burayı da güncelle.

## Ekranlar ve ortak kurallar
- `web/index.html` arayüz kabuğudur. FastAPI yalnızca `/` yanıtına CSP ekler. `/assets` altında
  `web/assets/app.css` ve ES modüllerini doğru MIME türü, ETag ve `Cache-Control: no-cache` ile sunar.
  Derleme, CDN ve satır içi betik veya stil yoktur. Sunucu metinlerini `textContent` ile yaz.
  Görseller için yalnızca `format.js` içindeki yerel adres denetiminden geçen yolları kullan.
- `app.js` hash yönlendirmesini, ekran başına AbortController ve sistem durumunu yönetir.
  Ekranlar `home.js`, `item.js`, `scans.js`, `scan.js`, `rooms.js` ve `room.js` dosyalarındadır.
  Ortak istek, form, hata ve silme davranışları `api.js`, `forms.js`, `dom.js` ve `format.js` içindedir.
  Eşya eklerken ortak istemli kayıtlı eşya varsa fotoğrafları ona ekleme veya yeni eşya seçimi zorunludur, hazır seçim yapma.
  `voice.js` ekran kapanırken mikrofonu bırakır. Gizlilik metni `/status` gelmeden sağlayıcı varsaymaz.
  Tara ekranında birden çok oda varsa her ziyarette yeniden seçim gerekir. Tek oda seçili gelir.
  Sesli notta “Söylediğim oda” varsayılanı `room_id` göndermez. Yalnızca `room_mismatch` için söylenen odayı
  seçip yeniden gönderme düğmesi çıkar. `multiple_rooms` mesajı konum cümlesi alanında, bu alan yoksa form sonunda görünür.
- Yaşayan oda için `places.js` DOM kullanmadan son konumları gruplar. Raf katını `PlaceOut.shelf_level` verir.
  Kitaplığın bütün katlarında toplam 8'den fazla ayrı kitap varsa (`crowdedShelf`) her kat tek sıra ince, bağlantısız
  sırtla çizilir, sırtlar raf genişliğine göre daralır ve 60'tan sonra yeni sıraya geçer. Bağlantılar
  "Kitapların adları" listesindedir. `drawings.js` SVG çizimlerini, `scene.js` bağlantıları ve bulucu çerçeveyi üretir. Yeşil eşya,
  camgöbeği çapa anlamındadır. Hareket azaltma seçiminde çerçeve doğrudan hedefte görünür.
