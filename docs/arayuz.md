# Web arayüzü

Bu belge `AGENTS.md` ve `CLAUDE.md` içindeki kısa kuralların ayrıntısıdır. Kod değişince burayı da güncelle.

## Ekranlar ve ortak kurallar
- `web/index.html` arayüz kabuğudur. FastAPI yalnızca `/` yanıtına CSP ekler. `/assets` altında
  `web/assets/app.css` ve ES modüllerini doğru MIME türü, ETag ve `Cache-Control: no-cache` ile sunar.
  Görseller, statik dosyalar ve hata yanıtları dahil tüm yanıtlarda `Cross-Origin-Resource-Policy: same-origin` bulunur.
  Derleme, CDN ve satır içi betik veya stil yoktur. Sunucu metinlerini `textContent` ile yaz.
  Görseller için yalnızca `format.js` içindeki yerel adres denetiminden geçen yolları kullan.
- `app.js` hash yönlendirmesini, ekran başına AbortController ve sistem durumunu yönetir.
  Ekranlar `home.js`, `item.js`, `scans.js`, `scan.js`, `rooms.js` ve `room.js` dosyalarındadır.
  Ortak istek, form, hata ve silme davranışları `api.js`, `forms.js`, `dom.js` ve `format.js` içindedir.
  Eşya eklerken ortak istemli kayıtlı eşya varsa fotoğrafları ona ekleme veya yeni eşya seçimi zorunludur, hazır seçim yapma.
  `voice.js` ekran kapanırken mikrofonu bırakır. Gizlilik metni `/status` gelmeden sağlayıcı varsaymaz.
  Tara ekranında birden çok oda varsa her ziyarette yeniden seçim gerekir. Tek oda seçili gelir.
  Kurulum ve Tara ekranlarında `forms.js` içindeki 500 karakterlik not alanı ve gizlilik açıklaması yalnızca
  `/status` yanıtında `setup_note_enabled=true` olduğunda görünür. Tara boş notta doğrudan gözlem yükler.
  Dolu notta dosyayı `images` veya `video` alanıyla, `room_id` ve `note` ile `POST /room-drafts` ucuna gönderir.
  `#/odalar/kur/{taslak}` ekranında tarama seçili gelir. Hiç öneri yoksa da mevcut odayı taramaya izin ver.
  Kullanıcının notunu, eklenemeyen adları veya işlem hatasını liste üstünde göster. Notlu önerileri grubun
  başına al. Yeni kesit adreslerinde yalnızca `note-1` ile `note-24` arasındaki anahtarları da kabul et.
  Tarama geçmişi ve sonuç ekranı `retryable=true` olduğunda “Yeniden dene” düğmesini gösterir.
  `local_fallback=true` ise sonuç ekranı taramanın bu bilgisayardaki modelle yapıldığını söyler (`format.localScan`),
  geçmiş listesi “yerel model” veya “yerel 8B” yazar. Süren yerel taramada bulut gizlilik metni gösterilmez.
  `forms.largeModel` tuşu Tara ekranında ve kurulum onayında, yalnızca `large_model_available=true` iken görünür. Seçim
  `localStorage` içinde `visroom.large-model` anahtarıyla hatırlanır. Tuş gizliyken eski seçim gönderilmez. Tuş açıkken taramanın
  buluta ne gönderdiğini anlatan metin gizlenir (`cover`), çünkü o tarama buluta gitmez.
  `scans.js` içindeki ortak düğme `POST /observations/{id}/retry` sürerken kapalı kalır. Başarıda
  aynı taramanın takibi açılır. `file_missing` hatasında `api.js` dosyanın yeniden yüklenmesini ister.
  Durum şeridi 30 saniyede bir yenilenir. Medya boyutu sunucuda beş dakika saklanır.
  Sesli notta “Söylediğim oda” varsayılanı `room_id` göndermez. Yalnızca `room_mismatch` için söylenen odayı
  seçip yeniden gönderme düğmesi çıkar. `multiple_rooms` mesajı konum cümlesi alanında, bu alan yoksa form sonunda görünür.
- Yaşayan oda için `places.js` DOM kullanmadan son konumları gruplar. Raf katını `PlaceOut.shelf_level` verir.
  Kitaplığın bütün katlarında toplam 8'den fazla ayrı kitap varsa (`crowdedShelf`) her kat tek sıra ince, bağlantısız
  sırtla çizilir, sırtlar raf genişliğine göre daralır ve 60'tan sonra yeni sıraya geçer. Bağlantılar
  "Kitapların adları" listesindedir. `drawings.js` SVG çizimlerini, `scene.js` bağlantıları ve bulucu çerçeveyi üretir. Yeşil eşya,
  camgöbeği çapa anlamındadır. Hareket azaltma seçiminde çerçeve doğrudan hedefte görünür.
- `places.js` içindeki `surfaceKinds`, `kinds.SURFACE_KINDS` ile eş kalır. Zemin ince bir çizgi, duvar rafı ayaksız ve
  dirsekli bir tahta olarak çizilir. Oda ekranında tespit kelimesi yerine "Yerini görsel model belirler" yazar.
- Video seçilince not alanının altında “Videodaki konuşmamı kullan” kutusu görünür, dosya değişince kapanır. Tara ekranında
  kutu işaretliyse not boş olsa da taslak yolu kullanılır. Öneri ekranında cümleler “Duyduklarım” altında saniyesiyle listelenir.
