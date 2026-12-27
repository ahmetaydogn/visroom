const months = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"];
const day = date => Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 86400000;
const pad = n => String(n).padStart(2, "0");

export function time(value, now = new Date()) {
  const date = new Date(value);
  if (!value || isNaN(date)) return "Zaman bilinmiyor";
  const age = day(now) - day(date);
  const label = age === 0 ? "bugün" : age === 1 ? "dün" :
    `${date.getDate()} ${months[date.getMonth()]}${date.getFullYear() === now.getFullYear() ? "" : " " + date.getFullYear()}`;
  return `${label} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function ageLabel(value, now = new Date()) {
  const elapsed = now - new Date(value);
  if (!value || !Number.isFinite(elapsed)) return "Zaman bilinmiyor";
  return elapsed >= 7 * 86400000 ? `${Math.floor(elapsed / 86400000)} gün önce` : "";
}

export function bytes(value) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
  return `${value.toLocaleString("tr-TR", { maximumFractionDigits: 1 })} ${units[i]}`;
}

export function uploadLimits(status) {
  if (!status) return "Dosya sınırları bekleniyor.";
  const seconds = status.video_max_seconds;
  const duration = seconds > 0 ? " İlk " + seconds.toLocaleString("tr-TR") + " saniye işlenir." : "";
  return "Fotoğraf en fazla " + bytes(status.max_upload_bytes) + ", video en fazla " +
    bytes(status.video_max_upload_bytes) + ". Odayı yavaşça gez, mobilyalar bütün görünsün." + duration;
}

export function scanLabel(name) {
  if (!name) return "Yükle ve tara";
  const title = name[0].toLocaleUpperCase("tr") + name.slice(1);
  const parts = title.split(/\s+/);
  const last = parts.at(-1);
  const word = last.toLocaleLowerCase("tr");
  const vowel = word.match(/[aeıioöuü]/g)?.at(-1);
  const fallback = `Tara: ${title}`;
  if (!vowel || !/^[a-zçğıöşü]+$/.test(word) || last === last.toLocaleUpperCase("tr")) return fallback;
  const suffix = { a: "ı", ı: "ı", e: "i", i: "i", o: "u", u: "u", ö: "ü", ü: "ü" }[vowel];
  // "Odayı", "yatak odasını", "mutfağı". Yumuşaması kuşkulu adlarda ek üretme.
  if (word === "mutfak") return title.slice(0, -1) + "ğı tara";
  if (/[pçtk]$/.test(word)) return fallback;
  const possessive = parts.length > 1 && /[ıiuü]$/.test(word);
  const join = possessive ? "n" : /[aeıioöuü]$/.test(word) ? "y" : "";
  return `${title}${join}${suffix} tara`;
}

// "2. Dünya Savaşı" gibi adları koru. Yalnızca 1'den başlayan eksiksiz listeleri ayıkla.
export function parseStackTitles(text) {
  const lines = text.split("\n").map(s => s.trim()).filter(Boolean);
  const numbered = lines.map(s => /^(\d+)[.)]\s*(.*)$/.exec(s));
  const isList = lines.length >= 2 && numbered.every((m, i) => m && Number(m[1]) === i + 1);
  return isList ? numbered.map(m => m[2]).filter(Boolean) : lines;
}

export function deletionLines(counts) {
  const names = {
    anchors: "mobilya", observations: "gözlem", sightings: "konum kaydı",
    references: "referans fotoğrafı", stacks: "yığın üyeliği",
  };
  const lines = Object.entries(counts).filter(([, count]) => count > 0)
    .map(([key, count]) => `${count} ${names[key] ?? "bağlı kayıt"}`);
  if (counts.stacks) lines.push("Boş kalan yığınlar da silinir.");
  return lines;
}

export const sources = { manual: "Elle bildirim", voice: "Sesli not", photo: "Fotoğraf", video: "Video" };
export function scanTitle(source) {
  return { manual: "Elle bildirim", voice: "Sesli konum notu", photo: "Fotoğraf taraması", video: "Video taraması" }[source]
    ?? "Gözlem";
}

export function answerSummary({ answer, quick, facts, evidences }) {
  if (answer.startsWith("(LLM'e ulaşılamadı:") || (facts && (answer === facts || answer === facts.replace(/^- /gm, "")))) {
    return "Dil modeline ulaşılamadı, kayıtlardan yanıtlandı.";
  }
  // Hızlı ve ters sorgularda aynı konumu ve eşya listesini iki kez yazma.
  return evidences.length && (quick || answer.includes(" şu eşyalar görünüyor: ")) ? "" : answer;
}

export const relations = { on: "Üstünde", under: "Altında", next_to: "Yanında", near: "Yakınında", inside: "İçinde" };

export function imageAllowed(url) {
  return typeof url === "string" && (
    /^\/(?:items\/\d+\/references\/\d+\/image|sightings\/\d+\/evidence|observations\/\d+\/image)$/.test(url) ||
    /^\/room-drafts\/[a-f0-9]{32}\/(?:photos\/(?:[0-9]|[12][0-9]|3[0-3])|suggestions\/(?:[a-z]+-[1-3]|note-(?:[1-9]|1[0-9]|2[0-4]))\/image)$/.test(url));
}

export function visualProvider(status) {
  return status?.setup_check_enabled || status?.setup_note_enabled ? status.vlm_provider : scanProvider(status);
}

function scanProvider(status) {
  if (!status) return null;
  if (status.vlm_enabled === false && status.vlm_missing_items_enabled === false &&
      !status.vlm_reference_search_enabled) return "off";
  return status.vlm_provider;
}

export function localScan(obs, running) {
  if (!(obs.large_local_model || obs.local_fallback) || !(running || obs.status === "done")) return "";
  if (obs.large_local_model) {
    return running ? "Tarama bu bilgisayardaki güçlü modelle (8B) sürüyor, birkaç dakika uzayabilir."
      : "Bu tarama bu bilgisayardaki güçlü modelle (8B) yapıldı.";
  }
  return "Bulut hizmetine ulaşılamadı. " + (running
    ? "Tarama bu bilgisayardaki modelle sürüyor, birkaç dakika uzayabilir."
    : "Bu tarama bu bilgisayardaki modelle yapıldı, bazı eşyalar eksik kalmış olabilir.");
}

export function privacy(status, scan = false) {
  const provider = scan ? scanProvider(status) : status?.llm_provider;
  if (provider === "ollama" || provider === "off") {
    return scan ? "Görüntüler bu bilgisayarda taranır." : "Soruların bu bilgisayarda yanıtlanır.";
  }
  if (provider !== "openai_compat") return "Modelin nerede çalıştığı henüz bilinmiyor.";
  if (!scan) return "Gerekirse soru metnin ve konum bilgileri buluta gönderilir. Ses kaydın burada kalır.";
  const parts = [];
  if (status.vlm_enabled) {
    parts.push(status.item_vlm_enabled ? "işaretli fotoğraf veya video karesi" : "işaretli fotoğraf, video karesi veya kitap sırtı kırpımı");
  }
  if (status.vlm_missing_items_enabled) parts.push("eksik eşya araması için küçültülmüş tam görüntü ile eşya ve mobilya istemleri");
  if (status.vlm_reference_search_enabled) {
    parts.push("kişisel eşya araması için referans fotoğraflarından kesitler, küçültülmüş tam görüntü, aday kesiti ve eşya türü");
  }
  const note = status.vlm_reference_search_enabled
    ? " Eşya referansta bulunamazsa kesit fotoğrafın tamamını kapsar." : "";
  if (status.item_vlm_enabled) {
    const main = [status.surface_check_enabled && "eşyanın yerde veya duvar rafında olup olmadığını sormak için işaretli fotoğraf veya video karesi",
      status.vlm_enabled && "kitap sırtı kırpımları, okunan metinler",
      status.vlm_reference_search_enabled && "bulunan eşyanın onayı için aday ve referans kesitleri"].filter(Boolean).join(", ");
    return `Eşya soruları ayrı bir bulut hizmetine gider. Gerektiğinde ${parts.join(" ve ")} gönderilir.${note} ${main ? `Ana hizmete ${main} ve yedek sorular gider.` : "Yedek sorular ana hizmete gider."} Video dosyan bu bilgisayarda kalır.`;
  }
  const spines = status.vlm_enabled ? " Okunan kitap sırtı metinleri de listeyi temizlemek için buluta gönderilir." : "";
  return `Gerektiğinde buluta ${parts.join(" ve ")} gönderilir.${spines}${note} Video dosyan bu bilgisayarda kalır.`;
}

export function scanError(message = "") {
  if (/kuyruğuna ulaşılamadı/.test(message)) return "İş kuyruğuna ulaşılamadı. Biraz sonra yeniden dene.";
  if (/zaman aşımı|Timeout/i.test(message)) return "Tarama zaman aşımına uğradı. Daha kısa bir kayıt dene.";
  if (/video kareleri|okunabilir kare/i.test(message)) return "Videodaki kareler okunamadı. Başka bir video dene.";
  if (/kaydedilemedi/i.test(message)) return "Gözlem kaydedilemedi. Taramayı yeniden başlat.";
  if (/FileNotFoundError/i.test(message)) return "Tarama için gereken dosya bulunamadı.";
  if (/GPU kilidi|GpuBusyError/i.test(message)) return "Grafik işlemcisi meşguldü. Taramayı yeniden başlat.";
  if (/memory|bellek/i.test(message)) return "Tarama için yeterli bellek yok.";
  if (/görsel|görüntü|fotoğraf|image/i.test(message)) return "Görüntü işlenemedi. Başka bir fotoğraf dene.";
  return "Tarama tamamlanamadı. Dosyayı ve işleyici durumunu kontrol et.";
}
