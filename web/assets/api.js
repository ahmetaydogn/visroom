import { bytes } from "./format.js";

export class Feedback extends Error {
  constructor(message, field) {
    super(message);
    this.fields = field ? { [field]: message } : {};
  }
}

function responseError(status, detail) {
  const errors = {
    400: "Gönderdiğin bilgileri kontrol et.", 403: "Bu isteğe izin verilmedi.",
    404: "Kayıt bulunamadı. Sayfayı yenile.", 409: "Kayıtlar değişti. Yeniden dene.",
    413: "Dosya yükleme sınırını aşıyor.", 422: "Girdiğin bilgileri kontrol et.",
    503: "İş kuyruğuna ulaşılamıyor. Biraz sonra yeniden dene.",
    504: "İşlem zaman aşımına uğradı. Yeniden dene.",
  };
  if (status === 409 && detail?.code === "scan_active") {
    return new Feedback("Tarama sürerken bu kaydı silemezsin. Tarama bitince yeniden dene.");
  }
  if (status === 409 && detail?.code === "file_missing") {
    return new Feedback("Dosya artık yok. Fotoğrafı veya videoyu yeniden yükle.");
  }
  if (status === 409 && detail?.code === "not_retryable") {
    return new Feedback("Bu tarama şu anda yeniden denenemez. Durumu yenile.");
  }
  if (status === 422 && detail?.code === "multiple_rooms") {
    return new Feedback(detail.message, "text");
  }
  if (status === 422 && detail?.code === "room_required") {
    return new Feedback(detail.message, detail.field);
  }
  if ([409, 422].includes(status) && detail?.field && detail.message) {
    return new Feedback(detail.message, detail.field);
  }
  if (status === 422 && detail?.code === "room_mismatch") {
    const error = new Feedback(detail.message, "room_id");
    error.retryRoom = detail.spoken_room_id;
    return error;
  }
  if (typeof detail === "string") {
    const messages = [
      ["Fotoğraf okunamadı", "Fotoğraf okunamadı. Başka bir dosya seç.", "images"],
      ["Oda kaydedilemedi", "Oda kaydedilemedi. Taslağı yeniden onaylayabilirsin."],
      ["bu adla", "Bu adla bir oda zaten var.", "name"],
      ["yığında", "Başlıkları kontrol et. Her kitabı yalnızca bir kez yaz.", "titles"],
      ["cümlede", "Konumu anlayamadım. Mobilya adını ve konumu birlikte söyle veya yaz.", "text"],
      ["çapa bu", "Seçtiğin odadan bir mobilya seç.", "anchor_id"],
      ["raf katı", "Bu mobilyada böyle bir raf yok.", "shelf_level"],
      ["seste anlaşılır", "Kayıtta konuşma duyamadım. Konuşup yeniden dene veya başka bir ses dosyası seç."],
      ["seste", "Sesi anlayamadım. Kayıtlı eşyanın tam adını söyle.", "audio"],
      ["hangi oda", "Hangi oda olduğunu anlayamadım. Odayı seç veya adını söyle.", "room_id"],
      ["birden çok eşya", "Tek bir eşyanın adını söyle.", "audio"],
      ["ses işleme servisi", "Ses işlenemedi. İşleyiciyi kontrol et."],
      ["desteklenmeyen", "Bu dosya türü desteklenmiyor."],
    ];
    for (const [prefix, text, field] of messages) {
      if (detail.startsWith(prefix)) return new Feedback(text, field);
    }
  }
  const error = new Feedback(errors[status] ?? "İşlem tamamlanamadı. Yeniden dene.");
  if (status === 409 && detail?.code === "has_dependents") error.counts = detail.counts;
  if (status === 422 && Array.isArray(detail)) {
    for (const { loc, type, ctx } of detail) {
      const key = ["anchors", "items"].includes(loc?.[1]) ? loc.slice(1).join(".") : loc?.[1];
      if (!key) continue;
      error.fields[key] = type === "missing" || type === "string_too_short" ? "Bu alanı doldur." :
        type === "string_too_long" ? `En fazla ${ctx?.max_length} karakter yaz.` :
        key === "aliases" || key === "titles" ? "Her ad tek satır ve en fazla 200 karakter olmalı." :
        "Bu alanı kontrol et.";
    }
  }
  return error;
}

export function message(error) {
  return error instanceof Feedback ? error.message : "İşlem tamamlanamadı. Bağlantıyı kontrol edip yeniden dene.";
}

// Yalnızca görünür bir hata alanı olan etkin denetimler eşleşebilir.
export function mapErrors(error, names) {
  const aliases = { text: "where", image: "media", video: "media" };
  const fields = new Map();
  const unmatched = new Set();
  for (const [name, text] of Object.entries(error.fields ?? {})) {
    const key = names.has(name) ? name : aliases[name];
    if (names.has(key)) fields.set(key, text);
    else unmatched.add(text);
  }
  const general = fields.size ? [...unmatched].join("\n") : message(error);
  return { fields, general };
}

export async function request(signal, path, body, method = body ? "POST" : "GET") {
  const options = { method, signal, mode: "same-origin" };
  if (body instanceof FormData) options.body = body;
  else if (body) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => null);
  signal.throwIfAborted();
  if (!response.ok) throw Object.assign(responseError(response.status, data?.detail), { status: response.status });
  if (data === null) throw new Feedback("Sunucudan yanıt alınamadı.");
  return data;
}

export function requireRoom(id) {
  if (!Number(id)) throw new Feedback("Önce bir oda ekle veya seç.", "room_id");
  return Number(id);
}

export async function roomCatalog(api) {
  const rooms = await api("/rooms");
  return Promise.all(rooms.map(async room => ({
    ...room, anchors: await api(`/rooms/${room.id}/anchors`),
  })));
}

export const photos = ".jpg,.jpeg,.png,.webp,.heic,.heif";
export const videos = ".mp4,.mov,.webm,.mkv,.avi,.m4v";

export function checkFile(file, limit, field) {
  if (!file?.size) throw new Feedback("Boş olmayan bir dosya seç.", field);
  if (!limit) throw new Feedback("Yükleme sınırı bilinmiyor. Sistem durumunu yenile.");
  if (file.size > limit) throw new Feedback(`Dosya ${bytes(limit)} sınırını aşıyor.`, field);
}

export function mediaKind(file, field) {
  const suffix = /\.[^.]+$/.exec(file?.name ?? "")?.[0].toLowerCase();
  if (videos.split(",").includes(suffix)) return "video";
  if (photos.split(",").includes(suffix)) return "photo";
  throw new Feedback("Desteklenen bir fotoğraf veya video seç.", field);
}

export function scanUpload(file, status, roomId, note = "", useSpeech = false, largeModel = false) {
  if (!roomId) throw new Feedback("Taranacak odayı seç.", "room_id");
  const room = requireRoom(roomId);
  if (!file) throw new Feedback("Bir fotoğraf veya video seç.", "media");
  const video = mediaKind(file, "media") === "video";
  checkFile(file, video ? status?.video_max_upload_bytes : status?.max_upload_bytes, "media");
  const body = new FormData();
  body.append("room_id", room);
  const speech = video && status?.setup_note_enabled && useSpeech;
  if (note.trim() || speech) {
    if (note.trim()) body.append("note", note.trim());
    if (speech) body.append("use_speech", "true");
    body.append(video ? "video" : "images", file);
    return ["/room-drafts", body];
  }
  if (largeModel) body.append("large_model", "true");
  body.append(video ? "video" : "image", file);
  return [video ? "/observations/video" : "/observations", body];
}

export async function removeRecord(api, path, approve) {
  if (!await approve()) return false;
  try {
    await api(path, null, "DELETE");
  } catch (error) {
    if (!error.counts) throw error;
    if (!await approve(error.counts)) return false;
    await api(path + "?cascade=true", null, "DELETE");
  }
  return true;
}

// Her sorgu bir önceki bittikten sonra başlar. Üç ardışık hatada elle yenilemeye dön.
export async function poll(read, active, wait, attempts = 450) {
  let errors = 0;
  for (let i = 0; i < attempts; i++) {
    await wait();
    try {
      const value = await read();
      errors = 0;
      if (!active(value)) return;
    } catch (error) {
      if (error.name === "AbortError" || ++errors >= 3) throw error;
    }
  }
  throw new Feedback("Durum takibi zaman aşımına uğradı. İşlem arka planda sürebilir. Durumu yenile.");
}
