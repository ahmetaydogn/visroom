import { checkFile, Feedback, requireRoom } from "./api.js";

// Konuşmadan kapatılan kayıtta tarayıcı yalnızca dosya başlığını verir, ses kodlayıcısı bunu açamaz.
const MIN_RECORDING_MS = 600;

export const canRecord = () => !!(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);

async function recordVoice(button, output, signal) {
  output.textContent = "Mikrofon izni bekleniyor…";
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const original = [...button.childNodes];
  const label = button.getAttribute("aria-label");
  const start = button.onclick;
  const release = () => stream.getTracks().forEach(track => track.stop());
  try {
    // İzin penceresi kapanana kadar ekran değişmiş olabilir.
    signal.throwIfAborted();
    const recorder = new MediaRecorder(stream);
    const chunks = [];
    let started;
    await new Promise((resolve, reject) => {
      function stop() {
        button.disabled = true;
        if (recorder.state !== "inactive") recorder.stop();
      }
      function abort() {
        stop();
        reject(signal.reason);
      }
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onerror = () => reject(new Feedback("Ses kaydı kesildi."));
      recorder.onstop = () => {
        signal.removeEventListener("abort", abort);
        resolve();
      };
      recorder.start();
      started = performance.now();
      signal.addEventListener("abort", abort, { once: true });
      button.textContent = "Durdur ve gönder";
      button.setAttribute("aria-label", button.textContent);
      button.setAttribute("aria-pressed", "true");
      button.onclick = stop;
      button.disabled = false;
      output.textContent = "Kayıt sürüyor…";
    });
    if (!chunks.length || performance.now() - started < MIN_RECORDING_MS) return null;
    return new Blob(chunks, { type: chunks[0]?.type || recorder.mimeType });
  } finally {
    release();
    button.disabled = true;
    button.onclick = start;
    button.replaceChildren(...original);
    button.setAttribute("aria-pressed", "false");
    if (label) button.setAttribute("aria-label", label);
    else button.removeAttribute("aria-label");
  }
}

export async function sendVoice(ctx, output, file, button, note, roomId) {
  const room = note && roomId ? requireRoom(roomId) : null;
  let audio = file;
  if (button) {
    try {
      audio = await recordVoice(button, output, ctx.signal);
    } catch {
      ctx.signal.throwIfAborted();
      throw new Feedback("Kayıt yapılamadı. Mikrofon iznini kontrol et veya ses dosyası seç.");
    }
    ctx.signal.throwIfAborted();
    if (!audio) throw new Feedback("Kayıt boş geldi. Düğmeye bas, konuş, bitince aynı düğmeye yeniden bas.");
  }
  ctx.signal.throwIfAborted();
  checkFile(audio, ctx.status?.max_upload_bytes ?? 20 * 1024 * 1024, "audio");
  const body = new FormData();
  body.append("audio", audio);
  if (room) body.append("room_id", room);
  output.textContent = "Ses bu bilgisayarda işleniyor…";
  try {
    return await ctx.api(note ? "/voice/note" : "/voice/ask", body);
  } catch (error) {
    // Çelişkiyi onaylayan kullanıcıya aynı notu tekrar söyletme.
    if (note && error.retryRoom) error.audio = audio;
    throw error;
  }
}
