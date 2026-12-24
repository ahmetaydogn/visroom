import { Feedback, message, poll, roomCatalog } from "./api.js";
import { active, stateLabel } from "./scans.js";
import {
  button, clearFields, el, field, fold, group, hint, input, link, panelButton, referenceImages, select, showError,
  sighting, status, wait,
} from "./dom.js";
import { answerSummary } from "./format.js";
import { microphone } from "./drawings.js";
import { itemEditor, setupLink } from "./forms.js";
import { bookIds } from "./places.js";
import { roomScene, clearFinder, locate, observeScene } from "./scene.js";
import { canRecord, sendVoice } from "./voice.js";

function questionBox(ctx, rooms, scene, refreshScene, add) {
  const question = input("question", "Termosum nerede?", { required: true, autocomplete: "off" });
  question.setAttribute("aria-label", "Eşyaların hakkında soru sor");
  const submit = el("button", "primary", "Sor");
  const recordAsk = button(microphone(), () => voice(false, recordAsk), "mic");
  recordAsk.setAttribute("aria-label", "Mikrofonla sor");
  recordAsk.title = "Mikrofonla sor";
  const error = el("small", "field-error");
  error.id = "question-error";
  const form = el("form", "question", el("div", "field", question, error), recordAsk, submit);
  form.id = "ask";
  question.setAttribute("aria-describedby", "question-error ask-status");
  const recordNote = button("Sesli konum notu", () => voice(true, recordNote));
  const room = select("room_id", [["", "Söylediğim oda"], ...rooms.map(r => [r.id, r.name])], "");
  room.autocomplete = "off";
  const audio = input("audio", "", {
    type: "file", accept: "audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac,.opus,.aac,.mp4",
  });
  const fileAsk = button("Dosyayla sor", () => voice(false));
  const fileNote = button("Dosyayla konum bildir", () => voice(true));
  const voiceOptions = el("div", "voice-options",
    hint("Kaydı bitirip göndermek için aynı düğmeye tekrar bas. Ses dosyan bu bilgisayarda kalır."),
    group(field("Ses dosyası", audio), fileAsk),
    rooms.length ? group(field("Konum notu için oda", room), recordNote, fileNote) : link("İlk odanı ekle", "#/odalar/kur"));
  const toggleVoice = panelButton("Ses dosyası veya konum notu", voiceOptions, "quiet");
  const tools = el("div", "ask-tools", ctx.privacy(false), toggleVoice, add && panelButton("Eşya ekle", add, "quiet"));
  const output = status();
  output.id = "ask-status";
  for (const control of [room, audio]) control.setAttribute("form", form.id);
  const transcript = el("p", "transcript");
  const answer = el("div", "answer");
  answer.setAttribute("aria-live", "polite");
  const model = button("Dil modeliyle yanıtla", () => ask(quickQuestion, true));
  model.hidden = true;
  let quickQuestion;
  const controls = [question, submit, room, recordAsk, recordNote, audio, fileAsk, fileNote, model];
  const supported = canRecord();
  if (!supported) voiceOptions.append(hint("Bu tarayıcıda mikrofon kullanılamıyor. Ses dosyası seçebilirsin."));
  for (const mic of [recordAsk, recordNote]) {
    mic.disabled = !supported;
    mic.setAttribute("aria-pressed", "false");
  }
  async function run(work, keepAnswer = false) {
    if (submit.disabled) return;
    clearFields(form);
    for (const control of controls) control.disabled = true;
    output.textContent = "Yanıt hazırlanıyor…";
    if (!keepAnswer) {
      answer.replaceChildren();
      transcript.textContent = "";
      model.hidden = true;
      clearFinder(scene);
    }
    let failure;
    try {
      await work();
    } catch (error) {
      failure = error;
    } finally {
      for (const control of controls) control.disabled = false;
      recordAsk.disabled = recordNote.disabled = !supported;
    }
    if (failure && !ctx.signal.aborted) {
      if (voiceOptions.hidden && (failure.fields?.audio || failure.fields?.room_id)) toggleVoice.click();
      showError(failure, output, form, () => voice(true, null, failure.audio));
    }
  }
  async function showAnswer(result, text) {
    quickQuestion = text;
    model.hidden = !result.quick;
    output.textContent = "";
    const rows = result.evidences;
    const summary = answerSummary(result);
    const refs = rows.flatMap(referenceImages);
    const details = fold("Ayrıntılar", model, refs.length ? group(...refs) : null,
      result.facts && el("p", "facts", result.facts));
    details.hidden = !result.quick && !refs.length && !result.facts;
    answer.replaceChildren();
    if (rows.length === 1) {
      const [row] = rows;
      answer.append(sighting(ctx, row, row.item_name, true, details, summary));
    } else {
      if (summary) answer.append(el("p", rows.length ? "summary" : "place", summary));
      for (const row of rows) answer.append(sighting(ctx, row, row.item_name, true));
      answer.append(details);
    }
    answer.scrollTop = 0;
    if (rows.length) {
      // Soru beklerken biten bir tarama konumu değiştirmiş olabilir.
      if (!await refreshScene(rows)) {
        output.textContent = "Oda çizimi güncellenemedi. Güncel yer için yanıtı kullan.";
        return;
      }
      if (!ctx.signal.aborted) locate(scene, form, result.items);
    }
  }
  function ask(text, useLlm = false) {
    return run(async () => {
      if (!text) throw new Feedback("Bir soru yaz.", "question");
      const result = await ctx.api("/ask", { question: text, use_llm: useLlm });
      await showAnswer(result, text);
    }, useLlm);
  }
  form.onsubmit = event => {
    event.preventDefault();
    ask(question.value.trim());
  };
  function voice(note, mic, file = audio.files[0]) {
    return run(async () => {
      const result = await sendVoice(ctx, output, file, mic, note, room.value);
      transcript.textContent = "Duyduğum metin · " + result.transcript;
      if (note) {
        const savedRoom = rooms.find(r => r.id === result.room_id);
        answer.replaceChildren(el("p", "place", result.title), link(result.item_name, `#/esya/${result.item_id}`));
        if (savedRoom && rooms.length > 1) answer.append(hint(savedRoom.name));
        const current = await refreshScene([result]);
        output.textContent = current ? "Konum notun kaydedildi." :
          "Konum notun kaydedildi. Çizimi güncellemek için sayfayı yenile.";
        if (current && !ctx.signal.aborted) locate(scene, form, [result.item_id]);
        ctx.refresh();
      } else {
        question.value = result.transcript;
        await showAnswer(result, result.transcript);
      }
    });
  }
  // Yapışan yanıtın kapsayıcısı odaların sonuna kadar uzanmalı.
  return [el("div", "ask", form, tools, voiceOptions, add, output, transcript), answer];
}

export function followScans(ctx, scans, refresh) {
  const lists = new Map();
  const labels = new Map();
  for (const row of scans) {
    if (!lists.has(row.room_id)) lists.set(row.room_id, el("div", "active-scans"));
    const label = el("span", "", stateLabel(row));
    const scan = link(null, `#/tara/${row.id}`, "row");
    scan.append(el("span", "sr-only", row.room_name), `Tarama ${row.id} `, label);
    lists.get(row.room_id).append(scan);
    labels.set(row.id, { scan, label });
  }
  function render(next) {
    for (const row of next) {
      const { scan, label } = labels.get(row.id);
      if (!active(row)) scan.remove();
      else if (label.textContent !== stateLabel(row)) label.textContent = stateLabel(row);
    }
  }
  if (!scans.length) return lists;
  poll(async () => {
    const next = await Promise.all(scans.map(async row => ({ ...row, ...await ctx.api("/observations/" + row.id) })));
    if (next.some(row => !active(row))) {
      await refresh(next.some(active), () => render(next));
      ctx.refresh();
    } else render(next);
    scans = next.filter(active);
    return scans;
  }, rows => rows.length > 0, () => wait(ctx.signal, 2000)).catch(error => {
    if (ctx.signal.aborted) return;
    for (const id of new Set(scans.map(row => row.room_id))) lists.get(id).append(status(message(error)));
  });
  return lists;
}

export function preserveRoom(scene, update) {
  // Ağ yanıtı geldiği anda görünen odayı esas al. Kullanıcı bu sırada başka
  // bir odaya kaydırmış olabilir. Oda başlıklarına yeniden odaklanma.
  const visible = [...scene.querySelectorAll(".room")].filter(room => {
    const rect = room.getBoundingClientRect();
    return rect.bottom > 0 && rect.top < window.innerHeight;
  });
  const room = visible.find(node => node.contains(document.activeElement)) ?? visible[0];
  const top = room?.getBoundingClientRect().top;
  update();
  if (room) {
    const shift = room.getBoundingClientRect().top - top;
    if (shift) window.scrollBy({ top: shift, behavior: "instant" });
  }
}

export async function home(ctx) {
  // Konumları durumdan sonra oku. Arada biten bir tarama da çizime yansır.
  const running = (await ctx.api("/observations?scans_only=true&limit=20")).filter(active);
  const [rooms, overview, stacks] = await Promise.all([roomCatalog(ctx.api), ctx.api("/items/overview"), ctx.api("/stacks")]);
  ctx.title.textContent = "Eşyalarım";
  ctx.title.className = "sr-only";
  ctx.page.classList.add("home");
  const lists = followScans(ctx, running, redraw);
  const { root: scene, update } = roomScene(rooms, stacks, lists);
  update(overview);
  const observe = observeScene(scene, ctx.signal);
  const guide = el("div");
  guide.hidden = running.length > 0;
  let latest = overview;
  function updateGuide() {
    const step = setupLink(rooms, latest);
    guide.replaceChildren();
    if (step) guide.append(step);
  }
  updateGuide();
  async function redraw(stillRunning = guide.hidden, renderScans) {
    latest = await ctx.api("/items/overview");
    preserveRoom(scene, () => {
      renderScans?.();
      guide.hidden = stillRunning;
      updateGuide();
      update(latest);
      observe();
    });
  }
  async function refreshScene(rows) {
    function current() {
      const ids = new Map(latest.map(r => [r.item.id, r.last_seen?.sighting_id]));
      return rows.every(row => ids.get(row.item_id) === row.sighting_id);
    }
    if (current()) return true;
    try {
      await redraw();
      return current();
    } catch {
      return false;
    }
  }
  const books = bookIds(overview, stacks);
  const add = rooms.length ? el("div", "", el("h2", "", "Eşya ekle"),
    itemEditor(ctx, rooms, overview.filter(r => !books.has(r.item.id)))) : null;
  ctx.page.append(ctx.title);
  if (!rooms.length) ctx.page.append(guide);
  ctx.page.append(...questionBox(ctx, rooms, scene, refreshScene, add));
  for (const [id, list] of lists) {
    if (!rooms.some(room => room.id === id)) ctx.page.append(list);
  }
  if (rooms.length) ctx.page.append(guide);
  ctx.page.append(scene);
}
