import { mediaKind, message, photos, poll, roomCatalog, scanUpload, videos } from "./api.js";
import {
  button, editor, el, field, group, hint, input, link, previewImage, section, status, wait, whileDisabled,
} from "./dom.js";
import { scanLabel, sources, time, uploadLimits } from "./format.js";
import { mediaDrawing } from "./drawings.js";
import { largeModel, setupNote } from "./forms.js";

export const active = obs => !obs.stalled && ["queued", "processing"].includes(obs.status);
export function stateLabel(obs) {
  if (obs.stalled) return "Yarıda kalmış";
  return { queued: "Sırada", processing: "Taranıyor", done: "Tamamlandı", failed: "Başarısız" }[obs.status] ?? "Bilinmiyor";
}

export function scanRooms(rooms) {
  const fieldset = el("fieldset", "field wide scan-rooms", el("legend", "", "Hangi odayı tarayalım?"));
  const error = el("small", "field-error");
  error.id = "scan-room-error";
  const label = el("span", "", scanLabel(rooms.length === 1 ? rooms[0].name : null));
  const choices = rooms.map(room => {
    const radio = input("room_id", "", {
      type: "radio", value: String(room.id), checked: rooms.length === 1, autocomplete: "off",
    });
    radio.setAttribute("aria-describedby", error.id);
    fieldset.append(el("label", "", radio, el("span", "", room.name), el("small", "", `${room.anchors.length} mobilya`)));
    radio.onchange = () => {
      label.textContent = scanLabel(room.name);
      error.textContent = "";
      for (const choice of choices) choice.removeAttribute("aria-invalid");
    };
    return radio;
  });
  fieldset.append(error);
  return { fieldset, label, selected: () => choices.find(r => r.checked)?.value };
}

function uploader(ctx, rooms) {
  const room = scanRooms(rooms);
  const note = setupNote(ctx, true);
  const large = largeModel(ctx);
  const file = input("media", "", { type: "file", accept: photos + "," + videos });
  const drop = field("Fotoğraf veya videoyu buraya bırak ya da dosya seç", file, true);
  drop.classList.add("drop");
  const limits = ctx.notice(uploadLimits);
  const output = status();
  drop.append(limits, output);
  drop.ondragover = event => {
    event.preventDefault();
    drop.classList.add("hover");
  };
  drop.ondragleave = () => drop.classList.remove("hover");
  drop.ondrop = event => {
    event.preventDefault();
    drop.classList.remove("hover");
    const files = event.dataTransfer.files;
    if (files.length !== 1) {
      file.value = "";
      note.selectVideo(false);
      output.textContent = "Her seferinde tek bir dosya bırak.";
      return;
    }
    file.files = files;
    file.onchange();
  };
  file.onchange = () => {
    output.textContent = "";
    try {
      note.selectVideo(!!file.files.length && mediaKind(file.files[0], "media") === "video");
    } catch (error) {
      note.selectVideo(false);
      output.textContent = message(error);
    }
  };
  return editor(room.label, [room.fieldset, drop, note.row, large.row, large.cover(ctx.privacy(true))], async progress => {
    const [path, body] = scanUpload(file.files[0], ctx.status, room.selected(), note.read(), note.useSpeech(), large.checked());
    progress.textContent = "Dosyan yükleniyor…";
    try {
      const obs = await ctx.api(path, body);
      ctx.selectRoom(obs.room_id);
      ctx.go(path === "/room-drafts" ? `#/odalar/kur/${obs.id}` : `#/tara/${obs.id}`);
    } finally {
      progress.textContent = "";
    }
  });
}

export function retryButton(ctx, id, done) {
  const output = status();
  const retry = button("Yeniden dene", () => whileDisabled(retry, output, async () => {
    await ctx.api(`/observations/${id}/retry`, null, "POST");
    done();
  }));
  return el("div", "scan-retry", retry, output);
}

function scanRow(obs, ctx, retries) {
  const path = `#/tara/${obs.id}`;
  const name = `${sources[obs.source]} · ${obs.room_name ?? "Oda bilinmiyor"}`;
  const card = link(null, path, "scan-card");
  card.append(el("div", "preview", previewImage(obs.preview_url, "", mediaDrawing(obs.source))),
    el("strong", "", name), el("small", "", time(obs.created_at)),
    el("span", "scan-state", `${stateLabel(obs)} · ${obs.sighting_count} eşya${obs.large_local_model ? " · yerel 8B" : obs.local_fallback ? " · yerel model" : ""}`));
  if (!obs.retryable) return card;
  // Başka bir tarama sonuçlanıp liste yenilense de bekleyen düğmeyi ve hatasını koru.
  if (!retries.has(obs.id)) retries.set(obs.id, retryButton(ctx, obs.id, () => ctx.go(path)));
  return el("div", "", card, retries.get(obs.id));
}

function historyList(ctx) {
  const list = el("div", "scan-grid");
  const retries = new Map();
  const output = status();
  const previous = button("Önceki", () => move(offset - 20));
  const next = button("Sonraki", () => move(offset + 20));
  const refresh = button("Listeyi yenile", () => move(offset));
  let offset = 0;
  let version = 0;
  let latest;
  async function read(start, ticket) {
    const rows = await ctx.api(`/observations?scans_only=true&limit=21&offset=${start}`);
    if (ticket !== version) return [];
    if (start !== offset) retries.clear();
    offset = start;
    const page = rows.slice(0, 20);
    previous.hidden = offset === 0;
    next.hidden = rows.length <= 20;
    if (JSON.stringify(page) !== latest) {
      latest = JSON.stringify(page);
      list.replaceChildren(...page.map(obs => scanRow(obs, ctx, retries)));
      if (!page.length) list.append(hint("İlk taramanı yaptığında burada göreceksin."));
      const running = page.filter(active).length;
      output.textContent = page.length ? `${offset + 1}–${offset + page.length} arası` +
        (running ? ` · ${running} tarama sürüyor` : "") : "";
    }
    return page;
  }
  function move(start) {
    whileDisabled(refresh, output, async () => {
      const ticket = ++version;
      previous.disabled = next.disabled = true;
      latest = null;
      try {
        const page = await read(start, ticket);
        if (page.some(active)) {
          poll(() => ticket === version ? read(start, ticket) : [], rows => rows.some(active), () => wait(ctx.signal, 2000))
            .catch(error => { if (!ctx.signal.aborted && ticket === version) output.textContent = message(error); });
        }
      } finally {
        previous.disabled = next.disabled = false;
      }
    });
  }
  move(0);
  return section("Tarama geçmişi", output, list, group(previous, next, refresh));
}

export async function scans(ctx) {
  const rooms = await roomCatalog(ctx.api);
  ctx.title.textContent = "Tara";
  ctx.page.append(el("div", "scan-layout", el("div", "", ctx.title,
    rooms.length ? uploader(ctx, rooms) : link("İlk odanı ekle", "#/odalar")), historyList(ctx)));
}
