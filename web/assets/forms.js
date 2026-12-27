import { checkFile, Feedback, message, photos, requireRoom } from "./api.js";
import { editor, el, field, group, hint, input, link, options, select, status } from "./dom.js";
import { anchorKinds, bookPrompt, itemKinds, sharedPrompt, surfaceKinds, words } from "./places.js";

export function roomSelect(ctx, rooms, preferred = ctx.roomId) {
  const control = select("room_id", rooms.map(room => [room.id, room.name]), preferred);
  control.required = true;
  control.addEventListener("change", () => ctx.selectRoom(control.value));
  return control;
}

export function setupLink(rooms, items) {
  if (!rooms.length) return link("Fotoğraf veya videodan oda kur", "#/odalar/kur", "primary action");
  if (!rooms.some(room => room.anchors.length)) {
    return link("İlk mobilyanı ekle", `#/odalar/${rooms[0].id}`, "action");
  }
  if (!items.length) return hint("Takip etmek istediğin ilk eşyayı ekle.");
  if (!items.some(row => row.last_seen)) return link("İlk taramanı yap", "#/tara", "action");
  return null;
}

export function nameInput(name, maxLength = 120) {
  return input("name", "", { required: true, maxLength, value: name ?? "" });
}

export function setupNote(ctx, scan = false) {
  const control = Object.assign(el("textarea"), {
    name: "note", rows: 3, maxLength: 500, value: "",
    placeholder: "Bu benim masam, köşedeki arkadaşımın yatağı, masadaki siyah saat benim",
  });
  const row = field("Not (isteğe bağlı)", control, true);
  const speech = input("use_speech", "", { type: "checkbox", checked: false, autocomplete: "off" });
  const option = el("label", "pick", speech, "Videodaki konuşmamı kullan");
  const tip = hint("");
  let video = false;
  function updateSpeech() {
    option.hidden = tip.hidden = speech.disabled = control.disabled || !video;
    if (speech.disabled) speech.checked = false;
    tip.textContent = speech.disabled ? "" : "Eşyayı gösterirken adını söyle, cümleler arasında kısa bir ara ver. " +
      "Ses bu bilgisayarda yazıya dökülür. Konuşmanın yazısı ve o anki kareler buluta gider. " +
      "Arkadaki konuşmalar da yazıya dökülebilir.";
  }
  row.append(ctx.notice(s => {
    row.hidden = control.disabled = !s?.setup_note_enabled;
    updateSpeech();
    if (row.hidden) return "";
    const check = !s.setup_check_enabled ? "" : s.item_vlm_enabled
      ? " Denetim için öneri kesitleri ve türleri ayrı eşya hizmetine, hata olursa ana hizmete gider."
      : " Denetim için öneri kesitleri ve türleri de ana hizmete gider.";
    const second = s.item_vlm_enabled
      ? " Bulunamayan eşyanın tarifi ve küçültülmüş tam kareler ayrı eşya hizmetine de gider." : "";
    return "Not yazarsan onaydan önce notun, küçültülmüş tam kareler ve yakın kesitler ana bulut hizmetine gider." +
      second + check + " Video dosyan bu bilgisayarda kalır.";
  }));
  if (scan) row.append(hint("Not yazarsan önce önerileri onaylarsın, sonra oda taranır."));
  row.append(option, tip);
  return {
    row, read: () => control.disabled ? "" : control.value.trim(),
    selectVideo(selected) {
      video = selected;
      speech.checked = false;
      updateSpeech();
    },
    useSpeech: () => !speech.disabled && speech.checked,
  };
}

const LARGE_MODEL = "visroom.large-model";

export function largeModel(ctx) {
  let saved = false;
  try { saved = localStorage.getItem(LARGE_MODEL) === "1"; } catch { /* Depolama kapalıysa kapalı başlar. */ }
  const control = input("large_model", "", { type: "checkbox", checked: saved, autocomplete: "off" });
  control.setAttribute("role", "switch");
  control.addEventListener("change", () => {
    try { localStorage.setItem(LARGE_MODEL, control.checked ? "1" : "0"); } catch { /* Seçim bu sayfada geçerli kalır. */ }
  });
  const row = el("div", "wide", el("label", "pick switch", control, "Güçlü yerel model (8B)"));
  row.append(ctx.notice(s => {
    row.hidden = control.disabled = !s?.large_model_available;
    if (row.hidden) return "";
    return s.vlm_provider === "ollama"
      ? "Açıkken 8B çalışır: daha çok eşya bulur ama tarama daha uzun sürer. Kapalıyken daha hızlı olan 4B çalışır."
      : "Açıkken taramayı bu bilgisayardaki 8B yapar: taramada bulut kullanılmaz, birkaç dakika uzun sürer ve raftan " +
        "kitap listesi çıkmaz. Kapalıyken hızlı bulut taraması yapılır.";
  }));
  const checked = () => !control.disabled && control.checked;
  // Tuş açıkken taramanın buluta ne gönderdiğini anlatan metin yanlış olur.
  function cover(privacy) {
    const update = () => { privacy.hidden = checked(); };
    control.addEventListener("change", update);
    update();
    return privacy;
  }
  return { row, checked, cover };
}

const whereInput = () => input("where", "Çalışma masasının üstünde");
export const locationInput = (control = whereInput()) => field("Konum cümlesi (isteğe bağlı)", control, true);
export const photoInput = required => input("image", "", { type: "file", accept: photos, required });

export function changes(original, values) {
  const patch = Object.fromEntries(Object.entries(values).filter(([key, value]) =>
    JSON.stringify(original[key]) !== JSON.stringify(value)));
  if (!Object.keys(patch).length) throw new Feedback("Henüz bir değişiklik yapmadın.");
  return patch;
}

function detector(kinds, original, warn) {
  const suggestions = select("suggestion", [["", "Bir tür seç veya kendin yaz"],
    ...kinds.map(([name, prompt]) => [prompt, name])], original);
  const prompt = input("detector_prompt", "", { required: true, maxLength: 80, value: original ?? "" });
  const warning = status();
  const update = () => { warning.textContent = warn(prompt.value.trim()) ?? ""; };
  suggestions.onchange = () => {
    if (suggestions.value) prompt.value = suggestions.value;
    update();
  };
  prompt.oninput = () => {
    suggestions.value = kinds.some(([, text]) => text === prompt.value) ? prompt.value : "";
    update();
  };
  update();
  return {
    prompt, update,
    fields: [field("Tür önerileri", suggestions), field("Tespit kelimesi", prompt),
      hint("Tür seçince tespit kelimesi otomatik yazılır. Birden fazla kelimeyi virgülle ayırabilirsin."), warning],
  };
}

export function anchorEditor(ctx, room, anchor) {
  const name = nameInput(anchor?.name);
  const levels = input("shelf_levels", "Ör. 4", { type: "number", min: 1, value: anchor?.shelf_levels ?? "" });
  const detectorInput = detector([...anchorKinds, ...surfaceKinds], anchor?.detector_prompt, value => {
    const other = room.anchors.find(a => a.id !== anchor?.id && a.detector_prompt === value);
    if (other) return `“${other.name}” aynı tespit kelimesini kullanıyor. Bu odada iki mobilya da taramada atlanacak.`;
    if (room.anchors.some(a => a.id !== anchor?.id && words(a.detector_prompt).some(w => words(value).includes(w)))) {
      return "Başka bir mobilyayla ortak kelime var. Ayırt etmek için farklı bir kelime seçebilirsin.";
    }
  });
  return editor(anchor ? "Mobilyayı güncelle" : "Mobilya ekle", [
    field("Mobilya adı", name), field("Raf sayısı (varsa)", levels), ...detectorInput.fields,
  ], async () => {
    const id = requireRoom(room.id);
    const values = {
      name: name.value.trim(), detector_prompt: detectorInput.prompt.value.trim(),
      shelf_levels: levels.value ? Number(levels.value) : null,
    };
    if (anchor) await ctx.api(`/anchors/${anchor.id}`, changes(anchor, values), "PATCH");
    else await ctx.api(`/rooms/${id}/anchors`, values);
    ctx.reload();
  });
}

function itemChoice(overview, image, newFields) {
  const notice = status();
  const target = select("item_id", []);
  const destination = field("Fotoğrafların ekleneceği eşya", target);
  const radio = value => input("action", "", { type: "radio", value, autocomplete: "off" });
  const attach = radio("attach"), create = radio("create");
  const help = hint("");
  const panel = el("div", "wide item-choice", notice, group(
    el("label", "pick", attach, "Fotoğrafları ona ekle"),
    el("label", "pick", create, "Yeni eşya olarak ekle")), destination, help);
  let previous, matches = [];
  function refresh() {
    const active = matches.length > 0;
    panel.hidden = !active;
    create.disabled = !active;
    create.required = active;
    attach.disabled = !active || !image.files?.length;
    if (attach.disabled) attach.checked = false;
    const adding = attach.checked;
    for (const node of newFields) node.disabled = adding;
    target.disabled = destination.hidden = !adding || matches.length < 2;
    target.required = !target.disabled;
    const current = matches.find(item => item.id === Number(target.value)) ?? matches[0];
    notice.textContent = active ? `“${current.name}” adlı bir eşyan zaten var.` : "";
    help.textContent = attach.disabled ? "Mevcut eşyaya eklemek için fotoğraf seç." :
      adding ? "Yalnızca fotoğraflar eklenir. Ad, takma adlar ve konum değişmez." : "";
  }
  attach.onchange = create.onchange = target.onchange = refresh;
  function update(prompt) {
    if (prompt !== previous) {
      previous = prompt;
      attach.checked = create.checked = false;
      matches = bookPrompt(prompt) ? [] : overview.map(r => r.item)
        .filter(item => !bookPrompt(item.detector_prompt) && sharedPrompt(prompt, item.detector_prompt));
      options(target, [["", "Eşya seç"], ...matches.map(item => [item.id, `${item.name} (#${item.id})`])], "");
    }
    refresh();
  }
  function selected() {
    if (!matches.length || create.checked) return null;
    if (!attach.checked || attach.disabled) throw new Feedback("Nasıl eklemek istediğini seç.");
    if (matches.length === 1) return matches[0];
    const item = matches.find(item => item.id === Number(target.value));
    if (!item) throw new Feedback("Fotoğrafları ekleyeceğin eşyayı seç.", "item_id");
    return item;
  }
  return { panel, update, selected };
}

async function uploadReferences(ctx, item, files, form) {
  const saved = [], failed = [];
  for (const file of files) {
    try {
      checkFile(file, ctx.status?.max_upload_bytes, "image");
      const body = new FormData();
      body.append("image", file);
      await ctx.api(`/items/${item.id}/references`, body);
      saved.push(file.name);
    } catch (error) {
      if (error.name === "AbortError") throw error;
      failed.push(`${file.name} — ${message(error)}`);
    }
  }
  const path = `#/esya/${item.id}`;
  if (!failed.length) return ctx.go(path);
  // Yeni eşya oluşturulduysa aynı formun tekrar gönderilmesi ikinci bir kayda yol açmasın.
  const report = status([`“${item.name}” için kayıtlı fotoğraflar`, saved.join(", ") || "Hiçbiri eklenemedi.",
    "Yüklenemeyenler", ...failed].join("\n"));
  report.tabIndex = -1;
  form.replaceChildren(report, link("Eşyayı aç", path, "action"));
  report.focus();
}

export function itemEditor(ctx, rooms, overview, row) {
  const item = row?.item;
  const name = nameInput(item?.name, 200);
  const image = photoInput(false);
  image.multiple = true;
  const aliases = input("aliases", "Virgülle ayır", { value: item?.aliases.join(", ") ?? "" });
  const room = roomSelect(ctx, rooms);
  const where = whereInput();
  const choice = !item && itemChoice(overview, image, [name, aliases, room, where]);
  const detectorInput = detector(itemKinds, item?.detector_prompt, value => {
    if (choice) return choice.update(value);
    const keys = words(value);
    const other = overview.find(r => r.item.id !== item?.id && !r.reference_count &&
      words(r.item.detector_prompt).some(key => keys.includes(key)));
    if (other && !row?.reference_count && !image.files.length) {
      return `“${other.item.name}” da bu kelimeyi kullanıyor. Ayırt edebilmek için iki eşyaya da referans fotoğrafı ekle.`;
    }
  });
  image.onchange = detectorInput.update;
  const fields = [field("Eşya adı", name), field("Takma adlar", aliases), ...detectorInput.fields];
  if (choice) fields.push(field("Referans fotoğrafları (isteğe bağlı)", image, true), choice.panel,
    field("Oda", room), locationInput(where));
  const editorForm = editor(item ? "Değişiklikleri kaydet" : "Eşyayı kaydet", fields, async () => {
    const values = { name: name.value.trim(), detector_prompt: detectorInput.prompt.value.trim() };
    if (item) {
      values.aliases = aliases.value.split(",").map(s => s.trim()).filter(Boolean);
      await ctx.api(`/items/${item.id}`, changes(item, values), "PATCH");
      ctx.reload();
      return;
    }
    choice.update(values.detector_prompt);
    let target = choice.selected();
    const files = [...image.files];
    if (files.length && !ctx.status?.max_upload_bytes) throw new Feedback("Yükleme sınırı bilinmiyor. Sistem durumunu yenile.");
    editorForm.inert = true;
    try {
      if (!target) {
        const id = requireRoom(room.value);
        const form = new FormData();
        form.append("name", values.name);
        form.append("detector_prompt", values.detector_prompt);
        form.append("aliases", aliases.value);
        form.append("room_id", id);
        if (where.value.trim()) form.append("where", where.value.trim());
        // Tek fotoğrafı eşya ve konumla birlikte kaydet. Çoklu seçimde her fotoğraf bağımsızdır.
        if (files.length === 1) {
          checkFile(files[0], ctx.status.max_upload_bytes, "image");
          form.append("image", files.pop());
        }
        target = await ctx.api("/items", form);
        ctx.selectRoom(id);
      }
      await uploadReferences(ctx, target, files, editorForm);
    } finally {
      editorForm.inert = false;
    }
  });
  return editorForm;
}
