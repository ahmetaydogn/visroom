import { checkFile, Feedback, photos, requireRoom } from "./api.js";
import { editor, el, field, hint, input, link, select, status } from "./dom.js";
import { anchorKinds, itemKinds, words } from "./places.js";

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

export const locationInput = () => field("Konum cümlesi (isteğe bağlı)", input("where", "Çalışma masasının üstünde"), true);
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
  const detectorInput = detector(anchorKinds, anchor?.detector_prompt, value => {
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

export function itemEditor(ctx, rooms, overview, row) {
  const item = row?.item;
  const name = nameInput(item?.name, 200);
  const image = photoInput(false);
  const aliases = input("aliases", "Virgülle ayır", { value: item?.aliases.join(", ") ?? "" });
  const detectorInput = detector(itemKinds, item?.detector_prompt, value => {
    const keys = words(value);
    const other = overview.find(r => r.item.id !== item?.id && !r.reference_count &&
      words(r.item.detector_prompt).some(key => keys.includes(key)));
    if (other && !row?.reference_count && !image.files.length) {
      return `“${other.item.name}” da bu kelimeyi kullanıyor. Ayırt edebilmek için iki eşyaya da referans fotoğrafı ekle.`;
    }
  });
  image.onchange = detectorInput.update;
  const fields = [field("Eşya adı", name), field("Takma adlar", aliases), ...detectorInput.fields];
  const room = roomSelect(ctx, rooms);
  if (!item) fields.push(field("Oda", room), field("Referans fotoğrafı (isteğe bağlı)", image), locationInput());
  return editor(item ? "Değişiklikleri kaydet" : "Eşyayı kaydet", fields, async output => {
    const values = { name: name.value.trim(), detector_prompt: detectorInput.prompt.value.trim() };
    if (item) {
      values.aliases = aliases.value.split(",").map(s => s.trim()).filter(Boolean);
      await ctx.api(`/items/${item.id}`, changes(item, values), "PATCH");
      ctx.reload();
      return;
    }
    const id = requireRoom(room.value);
    const form = new FormData();
    form.append("name", values.name);
    form.append("detector_prompt", values.detector_prompt);
    form.append("aliases", aliases.value);
    form.append("room_id", id);
    const where = output.closest("form").elements.where.value.trim();
    if (where) form.append("where", where);
    if (image.files.length) {
      checkFile(image.files[0], ctx.status?.max_upload_bytes, "image");
      form.append("image", image.files[0]);
    }
    const created = await ctx.api("/items", form);
    ctx.selectRoom(id);
    ctx.go(`#/esya/${created.id}`);
  });
}
