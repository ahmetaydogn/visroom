import { checkFile, Feedback, poll, requireRoom, roomCatalog, message } from "./api.js";
import {
  button, deleteButton, editor, el, field, group, hint, imageLink, input, link, options, panelButton, section,
  select, sighting, status, wait, whileDisabled,
} from "./dom.js";
import { relations, sources, time } from "./format.js";
import { itemEditor, photoInput, roomSelect } from "./forms.js";
import { bookPrompt, itemType, sharedPrompt } from "./places.js";
import { objectDrawing, bookSpine } from "./drawings.js";

function manual(ctx, rooms, last) {
  const room = roomSelect(ctx, rooms, last?.room_id ?? ctx.roomId);
  const mode = select("mode", [["select", "Seçerek"], ["text", "Cümleyle"]]);
  const anchor = select("anchor_id", []);
  const relation = select("relation", Object.entries(relations));
  const level = select("shelf_level", []);
  const customLevel = input("shelf_level", "Katı bilinmiyor", { type: "number", min: 1 });
  const text = input("text", "Kitaplığın en alt rafında");
  const anchorField = field("Mobilya", anchor);
  const relationField = field("Konum", relation);
  const levelField = field("Raf (alttan)", level);
  const customField = field("Raf (alttan)", customLevel);
  const textField = field("Konum cümlesi", text, true);
  const empty = link("Bu odaya bir mobilya ekle", "#/odalar");
  const anchors = () => rooms.find(r => r.id === Number(room.value))?.anchors ?? [];
  function update() {
    const sentence = mode.value === "text";
    text.disabled = textField.hidden = !sentence;
    text.required = sentence;
    anchor.disabled = anchorField.hidden = relation.disabled = relationField.hidden = sentence;
    empty.hidden = !!anchors().length;
    empty.href = `#/odalar/${room.value}`;
    const levels = anchors().find(a => a.id === Number(anchor.value))?.shelf_levels;
    const showLevel = !sentence && relation.value === "inside" && levels;
    level.disabled = levelField.hidden = !showLevel || levels > 500;
    customLevel.disabled = customField.hidden = !showLevel || levels <= 500;
    customLevel.value = "";
    if (!customLevel.disabled) customLevel.max = levels;
    if (!level.disabled) {
      options(level, [["", "Katı bilinmiyor"],
        ...Array.from({ length: levels }, (_, i) => [i + 1, `${i + 1}. raf`])]);
    }
  }
  function loadAnchors() {
    options(anchor, anchors().map(a => [a.id, a.name]), last?.anchor_id);
    update();
  }
  room.onchange = loadAnchors;
  mode.onchange = anchor.onchange = relation.onchange = update;
  loadAnchors();
  return editor("Konumu kaydet", [
    field("Oda", room), field("Bildirim biçimi", mode), empty, anchorField, relationField, levelField, customField, textField,
  ], async () => {
    const values = { room_id: requireRoom(room.value) };
    if (mode.value === "text") values.text = text.value.trim();
    else {
      if (!anchor.value) throw new Feedback("Bu odaya önce bir mobilya ekle.", "anchor_id");
      values.anchor_id = Number(anchor.value);
      values.relation = relation.value;
      if (!level.disabled && level.value) values.shelf_level = Number(level.value);
      if (!customLevel.disabled && customLevel.value) values.shelf_level = Number(customLevel.value);
    }
    await ctx.api(`/items/${ctx.id}/sightings`, values);
    ctx.reload();
  });
}

function references(ctx, path, refs) {
  const list = el("div");
  const output = status();
  const image = photoInput(true);
  const form = editor("Referans ekle", [field("Yeni fotoğraf", image, true)], async () => {
    const file = image.files[0];
    checkFile(file, ctx.status?.max_upload_bytes, "image");
    const body = new FormData();
    body.append("image", file);
    await ctx.api(path, body);
    ctx.reload();
  });
  function show(rows) {
    list.replaceChildren(...rows.map((ref, i) => el("div", "row",
      imageLink(ref.image_url, `Referans fotoğrafı ${i + 1}`),
      el("span", "grow", `Fotoğraf ${i + 1} · ${ref.has_embedding ? "Hazır" : "İşleniyor"}`),
      deleteButton(ctx, "Sil", `${i + 1}. referans fotoğrafı silinsin mi?`, `${path}/${ref.id}`))));
    if (!rows.length) list.append(hint("Eşyayı benzerlerinden ayırmak için bir fotoğraf ekle."));
    return rows;
  }
  const pending = rows => rows.some(ref => !ref.has_embedding);
  if (pending(show(refs))) {
    poll(async () => show(await ctx.api(path)), pending, () => wait(ctx.signal, 3000), 40)
      .catch(error => { if (!ctx.signal.aborted) output.replaceChildren(message(error), button("Yenile", ctx.reload)); });
  }
  return section("Referans fotoğrafları", list, output, form);
}

function historyList(ctx, path, name, first) {
  const list = el("div");
  const output = status();
  const more = button("Daha eski konumlar", () => whileDisabled(more, output, async () => {
    const rows = await ctx.api(`${path}?limit=21&offset=${offset}`);
    append(rows);
    output.textContent = `${offset} konum gösteriliyor.`;
  }));
  let offset = 0;
  function append(rows) {
    for (const row of rows.slice(0, 20)) {
      list.append(sighting(ctx, row, name));
      offset++;
    }
    more.hidden = rows.length <= 20;
  }
  append(first);
  if (!first.length) list.append(hint("İlk konumunu bildirdiğinde veya taramada bulunduğunda burada görünür."));
  return section("Konum geçmişi", list, more, output);
}

export function lastPlace(name, last) {
  return el("div", "last-place",
    el("div", "grow", hint("Son görüldüğü yer"), el("p", "place", last.title),
      hint([last.room_name, time(last.seen_at), sources[last.source]].join(" · "))),
    imageLink(last.evidence_url, name + " için son konumun kanıt karesi"));
}

export function mergeForm(ctx, item, overview) {
  const book = bookPrompt(item.detector_prompt);
  const similar = other => sharedPrompt(item.detector_prompt, other.detector_prompt);
  const others = overview.map(row => row.item).filter(other => other.id !== item.id && bookPrompt(other.detector_prompt) === book)
    .sort((a, b) => similar(b) - similar(a) || a.name.localeCompare(b.name, "tr"));
  if (!others.length) return null;
  // Kitapların hepsi aynı türdendir, etiket yalnızca diğer eşyalarda ayırt eder.
  const target = select("into", [["", "Eşya seç"],
    ...others.map(other => [other.id, !book && similar(other) ? `${other.name} · aynı tür` : other.name])], "");
  target.required = true;
  const effect = status();
  target.onchange = () => {
    const kept = others.find(other => other.id === Number(target.value));
    effect.textContent = kept
      ? `“${item.name}” silinir. Fotoğrafları, konumları ve adı “${kept.name}” eşyasına geçer. Geri alınamaz.` : "";
  };
  return editor("Birleştir", [hint("Aynı eşyayı iki kez kaydettiysen tek eşyada topla."),
    field("Hangi eşyada toplansın?", target, true), effect], async () => {
    if (!target.value) throw new Feedback("Bir eşya seç.", "into");
    const kept = await ctx.api(`/items/${item.id}/merge`, { into: Number(target.value) });
    ctx.go(`#/esya/${kept.id}`);
  });
}

export async function item(ctx) {
  const path = `/items/${ctx.id}`;
  const [data, rooms, overview, refs, first] = await Promise.all([
    ctx.api(path + "/whereabouts"), roomCatalog(ctx.api), ctx.api("/items/overview"),
    ctx.api(path + "/references"), ctx.api(path + "/sightings?limit=21&offset=0"),
  ]);
  const { item, last_seen: last, most_frequent: frequent } = data;
  ctx.title.textContent = item.name;
  const type = itemType(item.detector_prompt);
  const icon = type === "book" ? bookSpine(false) : objectDrawing(type, item.name);
  const heading = el("div", "heading", el("div", "item-heading", icon, ctx.title));
  const actions = group();
  heading.append(actions);
  ctx.page.append(link("Eşyalarım", "#/"), heading);
  const row = overview.find(row => row.item.id === item.id);
  if (rooms.length) {
    const report = manual(ctx, rooms, last);
    actions.append(panelButton("Konum bildir", report, "primary"));
    ctx.page.append(report);
  } else actions.append(link("İlk odanı ekle", "#/odalar"));
  if (row) {
    const edit = itemEditor(ctx, rooms, overview, row);
    actions.append(panelButton("Düzenle", edit));
    ctx.page.append(edit);
    const merge = mergeForm(ctx, item, overview);
    if (merge) {
      actions.append(panelButton("Birleştir", merge));
      ctx.page.append(merge);
    }
  }
  ctx.page.append(last ? lastPlace(item.name, last) : hint("Bu eşyanın bilinen bir konumu yok."));
  ctx.page.append(historyList(ctx, path + "/sightings", item.name, first));
  if (frequent.length) {
    ctx.page.append(section("En sık görüldüğü yerler", ...frequent.map(place =>
      el("div", "row", el("div", "grow", place.title, hint(place.room_name)), el("strong", "", `${place.count} kez`)))));
  }
  ctx.page.append(references(ctx, path + "/references", refs),
    deleteButton(ctx, "Eşyayı sil", `“${item.name}” silinsin mi?`, path, () => ctx.go("#/")));
}
