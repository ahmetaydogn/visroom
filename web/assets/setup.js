import { checkFile, Feedback, mediaKind, message, photos, poll, videos } from "./api.js";
import {
  button, editor, el, field, fold, group, hint, input, link, previewImage, select, status, wait, whileDisabled,
} from "./dom.js";
import { largeModel, nameInput, setupNote } from "./forms.js";
import { bytes, uploadLimits } from "./format.js";
import { mediaDrawing, svg } from "./drawings.js";
import { drawSetup } from "./scene.js";
import { active } from "./scans.js";

const start = "#/odalar/kur";
const confirmation = "Yalnızca onayladıkların kaydedilir.";
const target = roomId => roomId ? `#/odalar/${roomId}` : "#/odalar";
const restart = roomId => roomId ? `${start}?room_id=${roomId}` : start;

export function setupRoute(hash) {
  const match = /^#\/odalar\/kur(?:\/([a-f0-9]{32})|\?room_id=([1-9]\d*))?$/.exec(hash);
  if (!match || (match[2] && !Number.isSafeInteger(Number(match[2])))) return null;
  return { draftId: match[1], roomId: Number(match[2]) || null };
}

function remember(state) {
  try {
    history.replaceState(state, "");
    return true;
  } catch {
    // Geçmişe yazma sınırı kayıt veya iptal sonrası yönlendirmeyi engellemesin.
    return false;
  }
}

export function validateSetupFiles(files, status) {
  const count = files.filter(file => mediaKind(file, "images") === "video").length;
  if (count && count !== files.length) {
    throw new Feedback("Fotoğraf ve videoyu birlikte seçemezsin. 1–3 fotoğraf veya bir video seç.", "images");
  }
  if (count > 1) throw new Feedback("Yalnızca bir video seçebilirsin.", "images");
  if (!files.length || files.length > 3) throw new Feedback("1–3 fotoğraf veya bir video seç.", "images");
  const limit = count ? status?.video_max_upload_bytes : status?.max_upload_bytes;
  for (const file of files) checkFile(file, limit, "images");
  return count ? "video" : "images";
}

function setupPrivacy(status) {
  if (!status) return "Öneri denetimi ayarı bekleniyor.";
  if (!status.setup_check_enabled) return (status.setup_note_enabled ? "Yazılı veya sözlü not kullanmazsan mobilya" : "Mobilya") +
    " ve eşyalar bu bilgisayarda bulunur. " + confirmation;
  const service = status.item_vlm_enabled
    ? "ayrı bir bulut hizmetine gönderilir. Hata olursa aynı kesit ana bulut hizmetine gider."
    : "bulut hizmetine gönderilir.";
  return "Önerileri bul dediğinde fotoğraf veya video karesinden alınan her öneri kesiti ve türü " +
    "onaydan önce " + service + " Video dosyan bu bilgisayarda kalır. " + confirmation;
}

function uploader(ctx, room) {
  const name = nameInput(room?.name);
  const note = setupNote(ctx);
  name.readOnly = !!room;
  const picker = input("images", "", { type: "file", accept: photos + "," + videos, multiple: true });
  const drop = field("1–3 fotoğraf veya bir video seç ya da buraya bırak", picker, true);
  drop.classList.add("drop");
  const previews = el("div", "setup-photos");
  const info = status();
  drop.append(ctx.notice(uploadLimits), previews, info);
  const selected = new Map();
  ctx.signal.addEventListener("abort", () => {
    for (const url of selected.values()) if (url) URL.revokeObjectURL(url);
  }, { once: true });

  function add(files) {
    let video;
    try {
      video = validateSetupFiles([...selected.keys(), ...files], ctx.status) === "video";
    } catch (error) {
      info.textContent = message(error);
      return;
    }
    for (const file of files) {
      const url = video ? null : URL.createObjectURL(file);
      selected.set(file, url);
      const remove = button("Çıkar", () => {
        if (url) URL.revokeObjectURL(url);
        selected.delete(file);
        note.selectVideo(false);
        tile.remove();
        info.textContent = selected.size ? `${selected.size} fotoğraf seçildi.` : "Seçim kaldırıldı.";
        picker.focus();
      });
      remove.setAttribute("aria-label", file.name + " dosyasını çıkar");
      const tile = el("div", video ? "setup-video" : "");
      if (video) {
        tile.append(el("span", "preview", mediaDrawing("video")), el("small", "", `${file.name} · ${bytes(file.size)}`));
      } else {
        const image = el("img");
        image.alt = "";
        image.onerror = () => image.replaceWith(hint("Önizleme yüklemeden sonra hazır olacak."));
        image.src = url;
        tile.append(image, el("small", "", file.name));
      }
      tile.append(remove);
      previews.append(tile);
    }
    note.selectVideo(video);
    info.textContent = video ? "Bir video seçildi." : `${selected.size} fotoğraf seçildi.`;
  }
  picker.onchange = () => {
    if (picker.files.length) add([...picker.files]);
    picker.value = "";
  };
  drop.ondragover = event => {
    event.preventDefault();
    drop.classList.add("hover");
  };
  drop.ondragleave = () => drop.classList.remove("hover");
  drop.ondrop = event => {
    event.preventDefault();
    drop.classList.remove("hover");
    add([...event.dataTransfer.files]);
  };
  return editor("Önerileri bul", [field("Oda adı", name, true), drop, note.row, ctx.notice(setupPrivacy)], async output => {
    if (!name.value.trim()) throw new Feedback("Odaya bir ad ver.", "name");
    const key = validateSetupFiles([...selected.keys()], ctx.status);
    const body = new FormData();
    body.append(room ? "room_id" : "room_name", room?.id ?? name.value.trim());
    const text = note.read();
    if (text) body.append("note", text);
    if (key === "video" && note.useSpeech()) body.append("use_speech", "true");
    for (const file of selected.keys()) body.append(key, file);
    output.textContent = key === "video" ? "Video yükleniyor…" : "Fotoğraflar yükleniyor…";
    const draft = await ctx.api("/room-drafts", body);
    ctx.go(`${start}/${draft.id}`);
  });
}

// Her fotoğraf için tek bir katman. Koordinatlar özgün fotoğrafa göre yüzde,
// numara ve dokunma alanı ekran pikseli cinsinden kalır.
export function boxGeometry([x1, y1, x2, y2], { width, height }) {
  return {
    x: 100 * x1 / width + "%", y: 100 * y1 / height + "%",
    width: 100 * (x2 - x1) / width + "%", height: 100 * (y2 - y1) / height + "%",
  };
}

const touchSize = 44;

// Her rozet kutunun üst kenarına yakın boş bir yer alır. Dikey fotoğrafta
// dokunma alanlarını ayırmak için önce sağ ve soldaki boşluğu kullan.
export function placeBadges(points, width, height, boardWidth = width) {
  if (!points.length || width <= 0 || height <= 0) return [];
  const step = [touchSize, 36, 30, 24].find(size =>
    Math.floor(boardWidth / size) * Math.floor(height / size) >= points.length) ?? 24;
  const rows = Math.max(1, Math.floor(height / step));
  const span = Math.max(width, Math.ceil(points.length / rows) * step);
  const columns = Math.floor(span / step);
  const slots = Array.from({ length: columns * rows }, (_, i) => ({
    x: (width - span) / 2 + (i % columns + .5) * span / columns,
    y: (Math.floor(i / columns) + .5) * height / rows,
  }));
  return points.map(({ x, y }) => {
    const preferredY = y >= touchSize ? y - 28 : y + 28;
    // Bağlantı çizgisi rozetin altında kalacaksa bir sonraki yakın yeri yeğle.
    const score = p => (p.x - x) ** 2 + (p.y - preferredY) ** 2 +
      (Math.hypot(p.x - x, p.y - y) < 16 ? step ** 2 : 0);
    const best = slots.reduce((a, b) => score(a) <= score(b) ? a : b);
    slots.splice(slots.indexOf(best), 1);
    return best;
  });
}

function photoBoard(draft, signal) {
  const tabs = group();
  const board = el("div", "setup-board", tabs);
  const observer = new ResizeObserver(entries => {
    for (const { target, contentRect: { width, height } } of entries) {
      if (!width || !height) continue;
      const entry = frames.find(f => f.image === target);
      entry.layer.setAttribute("width", width);
      entry.layer.setAttribute("height", height);
      entry.size = [width, height];
      place(entry);
    }
  });
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  const used = new Set(draft.suggestions.map(s => s.photo_index));
  const frames = [];
  draft.photos.forEach((photo, index) => {
    if (!used.has(index)) return;
    const layer = svg("svg", { class: "setup-layer", width: 0, height: 0 });
    const outlines = svg("g", { "aria-hidden": "true" });
    layer.append(outlines);
    const title = `${draft.video ? "Kare" : "Fotoğraf"} ${index + 1}`;
    const image = previewImage(photo.preview_url, title, hint("Önizleme yüklenemedi."));
    const frame = el("div", "setup-frame", image, layer);
    const tab = button(title, () => show(index));
    if (draft.video || draft.photos.length > 1) tabs.append(tab);
    board.append(frame);
    observer.observe(image);
    frames.push({ index, layer, outlines, frame, image, tab, marks: [] });
  });

  function place({ marks, size }) {
    if (!size) return;
    const [width, height] = size;
    const shown = marks.filter(m => m.visible);
    const points = shown.map(({ x, y }) => ({ x: x * width, y: y * height }));
    placeBadges(points, width, height, board.clientWidth).forEach(({ x, y }, i) => {
      const { marker, line } = shown[i];
      marker.setAttribute("transform", `translate(${x} ${y})`);
      line.setAttribute("x2", x);
      line.setAttribute("y2", y);
    });
  }

  function show(index) {
    frames.forEach(({ frame, tab, index: i }) => {
      frame.hidden = index !== i;
      tab.setAttribute("aria-pressed", String(index === i));
    });
  }

  function mark(s, number, row, check) {
    const photo = draft.photos[s.photo_index];
    const entry = frames.find(f => f.index === s.photo_index);
    const { layer, outlines, marks } = entry;
    const geometry = boxGeometry(s.bbox, photo);
    const rect = svg("rect", { ...geometry, class: "outline", rx: 3 });
    const x = (s.bbox[0] + s.bbox[2]) / (2 * photo.width);
    const y = s.bbox[1] / photo.height;
    const line = svg("line", { x1: 100 * x + "%", y1: geometry.y });
    // Kutuların saydam içleri diğer rozetlerin dokunma alanını kapatmasın.
    const box = svg("g", { class: "proposal box " + s.category });
    box.append(rect, line);
    outlines.append(box);
    const label = svg("text", { y: 4, "text-anchor": "middle" });
    label.textContent = number;
    const marker = svg("g", { role: "button", tabindex: 0, "aria-label": `${number}. ${s.name} satırına git`,
      class: "proposal " + s.category });
    marker.append(svg("rect", { x: -22, y: -22, width: touchSize, height: touchSize, fill: "transparent" }),
      svg("circle", { r: 11 }), label);
    layer.append(marker);
    const badge = { marker, line, x, y, visible: true };
    marks.push(badge);
    function toggle(key, value) {
      box.classList.toggle(key, value);
      marker.classList.toggle(key, value);
    }
    const focus = () => {
      check.focus({ preventScroll: true });
      row.scrollIntoView({ block: "center" });
    };
    box.onclick = marker.onclick = focus;
    marker.onfocus = marker.onmouseenter = () => box.classList.add("pointed");
    marker.onblur = marker.onmouseleave = () => box.classList.remove("pointed");
    marker.onkeydown = event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        focus();
      }
    };
    row.addEventListener("focusin", () => {
      show(s.photo_index);
      toggle("highlight", true);
    });
    row.addEventListener("focusout", () => toggle("highlight", false));
    return (checked, visible = true) => {
      toggle("muted", !checked);
      if (badge.visible === visible) return;
      badge.visible = visible;
      toggle("gone", !visible);
      place(entry);
      // Karede yalnızca elenenler varsa düğmesi de açıklamasız kalır.
      entry.tab.hidden = !marks.some(m => m.visible);
      const next = entry.tab.hidden && !entry.frame.hidden && frames.find(f => !f.tab.hidden);
      if (next) show(next.index);
    };
  }
  show(draft.suggestions[0].photo_index);
  return { board, mark };
}

export function selectionBody(roomId, name, scan, choices, largeModel = false) {
  const body = { ...(roomId ? { room_id: roomId } : { room_name: name.trim() }), anchors: [], items: [], scan };
  if (scan && largeModel) body.large_model = true;
  for (const { suggestion, checked, name, levels, itemId } of choices) {
    if (!checked) continue;
    const row = { key: suggestion.key, ...(itemId ? { item_id: itemId } : { name: name.trim() }) };
    if (suggestion.type === "shelf" && levels) row.shelf_levels = Number(levels);
    body[suggestion.category + "s"].push(row);
  }
  return body;
}

export function selectionLabel({ room_id, anchors, items }) {
  const references = items.filter(row => row.item_id).length;
  const counts = [[anchors.length, "mobilya"], [items.length - references, "yeni eşya"], [references, "referans"]]
    .filter(([count]) => count).map(([count, label]) => `${count} ${label}`);
  const action = room_id ? "Odaya ekle" : "Odayı kur";
  return counts.length ? action + ": " + counts.join(", ") : action;
}

function choice(s, number, mark, saved, video, twinAnchors = false) {
  const check = input("select-" + s.key, "", {
    type: "checkbox", checked: saved?.checked ?? (s.check !== "doubt" && s.selected), autocomplete: "off",
  });
  check.setAttribute("aria-label", `${number}. ${s.name} seç`);
  const image = previewImage(s.image_url, "", el("span", "", "—"));
  const name = nameInput(saved?.name ?? s.name, s.category === "item" ? 200 : 120);
  const title = `${number}. ${s.name}`;
  const fields = el("div", "proposal-fields");
  const nameField = field(s.similar_items.length ? "Yeni eşyanın adı" : title, name);
  let target;
  const count = hint("");
  if (s.similar_items.length) {
    const options = s.similar_items.map(item => [item.id, `“${item.name}” eşyama referans ekle`]);
    options.push(["", "Yeni eşya olarak ekle"]);
    target = select("item_id", options, saved?.itemId === null ? "" : saved?.itemId ?? options[0][0]);
    target.autocomplete = "off";
    fields.append(field(title, target), count);
  }
  fields.append(nameField);
  if (s.note === "mine") fields.append(hint("Notundan eklendi."));
  if (s.note === "other") fields.append(hint(s.category === "item"
    ? "Notunda başkasının olduğunu yazdın." : "Notunda başkasının olduğunu yazdın. Konum tariflerinde kullanılabilir."));
  if (s.note === "skip") fields.append(hint("Notunda eklenmesini istemedin."));
  if (s.check === "doubt") fields.append(hint(`Denetim: Bu, ${s.name} olmayabilir. Fotoğrafa bak.`));
  if (s.renamed_from) fields.append(hint(`Denetim: ${s.renamed_from} değil, ${s.name} gibi görünüyor. Fotoğrafa bak.`));
  const levels = input("shelf_levels", "İsteğe bağlı", { type: "number", min: 1, value: saved?.levels ?? "" });
  if (s.type === "shelf") fields.append(field("Raf sayısı", levels));
  if (s.seen_count > 1) {
    const kind = s.name === "TV ünitesi" ? s.name : s.name.toLocaleLowerCase("tr");
    const where = (s.seen_photo_index == null ? "Bu" : `${s.seen_photo_index + 1}.`) +
      (video ? " karede" : " fotoğrafta");
    const rule = twinAnchors && s.category === "anchor"
      ? "İkisini de eklemek için notunda veya konuşmanda ikisini de adıyla söyle."
      : "Şimdilik biri eklenebilir.";
    fields.append(hint(`${where} ${s.seen_count} ${kind} görünüyor. ${rule}`));
  }
  const row = el("div", "proposal-row " + s.category, el("label", "pick", check, image), fields);
  const setSelected = mark(s, number, row, check);
  function read(index, visible = true) {
    const key = `${s.category}s.${index}`;
    name.name = key + ".name";
    levels.name = key + ".shelf_levels";
    const itemId = Number(target?.value) || null;
    if (target) {
      target.name = check.checked ? key + ".item_id" : "";
      const existing = s.similar_items.find(item => item.id === itemId);
      count.hidden = !existing;
      count.textContent = existing ? `“${existing.name}” için ${existing.reference_count} kayıtlı referans` : "";
    }
    nameField.hidden = !!itemId;
    name.disabled = !check.checked || !!itemId;
    levels.disabled = !check.checked;
    setSelected(check.checked, visible || check.checked);
    return { suggestion: s, checked: check.checked, name: name.value, levels: levels.value, itemId };
  }
  return { row, read, category: s.category, rejected: rejected(s) };
}

// 200 odada denetimin reddettiği 48 eşyanın yalnızca biri kesin doğruydu. Reddedilen mobilyaların yarısı ise yanlış adla
// gösterilen gerçek mobilyaydı, onlar listede kalır. Kullanıcının notunda geçen eşyayı da gizleme.
const rejected = s => s.category === "item" && s.check === "doubt" && !s.note;

function review(ctx, draft, existing, cancel) {
  const saved = history.state?.draftId === draft.id ? history.state : null;
  const room = nameInput(saved?.room ?? draft.room_name);
  room.readOnly = !!draft.room_id;
  // Satırlar, kutu numaraları ve ilk görünen kare aynı sırayı kullansın.
  const order = s => (s.category === "item" ? 4 : 0) + (s.note ? 0 : 2) + Number(s.check === "doubt");
  draft = { ...draft, suggestions: [...draft.suggestions].sort((a, b) => order(a) - order(b)) };
  const { board, mark } = draft.suggestions.length ? photoBoard(draft, ctx.signal) : {};
  const rows = draft.suggestions.map((s, i) =>
    choice(s, i + 1, mark, saved?.choices?.[s.key], draft.video, Boolean(ctx.status?.twin_anchors_enabled)));
  const list = el("div", "proposal-list");
  for (const category of ["anchor", "item"]) {
    const subset = rows.filter(row => row.category === category);
    if (!subset.length) continue;
    list.append(category === "anchor" ? el("h3", "anchor-name", "Mobilyalar") : el("h3", "item-name", "Senin mi?"));
    if (category === "item") list.append(hint("Yalnızca takip etmek istediğin eşyaları işaretle. Kesitleri referans olarak saklanır."));
    list.append(...subset.filter(r => !r.rejected).map(r => r.row));
  }
  const dropped = rows.filter(r => r.rejected);
  const eliminated = fold(`Elenenler (${dropped.length})`,
    hint("Denetim bunların yanlış tanındığını düşünüyor. Seninse işaretleyebilirsin."), ...dropped.map(r => r.row));
  eliminated.open = draft.suggestions.some(s => rejected(s) && saved?.choices?.[s.key]?.checked);
  if (dropped.length) list.append(eliminated);
  const scan = input("scan", "", { type: "checkbox", checked: saved?.scan ?? true, autocomplete: "off" });
  const privacy = ctx.privacy(true);
  const large = largeModel(ctx);
  const largeRow = el("div", "", large.row);
  const scene = el("div");
  const output = status();
  const submit = el("button", "primary");
  const form = el("form", "setup-review",
    field("Oda adı", room), rows.length
      ? hint("Numaraya dokunarak öneriye git. Adları değiştirebilir, istemediklerinin işaretini kaldırabilirsin.")
      : hint("Yeni mobilya veya eşya bulunamadı. Odayı yine de tarayabilirsin."),
    rows.length ? el("div", "setup-grid", board, list) : null,
    el("section", "", el("h2", "", "Odan böyle görünecek"), scene),
    el("label", "pick", scan, (draft.room_id ? "Onaydan" : "Kurduktan") +
      (draft.video ? " sonra bu videoyu tara" : " sonra bu fotoğrafları tara")), largeRow, privacy,
    group(submit, cancel), output);

  function update() {
    const counts = { anchor: 0, item: 0 };
    const choices = rows.map(row => {
      const value = row.read(counts[row.category], !row.rejected || eliminated.open);
      if (value.checked) counts[row.category]++;
      return value;
    });
    if (!remember({
      draftId: draft.id, room: room.value, scan: scan.checked,
      choices: Object.fromEntries(choices.map(({ suggestion, ...edit }) => [suggestion.key, edit])),
    })) {
      output.textContent = "Tarayıcı seçimlerini saklayamadı. Yenilersen son değişiklikler kaybolabilir.";
    }
    const anchors = [...existing], items = new Map();
    for (const { checked, suggestion: s, name, levels, itemId } of choices) {
      if (!checked) continue;
      const target = s.similar_items.find(item => item.id === itemId);
      const obj = { id: itemId ?? s.key, type: s.type, detector_prompt: s.detector_prompt, name: target?.name || name.trim() || s.name };
      if (s.category === "item") items.set(obj.id, obj);
      else anchors.push({ ...obj, shelf_levels: Number(levels) || null });
    }
    scene.replaceChildren(drawSetup(anchors, [...items.values()]));
    largeRow.hidden = !scan.checked;
    privacy.hidden = !scan.checked || large.checked();
    const body = selectionBody(draft.room_id, room.value, scan.checked, choices, large.checked());
    const empty = draft.room_id && !body.anchors.length && !body.items.length;
    submit.textContent = empty && body.scan ? "Yalnızca tara" : selectionLabel(body);
    return body;
  }
  update();
  form.oninput = update;
  eliminated.ontoggle = update;
  // Ad veya raf sayısı yazarken Enter ile yanlışlıkla kayıt ve tarama başlatma.
  form.onkeydown = event => {
    if (event.key === "Enter" && event.target.tagName === "INPUT" && !event.isComposing) event.preventDefault();
  };
  form.onsubmit = event => {
    event.preventDefault();
    if (event.submitter !== submit) return;
    return whileDisabled(submit, output, async () => {
      const body = update();
      if (!draft.room_id && !body.anchors.length) throw new Feedback("Yeni oda için en az bir mobilya seç.");
      if ((draft.note || draft.use_speech) && !body.scan && !body.anchors.length && !body.items.length) {
        throw new Feedback("Bir öneri seç veya taramayı aç.");
      }
      output.textContent = "Seçtiklerin kaydediliyor…";
      let result;
      form.inert = true;
      try {
        result = await ctx.api(`/room-drafts/${draft.id}/confirm`, body);
      } finally {
        form.inert = false;
      }
      remember(null);
      ctx.selectRoom(result.room_id);
      ctx.go("#/", { focusRoom: result.room_id });
    }, form);
  };
  return form;
}

export async function setup(ctx) {
  const { roomId, draftId } = ctx.id;
  if (!draftId) {
    const room = roomId && (await ctx.api("/rooms")).find(r => r.id === roomId);
    if (roomId && !room) throw new Feedback("Oda bulunamadı.");
    ctx.title.textContent = room ? "Fotoğraf veya videodan ekle" : "Fotoğraf veya videodan oda kur";
    ctx.page.append(link("Geri dön", target(roomId)), ctx.title, hint("1 / 3 · Oda ve çekim"), uploader(ctx, room));
    return;
  }
  const path = `/room-drafts/${draftId}`;
  let draft;
  try {
    draft = await ctx.api(path);
  } catch (error) {
    if (error.status !== 404) throw error;
    ctx.title.textContent = "Taslak bulunamadı";
    ctx.page.append(ctx.title, hint("Taslak onaylanmış, iptal edilmiş veya süresi dolmuş olabilir."),
      link("Yeni taslak aç", start), link("Odalar", "#/odalar"));
    return;
  }
  ctx.title.textContent = draft.room_name || "Fotoğraf veya videodan oda kur";
  const step = status();
  const content = el("div");
  const output = status();
  const cancel = button("İptal et", () => whileDisabled(cancel, output, async () => {
    await ctx.api(path, null, "DELETE");
    remember(null);
    ctx.go(target(draft.room_id));
  }), "quiet");
  const summary = el("div");
  ctx.page.append(ctx.title, step, hint(confirmation), summary, content, output);
  function fallback(text) {
    content.replaceChildren(hint(text), group(link("Başka bir çekim dene", restart(draft.room_id), "action"),
      link("Elle ekle", target(draft.room_id)), cancel));
  }
  async function display(next) {
    draft = next;
    if (draft.note || draft.use_speech) {
      summary.replaceChildren();
      if (draft.note) summary.append(el("p", "", el("strong", "", "Notun"), " · " + draft.note));
      if (draft.use_speech && draft.status === "done") {
        const content = draft.speech_failed ? hint("Konuşmanı yazıya dökemedim.") :
          !draft.speech?.length ? hint("Videoda anlaşılır bir konuşma bulamadım.") :
            el("ul", "", ...draft.speech.map(s => el("li", "", `${Math.round(s.start)}. sn · ${s.text}`)));
        const heard = fold("Duyduklarım", content);
        heard.open = !!draft.speech_failed || !draft.speech?.length;
        summary.append(heard);
      }
      if (draft.note_failed) summary.append(hint("Notunu işleyemedim. Önerileri elle düzenleyebilirsin."));
      if (draft.note_missing?.length) {
        const limit = ctx.status?.twin_anchors_enabled
          ? "Aynı türden iki mobilya, biri senin biri başkasınınsa eklenebiliyor."
          : "Bir odaya aynı türden ikinci mobilyayı da şimdilik ekleyemiyorum.";
        summary.append(hint(
          `Notunda geçen ama ekleyemediklerim: ${draft.note_missing.join(", ")}. Görüntüde bulamamış olabilirim. ${limit}`));
      }
    }
    if (active(draft)) {
      step.textContent = draft.video && !draft.photos.length ? "2 / 3 · Videodan en net kareler seçiliyor…" :
        draft.status === "queued" ? "2 / 3 · Sırada" : "2 / 3 · Öneriler hazırlanıyor…";
      return;
    }
    if (draft.status !== "done") {
      step.textContent = draft.stalled ? "Öneriler 30 dakikadır bekliyor." : "Öneriler hazırlanamadı.";
      fallback(draft.stalled ? "İşleyiciyi kontrol et." : draft.error || "Başka bir çekim dene.");
      content.append(button("Durumu yenile", ctx.reload));
      return;
    }
    step.textContent = "3 / 3 · Önerileri gözden geçir";
    if (!draft.suggestions.length && !(draft.room_id && (draft.note || draft.use_speech))) {
      fallback("Yeni mobilya veya eşya bulunamadı. Odayı başka bir açıdan çekmeyi dene veya elle ekle.");
      return;
    }
    if (!draft.room_id && !draft.suggestions.some(s => s.category === "anchor")) {
      fallback("Yeni oda için en az bir mobilya gerekiyor. Mobilyaları bütünüyle gösteren bir çekim dene veya elle ekle.");
      return;
    }
    const existing = draft.room_id ? await ctx.api(`/rooms/${draft.room_id}/anchors`) : [];
    content.replaceChildren(review(ctx, draft, existing, cancel));
  }
  if (active(draft)) {
    content.append(ctx.notice(s => !s ? "İşleyici durumu bekleniyor." :
      !s.redis_ok ? "İş kuyruğuna ulaşılamıyor." : !s.workers ? "İşleyici çalışmıyor. Öneriler bekliyor." :
        "Bu sayfayı yenilesen de taslağına dönebilirsin."), cancel);
    await display(draft);
    poll(async () => {
      const next = await ctx.api(path);
      await display(next);
      return next;
    }, active, () => wait(ctx.signal, 2000), 901).catch(error => {
      if (!ctx.signal.aborted) {
        output.textContent = message(error);
        content.append(button("Durumu yenile", ctx.reload));
      }
    });
  } else await display(draft);
}
