import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { readFileSync } from "node:fs";
import { drawSetup, focusRoomHeading, locate, roomScene } from "../../web/assets/scene.js";
import {
  ageLabel, answerSummary, deletionLines, imageAllowed, localScan, parseStackTitles, privacy, scanError, scanLabel, scanTitle,
  time, uploadLimits, visualProvider,
} from "../../web/assets/format.js";
import {
  anchorKinds, anchorType, groupPlaces, itemKinds, itemType, riserLevels, shelfLevel, surfaceKinds, windowSlot,
} from "../../web/assets/places.js";
import { Feedback, mapErrors, message, poll, removeRecord, request, scanUpload } from "../../web/assets/api.js";
import { changes, itemEditor } from "../../web/assets/forms.js";
import { showError, whileDisabled, wait } from "../../web/assets/dom.js";
import { active, scanRooms, scans, stateLabel } from "../../web/assets/scans.js";
import { bookSelection } from "../../web/assets/books.js";
import { resultText, scan } from "../../web/assets/scan.js";
import {
  boxGeometry, placeBadges, selectionBody, selectionLabel, setup, setupRoute, validateSetupFiles,
} from "../../web/assets/setup.js";
import { front, objectDrawing } from "../../web/assets/drawings.js";
import { sendVoice } from "../../web/assets/voice.js";
import { followScans, preserveRoom } from "../../web/assets/home.js";
import { lastPlace, mergeForm } from "../../web/assets/item.js";
import "../../web/assets/rooms.js";
import "../../web/assets/room.js";

test("Yalnızca birden başlayan kesintisiz sıra numaraları çıkarılır", () => {
  assert.deepEqual(parseStackTitles(" 1. İnce Memed\n\n 2) Nutuk \r\n"), ["İnce Memed", "Nutuk"]);
  for (const titles of [["2. Dünya Savaşı"], ["1. Bölüm"], ["1. A", "3. B"], ["1. A", "B"], ["2) A", "1) B"]]) {
    assert.deepEqual(parseStackTitles(titles.join("\n")), titles);
  }
  assert.deepEqual(parseStackTitles(" \n"), []);
});

test("Türler tam istemle seçilir, eşanlamlılar ve elle giriş korunur", () => {
  for (const [, prompt, type] of itemKinds) assert.equal(itemType(prompt), type);
  for (const [, prompt, type] of [...anchorKinds, ...surfaceKinds]) assert.equal(anchorType({ detector_prompt: prompt }), type);
  assert.equal(itemType("something, OPEN NOTEBOOK"), "notebook");
  assert.equal(itemType("earbuds case"), "case");
  assert.equal(itemType("unlisted"), "tag");
  assert.equal(anchorType({ detector_prompt: "unlisted" }), "surface");
  assert.equal(anchorType({ detector_prompt: "cabinet", shelf_levels: 4 }), "shelf");
  assert.equal(anchorType({ detector_prompt: "shelving unit" }), "shelf");
  assert.equal(anchorType({ detector_prompt: "coffee table" }), "coffeetable");
  assert.equal(anchorType({ detector_prompt: "media console" }), "tvstand");
  assert.equal(anchorType({ detector_prompt: "tv cabinet" }), "tvstand");
  for (const [label, expected] of [["Termos", "thermos, bottle, water bottle"], ["Defter", "open notebook"],
    ["Sehpa", "stool"], ["Orta sehpa", "coffee table"], ["Kitaplık", "bookshelf, shelving unit"],
    ["Komodin", "nightstand, dresser, cabinet"]]) {
    assert.equal([...itemKinds, ...anchorKinds].find(([name]) => name === label)[1], expected);
  }
});

const shelf = { id: 3, name: "Kitaplık", detector_prompt: "bookshelf", shelf_levels: 4 };
const rooms = [
  { id: 1, name: "Salon", anchors: [{ id: 1, detector_prompt: "chair" }, { id: 2, detector_prompt: "desk" }] },
  { id: 2, name: "Oda", anchors: [shelf] },
];
const row = (id, anchor_id, relation, text) => ({
  item: { id, name: "Eşya " + id },
  last_seen: relation ? { anchor_id, relation, text } : null,
});
const inside = (id, n) => ({
  item: { id, name: "Kitap " + id },
  last_seen: { anchor_id: 3, relation: "inside", shelf_level: n },
});

test("İlişkiler doğru mobilyaya yerleşir, boşlar ve görülmeyenler sona kalır", () => {
  const list = [row(1, 2, "on"), row(2, 2, "under"), row(3, 2, "next_to"), row(4, 2, "near"), row(5)];
  const { scenes, unseen } = groupPlaces(rooms, list, []);
  const [desk, chair] = scenes[0].blocks;
  assert.equal(desk.type, "desk");
  assert.equal(desk.top[0].rows[0], list[0]);
  assert.equal(desk.under[0].rows[0], list[1]);
  assert.deepEqual(desk.side.map(group => group.rows[0]), list.slice(2, 4));
  assert.equal(chair.count, 0);
  assert.deepEqual(unseen, [list[4]]);
});

test("Üst raf önce, boş raflar yerinde, katı belirsizler ayrı ve yığın üstten alta", () => {
  const stacks = [{ id: 1, members: [{ item_id: 1, position: 3 }, { item_id: 2, position: 1 }, { item_id: 3, position: 2 }] }];
  const list = [inside(1, 4), inside(2, 4), inside(3, 1), inside(4, 9), row(5, 3, "inside", "Kitaplık içinde")];
  const block = groupPlaces(rooms, list, stacks).scenes[1].blocks[0];
  assert.deepEqual(block.shelves.map(s => s.level), [4, 3, 2, 1, null]);
  assert.deepEqual(block.shelves[0].groups[0].rows, [list[1], list[0]]);
  assert.equal(block.shelves[1].groups.length, 0);
  assert.deepEqual(block.shelves[3].groups[0].rows, [list[2]]);
  assert.equal(block.shelves[4].groups.length, 2);
  assert.equal(shelfLevel({ text: "Kitaplık içinde, alttan 1. raf yanında" }, shelf), null);
  assert.equal(shelfLevel({ text: "Kitaplık, alttan 2. raf" }, shelf), null);
  assert.equal(shelfLevel({ shelf_level: 1, text: "Kitaplık, alttan 2. raf" }, shelf), 1);
  for (const level of [0, 5, 2.5, "3", null]) assert.equal(shelfLevel({ shelf_level: level }, shelf), null);
});

test("Yalnızca yüzeye sığmayan üst sıralara birer yükseltici eklenir", () => {
  assert.deepEqual(riserLevels([]), []);
  assert.deepEqual(riserLevels([92, 92, 92, 92, 92]), []);
  assert.deepEqual(riserLevels([72, 72.25, 154, 154, 154]), [72]);
  assert.deepEqual(riserLevels([45, 90, 135, 135]), [45, 90]);
});

test("Pencere yalnızca kitaplıkla aynı sıradaki yeterli tek bir boşluğa sığar", () => {
  const shelf = { shelf: true, top: 10, width: 360, height: 0 };
  const slot = { top: 10, width: 168, height: 108 };
  const find = (...spaces) => windowSlot(spaces, 168, 108);
  assert.equal(find(slot), -1);
  assert.equal(find(shelf, { ...slot, height: 107 }, { ...slot, width: 167 }, { ...slot, top: 400 }), -1);
  assert.equal(find(shelf, slot), 1);
  assert.equal(find(slot, shelf, { ...slot, width: 350 }), 2);
});

test("Yüz eşya aynı yüzeyde tek kez yer alır", () => {
  const rows = Array.from({ length: 100 }, (_, i) => row(i + 1, 2, "on"));
  const { scenes } = groupPlaces(rooms, rows, []);
  assert.deepEqual(scenes[0].blocks[0].top.flatMap(group => group.rows), rows);
});

test("Saat yerel gün sınırına, eskilik yedi günlük süreye göre hesaplanır", () => {
  const now = new Date(2026, 11, 23, 15);
  const at = (d, h, m) => new Date(2026, 11, d, h, m).toISOString();
  assert.equal(time(at(23, 14, 34), now), "bugün 14:34");
  assert.equal(time(at(22, 9, 30), now), "dün 09:30");
  assert.equal(time(at(21, 14, 34), now), "21 Aralık 14:34");
  assert.equal(time(new Date(2026, 11, 31, 22), new Date(2027, 0, 1)), "dün 22:00");
  assert.equal(ageLabel(at(16, 15, 1), now), "");
  assert.equal(ageLabel(at(16, 15, 0), now), "7 gün önce");
  assert.equal(ageLabel(at(14, 14, 0), now), "9 gün önce");
});

test("Silme metni yığın üyeliğini, gözlemi ve konumu ayırır", () => {
  assert.deepEqual(deletionLines({ anchors: 2, observations: 0, sightings: 4, references: 1, stacks: 3 }),
    ["2 mobilya", "4 konum kaydı", "1 referans fotoğrafı", "3 yığın üyeliği", "Boş kalan yığınlar da silinir."]);
  assert.deepEqual(deletionLines({ observations: 2 }), ["2 gözlem"]);
});

test("Bağlı kayıt varsa yalnızca ikinci onaydan sonra toplu silinir", async () => {
  for (const approveCount of [0, 1, 2]) {
    const paths = [];
    const counts = { sightings: 3 };
    const api = async (path, body, method) => {
      assert.equal(method, "DELETE");
      paths.push(path);
      if (paths.length === 1) throw Object.assign(new Feedback("Bağlı"), { counts });
    };
    let attempts = 0;
    const result = await removeRecord(api, "/items/2", async value => {
      assert.equal(value, attempts === 0 ? undefined : counts);
      return ++attempts <= approveCount;
    });
    assert.deepEqual(paths, ["/items/2", "/items/2?cascade=true"].slice(0, approveCount));
    assert.equal(result, approveCount === 2);
  }
});

test("Yalnızca izinli yerel görüntü yolları geçer", () => {
  for (const path of ["/items/2/references/9/image", "/observations/1/image", "/sightings/3/evidence"]) {
    assert.equal(imageAllowed(path), true);
    for (const bad of ["https://example.org" + path, "/" + path, path + "?x", path + "/..", path + "#", [path]]) {
      assert.equal(imageAllowed(bad), false);
    }
  }
});

test("Bulut, kapalı ve bilinmeyen durumlar ayrı anlatılır", () => {
  const s = { llm_provider: "openai_compat", vlm_provider: "openai_compat", vlm_enabled: false, vlm_missing_items_enabled: false };
  assert.equal(visualProvider(s), "off");
  assert.match(privacy(s, true), /bu bilgisayarda/);
  assert.match(privacy(s), /soru metnin ve konum bilgileri buluta/);
  s.vlm_missing_items_enabled = true;
  assert.match(privacy(s, true), /küçültülmüş tam görüntü/);
  assert.doesNotMatch(privacy(s, true), /kitap sırtı/);
  s.vlm_enabled = true;
  assert.match(privacy(s, true), /işaretli fotoğraf, video karesi veya kitap sırtı/);
  assert.match(privacy(s, true), /kitap sırtı metinleri.*temizlemek için buluta/);
  assert.doesNotMatch(privacy({ ...s, vlm_provider: "ollama" }, true), /buluta/);
  for (const scan of [false, true]) assert.doesNotMatch(privacy(null, scan), /bu bilgisayarda|bulut/);
});

test("Eşya hizmeti yalnızca bulut taramasında, etkin özelliklerle birlikte açıklanır", () => {
  const s = { llm_provider: "openai_compat", vlm_provider: "openai_compat", vlm_enabled: true,
    item_vlm_enabled: true, vlm_missing_items_enabled: true, vlm_reference_search_enabled: true };
  const text = privacy(s, true);
  assert.match(text, /Eşya soruları ayrı bir bulut hizmetine/);
  assert.match(text, /Ana hizmete kitap sırtı kırpımları, okunan metinler, bulunan eşyanın onayı.*yedek sorular gider/);
  assert.match(text, /işaretli fotoğraf.*küçültülmüş tam görüntü.*referans fotoğraflarından kesitler/);
  assert.match(text, /fotoğrafın tamamını kapsar.*Video dosyan bu bilgisayarda kalır/);
  assert.match(privacy({ ...s, surface_check_enabled: true }, true), /Ana hizmete eşyanın yerde.*işaretli fotoğraf.*yedek sorular gider/);
  assert.equal(privacy(s), privacy({ ...s, item_vlm_enabled: false }));
  assert.doesNotMatch(privacy({ ...s, item_vlm_enabled: false }, true), /ayrı bir bulut|yedek sorular/);
  assert.doesNotMatch(privacy({ ...s, vlm_provider: "ollama" }, true), /bulut/);
  s.vlm_enabled = false;
  assert.doesNotMatch(privacy(s, true), /kitap sırtı|işaretli fotoğraf/i);
  assert.match(privacy(s, true), /Ana hizmete bulunan eşyanın onayı.*yedek sorular gider/);
  assert.match(privacy({ ...s, vlm_reference_search_enabled: false }, true), /Yedek sorular ana hizmete gider/);
  s.vlm_missing_items_enabled = s.vlm_reference_search_enabled = false;
  assert.doesNotMatch(privacy(s, true), /bulut/);
});

test("Yalnızca referansla arama açıkken de buluta gönderilen görseller açıklanır", () => {
  const s = { vlm_provider: "openai_compat", vlm_enabled: false, vlm_missing_items_enabled: false };
  assert.doesNotMatch(privacy(s, true), /referans/);
  s.vlm_reference_search_enabled = true;
  assert.equal(visualProvider(s), "openai_compat");
  assert.match(privacy(s, true), /referans fotoğraflarından kesitler.*küçültülmüş tam görüntü/);
  assert.match(privacy(s, true), /fotoğrafın tamamını kapsar/);
  assert.doesNotMatch(privacy(s, true), /kitap sırtı|mobilya istemleri/);
});

test("Yükleme türü, oda ve bayt sınırları istekten önce denetlenir", () => {
  const status = { max_upload_bytes: 3, video_max_upload_bytes: 5 };
  for (const [file, path, key] of [
    [new File(["123"], "a.HEIC"), "/observations", "image"],
    [new File(["12345"], "a.MOV"), "/observations/video", "video"],
  ]) {
    const [target, body] = scanUpload(file, status, 7);
    assert.equal(target, path);
    assert.equal(body.get("room_id"), "7");
    assert.equal(body.get(key).name, file.name);
    assert.throws(() => scanUpload(file, status, 0), /oda/);
    assert.throws(() => scanUpload(file, null, 1), /sınırı/);
    assert.throws(() => scanUpload(new File(["123456"], file.name), status, 1), /sınırını/);
  }
  assert.throws(() => scanUpload(new File(["1"], "a.jpg.exe"), status, 1), /fotoğraf/);
});

test("Tarama başlığı gözlemin kaynağını anlatır", () => {
  assert.deepEqual(["photo", "video", "voice", "manual"].map(scanTitle), [
    "Fotoğraf taraması", "Video taraması", "Sesli konum notu", "Elle bildirim",
  ]);
});

test("Yer adı şeritte kalır, olgular ve ters sorgu listesi özetle tekrarlanmaz", () => {
  const facts = "- cüzdan: masa üstünde";
  const result = { evidences: [{ title: "Masanın üstünde" }], facts };
  for (const answer of [`(LLM'e ulaşılamadı: ConnectError) ${facts}`, facts.slice(2)]) {
    assert.equal(answerSummary({ ...result, answer }), "Dil modeline ulaşılamadı, kayıtlardan yanıtlandı.");
  }
  assert.equal(answerSummary({ ...result, answer: "Masanın üstünde şu eşyalar görünüyor: cüzdan." }), "");
  assert.equal(answerSummary({ ...result, answer: "Cüzdan burada.", quick: true }), "");
  assert.equal(answerSummary({ ...result, answer: "En çok masada görüldü." }), "En çok masada görüldü.");
  assert.equal(answerSummary({ answer: "Henüz görülmedi.", quick: true, evidences: [] }), "Henüz görülmedi.");
});

test("Alan hatası form sonunda yinelenmez, eşleşmeyen mesaj kaybolmaz", () => {
  const fields = new Set(["name", "where", "media"]);
  for (const [key, target] of [["name", "name"], ["text", "where"], ["image", "media"], ["video", "media"]]) {
    const error = new Feedback("Düzelt.", key);
    assert.deepEqual(mapErrors(error, fields), { fields: new Map([[target, "Düzelt."]]), general: "" });
    error.fields.audio = "Ses seç.";
    assert.equal(mapErrors(error, fields).general, "Ses seç.");
  }
  assert.equal(mapErrors(new Feedback("Genel hata"), fields).general, "Genel hata");
  assert.equal(mapErrors(new Feedback("Oda seç.", "room_id"), fields).general, "Oda seç.");
});

test("Belirsiz konumlar sayılmaz, yarıda kalmış işler izlenmez", () => {
  assert.match(resultText([{ relation: "on", anchor_id: 2 }, { relation: "near" }, { anchor_id: 1 }]),
    /^1 eşyanın konumu doğrulandı\. 2 eşya görüldü/);
  assert.equal(active({ status: "processing" }), true);
  const stalled = { status: "queued", stalled: true };
  assert.equal(active(stalled), false);
  assert.equal(stateLabel(stalled), "Yarıda kalmış");
  assert.doesNotMatch(scanError("RuntimeError('/secret')"), /RuntimeError|secret/);
});

test("İki geçici hatadan sonra başarı sayacı sıfırlanır, üç ardışık hatada takip durur", async () => {
  let i = 0;
  const tick = async () => {};
  const read = async () => {
    if (++i % 3 !== 0) throw new Feedback("Hata");
    return i;
  };
  await poll(read, n => n < 6, tick);
  assert.equal(i, 6);
  await assert.rejects(poll(async () => { i++; throw new Feedback("Hata"); }, active, tick), /Hata/);
  assert.equal(i, 9);
  await assert.rejects(poll(async () => ({}), () => true, tick, 2), /zaman aşımı/);
  const controller = new AbortController();
  const waiting = wait(controller.signal, 60000);
  controller.abort();
  await assert.rejects(waiting, { name: "AbortError" });
});

test("Aynı düğme beklerken yeniden göndermez, hata sonrası açılır", async () => {
  const button = { disabled: false };
  const output = {};
  let calls = 0;
  const run = () => whileDisabled(button, output, async () => { calls++; throw new Feedback("Olmadı"); });
  await Promise.all([run(), run()]);
  assert.equal(calls, 1);
  assert.equal(button.disabled, false);
  assert.equal(output.textContent, "Olmadı");
});

test("Kısmi düzenleme yalnızca değişen alanı ve açık raf kaldırmayı gönderir", () => {
  assert.deepEqual(changes(shelf, { name: shelf.name, shelf_levels: null }), { shelf_levels: null });
  assert.throws(() => changes(shelf, { name: shelf.name }), /değişiklik/);
});

test("422 ve etkin tarama hataları alanla eşleşir, ham ayrıntı sızmaz", async t => {
  const controller = new AbortController();
  const reply = t.mock.method(globalThis, "fetch", async () => Response.json({
    detail: [{ loc: ["body", "name"], msg: "secret", type: "missing" }],
  }, { status: 422 }));
  await assert.rejects(request(controller.signal, "/rooms", {}), error => {
    assert.equal(error.fields.name, "Bu alanı doldur.");
    assert.doesNotMatch(message(error), /secret/);
    return true;
  });
  reply.mock.mockImplementation(async () => Response.json({ detail: { code: "scan_active" } }, { status: 409 }));
  await assert.rejects(request(controller.signal, "/rooms/1", null, "DELETE"), /Tarama sürerken/);
  reply.mock.mockImplementation(async () => Response.json({ detail: "secret" }, { status: 500 }));
  await assert.rejects(request(controller.signal, "/rooms"), error => !message(error).includes("secret"));
});

test("Söylediğim oda seçeneğinde ve sesli soruda room_id gönderilmez", async () => {
  const calls = [];
  const ctx = { signal: new AbortController().signal, api: (path, form) => calls.push([path, form.get("room_id")]) };
  const file = new File(["ses"], "a.wav");
  await sendVoice(ctx, {}, file, null, true, "");
  await sendVoice(ctx, {}, file, null, false, "3");
  await sendVoice(ctx, {}, file, null, true, "3");
  assert.deepEqual(calls, [["/voice/note", null], ["/voice/ask", null], ["/voice/note", "3"]]);
});

// Bu sınamalar için yalnızca düğüm oluşturma, metin ve olaylar gerekiyor.
function stubDom(t) {
  class Element extends EventTarget {
    children = [];
    dataset = {};
    classList = {
      values: new Set(),
      add(key) { this.values.add(key); },
      remove(key) { this.values.delete(key); },
      toggle(key, yes) { if (yes) this.add(key); else this.remove(key); },
    };
    constructor(tag) { super(); this.tag = tag; }
    append(...nodes) {
      for (const node of nodes) if (node instanceof Element) node.parentNode = this;
      this.children.push(...nodes);
    }
    remove() { this.parentNode.children = this.parentNode.children.filter(node => node !== this); }
    prepend(...nodes) { this.children.unshift(...nodes); }
    replaceChildren(...nodes) { this.children = nodes; }
    scrollIntoView(options) { this.scrolled = true; this.scrollOptions = options; }
    set textContent(text) { this.children = [text]; }
    get textContent() { return this.children.map(child => child.textContent ?? child).join(""); }
    setAttribute(key, value) { this[key] = value; }
    removeAttribute(key) { delete this[key]; }
    focus(options) { this.focused = true; this.focusOptions = options; }
  }
  const old = { Node: globalThis.Node, document: globalThis.document };
  globalThis.Node = Element;
  globalThis.document = { createElement: tag => new Element(tag), createTextNode: () => new Element("text"),
    createElementNS: (_, tag) => new Element(tag) };
  t.after(() => {
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  return Element;
}

test("Oda taslağı adresi ve yerel fotoğraf yolları sıkı denetlenir", () => {
  const id = "af40".repeat(8);
  const base = "/room-drafts/" + id;
  assert.equal(setupRoute("#/odalar/kur").roomId, null);
  assert.equal(setupRoute("#/odalar/kur?room_id=12").roomId, 12);
  assert.equal(setupRoute("#/odalar/kur/" + id).draftId, id);
  for (const bad of ["/" + id + "a", "/../x", "/" + "z".repeat(32), "?room_id=-1", "?room_id=1e6"]) {
    assert.equal(setupRoute("#/odalar/kur" + bad), null);
  }
  for (const suffix of ["/photos/0", "/photos/2", "/photos/3", "/photos/9", "/photos/10", "/photos/19",
    "/photos/20", "/photos/33", "/suggestions/tvstand-1/image"]) {
    assert.equal(imageAllowed(base + suffix), true);
    assert.equal(imageAllowed("/" + base + suffix), false);
    assert.equal(imageAllowed(base + suffix + "?x"), false);
  }
  for (const suffix of ["/photos/34", "/photos/100", "/photos/00", "/photos/-1", "/photos/../0", "/suggestions/../image",
    "/suggestions/book-4/image"]) {
    assert.equal(imageAllowed(base + suffix), false);
  }
});

test("Oda kurulumu 1–3 fotoğrafı ayrı ayrı denetler, özgün kutuyu önizlemeye taşır", () => {
  const photo = new File(["1234"], "oda.HEIC");
  const status = { max_upload_bytes: 4, video_max_upload_bytes: 5 };
  assert.equal(validateSetupFiles([photo], status), "images");
  assert.equal(validateSetupFiles([photo, photo, photo], status), "images");
  for (const invalid of [[], [photo, photo, photo, photo], [new File(["v"], "v.exe")], [new File([], "x.jpg")]]) {
    assert.throws(() => validateSetupFiles(invalid, status), Feedback);
  }
  assert.throws(() => validateSetupFiles([photo], { max_upload_bytes: 3 }), Feedback);
  assert.deepEqual(boxGeometry([400, 300, 1200, 900], { width: 1600, height: 1200 }),
    { x: "25%", y: "25%", width: "50%", height: "50%" });
});

test("Kurulumda video sınırı fotoğraftan bağımsızdır, iki video ve karışık seçim reddedilir", () => {
  const status = { max_upload_bytes: 3, video_max_upload_bytes: 5 };
  const photo = new File(["123"], "oda.jpg");
  for (const suffix of [".MOV", ".mp4", ".webm", ".mkv", ".avi", ".m4v"]) {
    const clip = new File(["12345"], "oda" + suffix);
    assert.equal(validateSetupFiles([clip], status), "video");
    assert.throws(() => validateSetupFiles([clip, photo], status), /birlikte/);
    assert.throws(() => validateSetupFiles([clip, clip], status), /bir video/);
    assert.throws(() => validateSetupFiles([clip], null), /sınırı/);
    assert.throws(() => validateSetupFiles([new File(["123456"], clip.name)], status), /5 B/);
    assert.throws(() => validateSetupFiles([new File([], clip.name)], status), /Boş/);
  }
});

test("Yükleme ekranı denetim kesitlerinin onaydan önce nereye gittiğini açıklar", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  t.after(() => controller.abort());
  async function upload(status) {
    const page = new Element("main");
    await setup({ id: {}, page, title: new Element("h1"), signal: controller.signal,
      status, notice: format => format(status) });
    return tree(page).find(n => n.tag === "form").textContent;
  }
  assert.doesNotMatch(await upload(null), /bu bilgisayarda|bulut/);
  const s = { vlm_enabled: false, vlm_missing_items_enabled: false, vlm_provider: "openai_compat",
    setup_check_enabled: false, max_upload_bytes: 3, video_max_upload_bytes: 5, video_max_seconds: 20 };
  assert.match(await upload(s), /bu bilgisayarda bulunur/);
  assert.doesNotMatch(await upload(s), /bulut/);
  s.setup_check_enabled = true;
  assert.match(await upload(s), /fotoğraf veya video karesinden.*kesiti ve türü onaydan önce bulut hizmetine/);
  assert.equal(visualProvider(s), "openai_compat");
  assert.doesNotMatch(privacy(s, true), /bulut/);
  s.item_vlm_enabled = true;
  assert.match(await upload(s), /onaydan önce ayrı bir bulut hizmetine.*ana bulut hizmetine/);
});

test("Kurulum ve Tara aynı süreyi gösterir, bırakılan video önizlemesiz ve tek dosya olarak gönderilir", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  t.after(() => controller.abort());
  const status = { max_upload_bytes: 3, video_max_upload_bytes: 5, video_max_seconds: 12.5 };
  assert.doesNotMatch(uploadLimits(null), /saniye/);
  const ctx = {
    id: {}, page: new Element("main"), title: new Element("h1"), signal: controller.signal, status,
    notice: format => format(status), privacy: () => new Element("p"), go: path => calls.push(path),
    api: async (path, body) => {
      if (!body) return path === "/rooms" ? [{ id: 7, name: "Salon" }] : [];
      calls.push([path, body]);
      return { id: "abc" };
    },
  };
  const calls = [];
  const scanPage = new Element("main");
  await scans({ ...ctx, page: scanPage, title: new Element("h1") });
  await setup(ctx);
  for (const page of [scanPage, ctx.page]) {
    assert.match(page.textContent, /3 B, video en fazla 5 B\. Odayı yavaşça gez, mobilyalar bütün görünsün\. İlk 12,5 saniye işlenir\./);
  }
  assert.equal(ctx.title.textContent, "Fotoğraf veya videodan oda kur");
  const find = fn => tree(ctx.page).find(fn);
  const picker = find(n => n.type === "file");
  assert.ok(picker.multiple && picker.accept.includes(".mp4") && picker.accept.includes(".heic"));
  const drop = (...files) => picker.parentNode.ondrop({ preventDefault() {}, dataTransfer: { files } });
  const photo = new File(["123"], "oda.jpg");
  const clip = new File(["12345"], "oda.MOV");
  const create = t.mock.method(URL, "createObjectURL", () => "blob:yerel");
  const revoke = t.mock.method(URL, "revokeObjectURL", () => {});
  drop(clip);
  assert.match(ctx.page.textContent, /oda\.MOV · 5 B/);
  assert.ok(!find(n => ["img", "video"].includes(n.tag)));
  assert.equal(create.mock.callCount(), 0);
  drop(photo);
  assert.match(ctx.page.textContent, /birlikte/);
  drop(clip);
  assert.match(ctx.page.textContent, /bir video/);
  const remove = () => find(n => n.tag === "button" && n.textContent === "Çıkar").onclick();
  remove();
  assert.doesNotMatch(ctx.page.textContent, /oda\.MOV/);
  drop(photo);
  assert.equal(find(n => n.tag === "img").src, "blob:yerel");
  drop(clip);
  assert.match(ctx.page.textContent, /birlikte/);
  remove();
  assert.equal(revoke.mock.callCount(), 1);
  picker.files = [clip];
  picker.onchange();
  find(n => n.name === "name").value = " Salon ";
  const form = find(n => n.tag === "form");
  form.elements = [];
  await form.onsubmit({ preventDefault() {} });
  assert.equal(calls[0][0], "/room-drafts");
  const body = calls[0][1];
  assert.deepEqual([...body.keys()], ["room_name", "video"]);
  assert.equal(body.get("room_name"), "Salon");
  assert.equal(await body.get("video").text(), "12345");
  assert.equal(calls[1], "#/odalar/kur/abc");
});

test("Kurulum ve Tara notu yalnızca özellik açıkken gönderir, boş not taramayı değiştirmez", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  t.after(() => controller.abort());
  const calls = [];
  const status = { max_upload_bytes: 5, video_max_upload_bytes: 5, video_max_seconds: 30,
    vlm_enabled: false, vlm_missing_items_enabled: false, vlm_provider: "openai_compat", item_vlm_enabled: true };
  const photo = new File(["123"], "oda.jpg");
  const video = new File(["123"], "oda.mp4");
  for (const view of [setup, scans]) {
    const updates = [];
    status.setup_note_enabled = false;
    const page = new Element("main");
    await view({ id: { roomId: 7 }, signal: controller.signal, page, title: new Element("h1"), status,
      notice(format) {
        const node = new Element("p");
        const update = () => { node.textContent = format(status); };
        updates.push(update);
        update();
        return node;
      },
      privacy: () => new Element("p"), go: path => calls.push(path), selectRoom() {},
      api: async (path, body) => {
        if (!body) return path === "/rooms" ? [{ id: 7, name: "Salon" }] : [];
        calls.push([path, body]);
        return { id: "abc", room_id: 7 };
      },
    });
    const find = fn => tree(page).find(fn);
    const field = find(n => n.name === "note");
    assert.ok(field.disabled && field.parentNode.hidden);
    assert.doesNotMatch(page.textContent, /küçültülmüş tam kareler/);
    status.setup_note_enabled = status.setup_check_enabled = true;
    updates.forEach(update => update());
    assert.equal(visualProvider(status), "openai_compat");
    assert.equal(field.tag, "textarea");
    assert.equal(field.maxLength, 500);
    assert.equal(field.placeholder, "Bu benim masam, köşedeki arkadaşımın yatağı, masadaki siyah saat benim");
    assert.ok(!field.disabled && !field.parentNode.hidden);
    assert.match(field.parentNode.textContent, /Not \(isteğe bağlı\).*küçültülmüş tam kareler.*ana bulut hizmetine.*eşya hizmetine/);
    const form = find(n => n.tag === "form");
    form.elements = [];
    const picker = find(n => n.type === "file");
    picker.files = [view === scans ? photo : video];
    picker.onchange();
    if (view === scans) {
      assert.match(page.textContent, /Not yazarsan önce önerileri onaylarsın, sonra oda taranır\./);
      field.value = "  \n ";
      await form.onsubmit({ preventDefault() {} });
      const [[path, body], route] = calls.splice(0);
      assert.equal(path, "/observations");
      assert.deepEqual([...body.keys()], ["room_id", "image"]);
      assert.equal(route, "#/tara/abc");
      const [videoPath, clip] = scanUpload(video, status, 7, "not");
      assert.equal(videoPath, "/room-drafts");
      assert.equal(clip.get("video").name, "oda.mp4");
    }
    field.value = "  Saat benim  ";
    await form.onsubmit({ preventDefault() {} });
    const [[path, body], route] = calls.splice(0);
    assert.equal(path, "/room-drafts");
    assert.equal(body.get("room_id"), "7");
    assert.equal(body.get("note"), "Saat benim");
    assert.equal(body.get(view === scans ? "images" : "video").name, picker.files[0].name);
    assert.equal(route, "#/odalar/kur/abc");
  }
});

test("Kurulum ve Tara konuşma iznini her video seçimi ve ziyarette yeniden alır", async t => {
  const Element = stubDom(t);
  const video = new File(["123"], "oda.MOV");
  const photo = new File(["123"], "oda.jpg");
  const status = { max_upload_bytes: 5, video_max_upload_bytes: 5, video_max_seconds: 30, setup_note_enabled: true };
  assert.equal(scanUpload(photo, status, 7, "", true)[0], "/observations");
  assert.equal(scanUpload(video, status, 7)[0], "/observations/video");
  for (const view of [setup, scans]) {
    const page = new Element("main"), calls = [], updates = [];
    await view({ id: { roomId: 7 }, page, title: new Element("h1"), signal: new AbortController().signal, status,
      notice(format) {
        const node = new Element("p");
        const update = () => { node.textContent = format(status); };
        updates.push(update);
        update();
        return node;
      },
      privacy: () => new Element("p"), go: path => calls.push(path), selectRoom() {},
      api: async (path, body) => {
        if (!body) return path === "/rooms" ? [{ id: 7, name: "Salon" }] : [];
        calls.push([path, body]);
        return { id: "abc", room_id: 7 };
      },
    });
    const find = fn => tree(page).find(fn);
    const box = find(n => n.name === "use_speech");
    const picker = find(n => n.type === "file");
    const drop = file => picker.parentNode.ondrop({ preventDefault() {}, dataTransfer: { files: [file] } });
    assert.ok(box.disabled && box.parentNode.hidden && !box.checked);
    drop(video);
    assert.ok(!box.disabled && !box.parentNode.hidden && !box.checked && box.autocomplete === "off");
    assert.match(page.textContent, /Videodaki konuşmamı kullan.*Eşyayı gösterirken.*Arkadaki konuşmalar da yazıya dökülebilir\./);
    box.checked = true;
    if (view === setup) find(n => n.tag === "button" && n.textContent === "Çıkar").onclick();
    else drop(photo);
    assert.ok(box.disabled && !box.checked);
    picker.files = [video];
    picker.onchange();
    assert.ok(!box.checked && !box.disabled);
    box.checked = true;
    updates.forEach(update => update());
    const form = find(n => n.tag === "form");
    form.elements = [];
    await form.onsubmit({ preventDefault() {} });
    const [[path, body], route] = calls;
    assert.equal(path, "/room-drafts");
    assert.equal(route, "#/odalar/kur/abc");
    assert.equal(body.get("use_speech"), "true");
    assert.ok(!body.has("note"));
    assert.equal(body.get("video").name, video.name);
    status.setup_note_enabled = false;
    updates.forEach(update => update());
    assert.ok(box.disabled && box.parentNode.hidden && !box.checked);
    status.setup_note_enabled = true;
  }
});

test("Konuşma listesi saniyeleri ve metni güvenle gösterir, sessiz video ile hatayı ayırır", async t => {
  const Element = stubDom(t);
  const old = globalThis.history;
  globalThis.history = { replaceState() {} };
  t.after(() => { if (old) globalThis.history = old; else delete globalThis.history; });
  const id = "f".repeat(32);
  for (const [speech, failed, expected] of [
    [[{ start: 2.5, end: 3.9, text: "<Masam>" }], false, "3. sn · <Masam>"],
    [[], false, "Videoda anlaşılır bir konuşma bulamadım."],
    [[], true, "Konuşmanı yazıya dökemedim."],
  ]) {
    const page = new Element("main");
    const draft = { id, room_id: 7, room_name: "Salon", video: true, use_speech: true, speech,
      speech_failed: failed, photos: [], suggestions: [], status: "done" };
    await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: new AbortController().signal,
      api: async path => path.endsWith("/anchors") ? [] : draft, privacy: () => new Element("p"), notice: () => new Element("p") });
    const details = tree(page).find(n => n.tag === "details");
    assert.equal(details.textContent, "Duyduklarım" + expected);
    assert.equal(details.open, !speech.length);
    assert.match(page.textContent, /Yalnızca tara/);
  }
});

test("Notlu taslakta öneri bulunmasa da mevcut oda tek başına taranabilir", async t => {
  const Element = stubDom(t);
  const old = globalThis.history;
  globalThis.history = { replaceState() {} };
  t.after(() => { if (old) globalThis.history = old; else delete globalThis.history; });
  const id = "c".repeat(32), page = new Element("main"), calls = [];
  const draft = { id, room_id: 7, room_name: "Salon", note: "<saat>", note_failed: true,
    photos: [], suggestions: [], status: "done" };
  await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: new AbortController().signal,
    api: async (path, body) => {
      if (!body) return path.endsWith("/anchors") ? [] : draft;
      calls.push([path, body]);
      return { room_id: 7 };
    }, privacy: () => new Element("p"), notice: () => new Element("p"), selectRoom() {}, go() {} });
  assert.match(page.textContent, /<saat>.*Notunu işleyemedim\. Önerileri elle düzenleyebilirsin\./);
  const form = tree(page).find(n => n.tag === "form");
  form.elements = [];
  const scan = tree(form).find(n => n.name === "scan");
  const submitter = tree(form).find(n => n.className === "primary");
  assert.ok(scan.checked);
  assert.equal(submitter.textContent, "Yalnızca tara");
  await form.onsubmit({ preventDefault() {}, submitter });
  assert.deepEqual(calls, [["/room-drafts/" + id + "/confirm", { room_id: 7, anchors: [], items: [], scan: true }]]);
});

test("Notlu öneriler grup başında görünür, genel eşya çizimi ve eksikler gösterilir", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  const old = { history: globalThis.history, ResizeObserver: globalThis.ResizeObserver };
  globalThis.history = { replaceState() {} };
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  t.after(() => {
    controller.abort();
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const id = "e".repeat(32), page = new Element("main");
  const base = "/room-drafts/" + id;
  const draft = { id, room_name: "Salon", note: "Benim masam", note_missing: ["Kalem", "Kitap"], status: "done",
    photos: [{ width: 500, height: 500, preview_url: base + "/photos/0" }],
    suggestions: [
      ["anchor", "chair", "Sandalye"], ["item", "cup", "Bardak"], ["anchor", "desk", "Masam", "mine"],
      ["item", "other", "Lamba", "other"], ["item", "watch", "Saat", "skip"],
    ].map(([category, type, name, note], i) => ({
      category, type, name, note, detector_prompt: type, selected: note === "mine", similar_items: [],
      key: "note-" + (i + 1), bbox: [5, 5, 10, 20], photo_index: 0,
      image_url: base + "/suggestions/note-" + (i + 1) + "/image",
    })),
  };
  await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal,
    api: async () => draft, privacy: () => new Element("p"), notice: () => new Element("p") });
  const rows = tree(page).filter(n => n.className?.startsWith("proposal-row "));
  assert.deepEqual(rows.map(row => tree(row).find(n => n.type === "checkbox").name),
    ["select-note-3", "select-note-1", "select-note-4", "select-note-5", "select-note-2"]);
  assert.match(page.textContent, /Benim masam.*Notunda geçen ama ekleyemediklerim: Kalem, Kitap\..*ikinci mobilyayı.*Mobilyalar/);
  assert.match(rows[0].textContent, /Notundan eklendi\./);
  assert.match(rows[2].textContent, /Notunda başkasının olduğunu yazdın\./);
  assert.match(rows[3].textContent, /Notunda eklenmesini istemedin\./);
  assert.equal(objectDrawing("other", "ışık").textContent, "I");
  assert.ok(imageAllowed(base + "/suggestions/note-24/image"));
  assert.ok(!imageAllowed(base + "/suggestions/note-25/image"));
});

test("Onayda yalnız seçilen anahtarlar, adlar ve kitaplık rafı gönderilir", () => {
  const shelf = { category: "anchor", type: "shelf", key: "shelf-1", detector_prompt: "bookshelf", bbox: [1, 2, 3, 4] };
  const item = { category: "item", type: "cup", key: "cup-1" };
  const choices = [
    { checked: true, name: " Raf ", levels: "5", suggestion: shelf },
    { checked: false, name: "X", suggestion: item },
    { checked: true, name: "Kupa", suggestion: item, levels: 3 },
  ];
  assert.deepEqual(selectionBody(null, " Salon ", false, choices), {
    room_name: "Salon", anchors: [{ key: "shelf-1", name: "Raf", shelf_levels: 5 }],
    items: [{ key: "cup-1", name: "Kupa" }], scan: false,
  });
  assert.deepEqual(selectionBody(4, "Salon", true, []), { room_id: 4, anchors: [], items: [], scan: true });
  assert.equal(selectionBody(4, "Salon", true, [], true).large_model, true);
  assert.ok(!("large_model" in selectionBody(4, "Salon", false, [], true)));
});

test("Kayıtlı eşya kesitleri ayrı sayılır, boş gruplar düğmede gösterilmez", () => {
  const items = [1, 2, 3].map(i => ({
    suggestion: { key: "cup-" + i, category: "item" }, checked: true, name: "Kupa", itemId: i < 3 ? 7 : null,
  }));
  const body = selectionBody(null, "Oda", true, items);
  assert.deepEqual(body.items, [{ key: "cup-1", item_id: 7 }, { key: "cup-2", item_id: 7 },
    { key: "cup-3", name: "Kupa" }]);
  assert.equal(selectionLabel({ ...body, anchors: [{}, {}, {}, {}] }), "Odayı kur: 4 mobilya, 1 yeni eşya, 2 referans");
  assert.equal(selectionLabel(selectionBody(5, "", false, items.slice(0, 2))), "Odaya ekle: 2 referans");
  assert.equal(selectionLabel(selectionBody(5, "", true, [])), "Odaya ekle");
});

test("Rozetler kenarda ve aynı noktada da ayrılır, görünmeyen sekme atlanır", () => {
  const points = Array.from({ length: 14 }, (_, i) => Object.freeze({ x: i < 7 ? 0 : 160, y: 0 }));
  assert.deepEqual(placeBadges(points, 0, 0), []);
  assert.deepEqual(placeBadges([], 320, 240), []);
  for (const [width, height, gap, board = width] of [
    [320, 240, 44], [176, 176, 44], [100, 110, 24], [88, 176, 44, 320],
  ]) {
    const positions = placeBadges(points, width, height, board);
    assert.deepEqual(positions, placeBadges(points, width, height, board));
    assert.equal(positions.length, points.length);
    positions.forEach(({ x, y }, i) => {
      const left = x + (board - width) / 2;
      assert.ok(left >= gap / 2 && left <= board - gap / 2 && y >= gap / 2 && y <= height - gap / 2);
      for (const p of positions.slice(0, i)) assert.ok(Math.max(Math.abs(p.x - x), Math.abs(p.y - y)) >= gap);
    });
  }
});

function tree(node) {
  return node instanceof Node ? [node, ...node.children.flatMap(tree)] : [];
}

test("Raftaki 60 kitap tek tek bağlantı olur ve satırlara sarılabilir", t => {
  stubDom(t);
  const rows = Array.from({ length: 60 }, (_, i) => ({
    item: { id: i + 1, name: "Kitap " + i + "x".repeat(150), detector_prompt: "book" },
    last_seen: { anchor_id: 3, relation: "inside", shelf_level: 2, seen_at: "2020-01-01" },
  }));
  const scene = roomScene(rooms, [], new Map());
  const area = name => tree(scene.root).find(n => n.className === "objects shelf-items " + name);
  // Sekiz kitaba kadar adlar sırtın üstünde okunur.
  scene.update(rows.slice(0, 8));
  assert.equal(tree(area("spines")).filter(n => n.tag === "a").length, 8);
  assert.ok(!area("packed") && !tree(scene.root).some(n => n.tag === "details"));
  // Daha kalabalık rafta sırtlar incelir, adlar listeye geçer. Diğer eşyalar kendi boyutunda kalır.
  const remote = { item: { id: 99, name: "Kumanda", detector_prompt: "remote control" }, last_seen: rows[0].last_seen };
  scene.update([...rows, remote]);
  const spines = tree(area("packed")).filter(n => n.dataset?.item);
  assert.deepEqual(spines.map(n => n.dataset.item), rows.map(r => r.item.id));
  assert.ok(spines.every(n => n.tag === "span") && spines[0].title === rows[0].item.name);
  const names = tree(scene.root).find(n => n.tag === "details");
  assert.match(names.textContent, /Kitapların adları \(60\)/);
  assert.equal(tree(names).filter(n => n.tag === "a").length, 60);
  assert.match(names.textContent, /2\. raf/);
  assert.ok(tree(scene.root).some(n => n.tag === "a" && n.dataset?.item === 99));
  const css = readFileSync(new URL("../../web/assets/app.css", import.meta.url), "utf8");
  assert.match(css, /\.packed \.spine \{ width: 100%;/);
  // Kitaplar katlara dağılsa da toplam sayıya bakılır. Tek kitaplı kat bile ince sırtla çizilir.
  const spread = rows.slice(0, 9).map((row, i) => ({ ...row, last_seen: { ...row.last_seen, shelf_level: i % 5 + 1 } }));
  scene.update(spread);
  const packed = () => tree(scene.root).filter(n => n.className === "objects shelf-items packed").map(n => n.children.length);
  assert.deepEqual(packed().sort(), [1, 2, 2, 2, 2]);
  assert.ok(!area("spines") && tree(scene.root).some(n => n.className === "furniture shelf crowded"));
  scene.update(spread.slice(0, 8));
  assert.ok(!packed().length && !tree(scene.root).some(n => n.className?.includes("crowded")));
  // Çok uzun sıra ikiye bölünür.
  scene.update(Array.from({ length: 61 }, (_, i) => ({ ...rows[0], item: { ...rows[0].item, id: i + 1 } })));
  assert.deepEqual(packed(), [60, 1]);
  assert.match(css, /\.shelf-items\.spines\s*\{[^}]*max-width: 100%;[^}]*flex-wrap: wrap;/);
});

for (const view of [scans, scan]) {
  test(`${view === scans ? "Geçmiş" : "Sonuç"} yeniden denemede tek istek gönderir ve takibe döner`, async t => {
    const Element = stubDom(t);
    const page = new Element("main");
    const signal = new AbortController().signal;
    const state = view === scan ? { status: "failed", error: "İş kuyruğuna ulaşılamadı." }
      : { status: "processing", stalled: true };
    const obs = { id: 7, source: "video", retryable: true, ...state };
    const calls = [], navigation = [];
    t.mock.method(globalThis, "fetch", async (path, options) => {
      if (path === "/rooms") return Response.json([]);
      if (path.startsWith("/observations?")) return Response.json([obs, { ...obs, id: 8, retryable: false }]);
      if (path === "/observations/7") return Response.json(obs);
      calls.push([path, options.method]);
      return calls.length === 1 ? Response.json({ detail: { code: "file_missing" } }, { status: 409 })
        : Response.json({ ...obs, status: "queued", stalled: false, retryable: false });
    });
    await view({
      id: view === scan ? 7 : undefined, page, signal, title: new Element("h1"),
      privacy: () => new Element("p"), notice: () => new Element("p"), api: (...args) => request(signal, ...args),
      go: path => navigation.push(path), reload: () => navigation.push("yenile"),
    });
    await new Promise(resolve => setImmediate(resolve));
    if (view === scan) assert.match(page.textContent, /Biraz sonra yeniden dene/);
    const buttons = tree(page).filter(n => n.tag === "button" && n.textContent === "Yeniden dene");
    assert.equal(buttons.length, 1);
    const [retry] = buttons;
    const pending = retry.onclick();
    assert.equal(retry.disabled, true);
    await Promise.all([pending, retry.onclick()]);
    assert.equal(retry.disabled, false);
    assert.deepEqual(calls, [["/observations/7/retry", "POST"]]);
    assert.deepEqual(navigation, []);
    assert.ok(page.textContent.includes("Dosya artık yok. Fotoğrafı veya videoyu yeniden yükle."));
    await retry.onclick();
    assert.deepEqual(navigation, [view === scan ? "yenile" : "#/tara/7"]);
  });
}

test("Tarama, raftan okunanları seçer, düzenlemeyi hatada korur ve ekledikten sonra sonuçlara odaklanır", async t => {
  const Element = stubDom(t);
  const page = new Element("div");
  const find = fn => tree(page).find(fn);
  const byText = text => find(node => node.tag === "button" && node.textContent === text);
  const books = [
    { key: "a", title: "Dune", sure: true, readable: true, author: "Frank Herbert", anchor_name: "Kitaplık", shelf_level: 2 },
    { key: "b", title: "<Hobbit>", sure: false, readable: true, author: null, anchor_name: null },
  ];
  const sent = [];
  let reads = 0, refreshes = 0;
  await scan({
    id: 5, signal: new AbortController().signal, page, title: new Element("h1"),
    privacy: () => new Element("p"), notice: () => new Element("p"), refresh: () => refreshes++,
    api: async (path, body) => {
      if (path === "/rooms") return [{ id: 2, name: "Oda" }];
      if (path === "/observations/5") return { room_id: 2, status: "done", source: "video" };
      if (path === "/observations/5/sightings") {
        reads++;
        return sent.length < 2 ? [] : [{ item_id: 6, item: "Dune I", anchor_id: 2, relation: "inside" }];
      }
      assert.equal(path, "/observations/5/books");
      if (!body) return sent.length < 2 ? books : [];
      sent.push(body);
      if (sent.length === 1) throw new Feedback("Bir kez daha dene.");
      return { added: [{ id: 6 }, { id: 7 }], skipped: [], unlocated: 1 };
    },
  });
  const checks = tree(page).filter(n => n.type === "checkbox");
  const form = find(n => n.tag === "form");
  const details = find(n => n.tag === "details");
  assert.deepEqual(checks.map(n => n.checked), [true, false]);
  assert.ok(!details.open && details.textContent.includes("Emin olunamayanlar (1)"));
  assert.ok(byText("1 kitabı ekle"));
  assert.match(page.textContent, /Frank Herbert · Kitaplık · 2. raf/);
  assert.doesNotMatch(page.textContent, /yaklaşıp/);
  byText("Seçimi temizle").onclick();
  assert.ok(byText("0 kitabı ekle").disabled);
  byText("Tümünü seç").onclick();
  assert.ok(details.open && byText("2 kitabı ekle"));
  checks[0].checked = false;
  checks[0].onchange();
  assert.ok(byText("1 kitabı ekle"));
  byText("Tümünü seç").onclick();
  const name = find(n => n.name === "a");
  name.value = "  Dune I ";
  const submit = () => form.onsubmit({ preventDefault() {} });
  await submit();
  assert.match(page.textContent, /Bir kez daha dene/);
  assert.deepEqual(sent, [{ books: [{ key: "a", name: "Dune I" }, { key: "b", name: "<Hobbit>" }] }]);
  assert.equal(name.value, "  Dune I ");
  assert.ok(checks.every(n => n.checked && !n.disabled) && !byText("2 kitabı ekle").disabled);
  await Promise.all([submit(), submit()]);
  assert.equal(sent.length, 2);
  assert.equal(reads, 2);
  assert.equal(refreshes, 1);
  assert.doesNotMatch(page.textContent, /Raftan okunan kitaplar|Emin olunamayanlar/);
  assert.match(page.textContent, /1 eşyanın konumu doğrulandı/);
  assert.match(find(n => n.focused).textContent, /2 kitap eklendi.*1 kitap için konum/);
});

test("Uzaktan çekilen rafta kitaplar işaretsiz ve açık listelenir, yaklaşma önerisi görünür", t => {
  stubDom(t);
  const book = { key: "a", title: "Dune", sure: false, readable: false, author: null, anchor_name: "Kitaplık" };
  const root = bookSelection({}, "/observations/5/books", [book], () => {});
  assert.match(root.textContent, /Rafa yaklaşıp yeniden çekersen/);
  assert.ok(tree(root).find(n => n.tag === "details").open);
  assert.ok(tree(root).every(n => n.type !== "checkbox" || !n.checked));
});

test("Adayı olmayan taramada kitap bölümü çizilmez", async t => {
  const Element = stubDom(t);
  const page = new Element("div");
  await scan({ id: 4, page, title: new Element("h1"), signal: new AbortController().signal,
    api: async path => path === "/observations/4" ? { status: "done", source: "photo" } : [],
    privacy: () => new Element("p"), notice: () => new Element("p") });
  assert.match(page.textContent, /Sonuçlar/);
  assert.doesNotMatch(page.textContent, /Raftan okunan kitaplar|Durumu yenile/);
});

test("Kurulum çizimi orta sehpayı sehpadan ayırır ve özel eşya adını gösterir", t => {
  stubDom(t);
  const kinds = [...anchorKinds, ...surfaceKinds];
  const anchors = kinds.map(([name, detector_prompt], id) => ({ id, name, detector_prompt }));
  const scene = drawSetup(anchors, [{ name: "Mavi şişem", detector_prompt: "thermos, bottle, water bottle" }]);
  const nodes = tree(scene);
  for (const [name, , type] of kinds) {
    assert.ok(nodes.some(node => node.className === "furniture " + type));
    assert.ok(nodes.some(node => node.tag === "h3" && node.textContent.startsWith(name)));
  }
  assert.equal(nodes.find(node => node.className === "caption").textContent, "Mavi şişem");
});

test("Kurulumda seçim, kutu odağı, adlar ve tarama tercihi yenilemede korunur", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  let resized, disconnected = 0;
  const previous = globalThis.ResizeObserver;
  globalThis.ResizeObserver = class {
    constructor(callback) { resized = callback; }
    observe() {}
    disconnect() { disconnected++; }
  };
  t.after(() => { if (previous) globalThis.ResizeObserver = previous; else delete globalThis.ResizeObserver; });
  const old = globalThis.history;
  globalThis.history = { replaceState(value) { this.state = value; } };
  t.after(() => { if (old) globalThis.history = old; else delete globalThis.history; });
  const id = "0".repeat(32);
  const base = "/room-drafts/" + id;
  const draft = {
    id, status: "done", room_name: "Salon",
    photos: [0, 1].map(i => ({ width: 500, height: 500, preview_url: base + "/photos/" + i })),
    suggestions: [
      { category: "anchor", type: "chair", name: "Sandalye", detector_prompt: "chair", seen_count: 2,
        similar_items: [], selected: true },
      { category: "item", type: "bottle", name: "Su şişesi", detector_prompt: "bottle", selected: false,
        similar_items: [{ id: 12, name: "termos", reference_count: 0 }, { id: 15, name: "Matara", reference_count: 2 }] },
    ].map((s, i) => ({ ...s, key: s.type + "-1", bbox: [50, 50, 270, 270], photo_index: i,
      image_url: base + "/suggestions/" + s.type + "-1/image" })),
  };
  const calls = [];
  async function render() {
    const page = new Element("div");
    await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal, notice: () => new Element("p"),
      api: async (path, body) => {
        if (!body) {
          calls.push(path);
          return draft;
        }
        calls.push([path, body]);
        return { room_id: 7 };
      },
      selectRoom: id => calls.push(id), go: (...args) => calls.push(args),
      privacy: scan => Object.assign(new Element("p"), { textContent: "Gizlilik " + scan }),
    });
    return page;
  }
  const page = await render();
  assert.match(page.textContent, /Bu fotoğrafta 2 sandalye görünüyor\. Şimdilik biri eklenebilir\./);
  assert.match(page.textContent, /“termos” eşyama referans ekle/);
  assert.match(page.textContent, /Yeni eşya olarak ekle/);
  assert.match(page.textContent, /0 kayıtlı referans/);
  assert.match(page.textContent, /Senin mi\?/);
  assert.match(page.textContent, /Odayı kur: 1 mobilyaİptal/);
  const form = tree(page).find(n => n.tag === "form");
  const checkbox = tree(page).find(n => n.name === "select-bottle-1");
  const row = tree(page).find(n => n.className === "proposal-row item");
  const marker = tree(page).find(n => n.class === "proposal item");
  const frame = tree(page).filter(n => n.className === "setup-frame")[1];
  const image = tree(frame).find(n => n.tag === "img");
  const layer = tree(frame).find(n => n.class === "setup-layer");
  resized([{ target: image, contentRect: { width: 400, height: 400 } }]);
  assert.deepEqual([layer.width, layer.height], [400, 400]);
  assert.equal(tree(marker).find(n => n.tag === "circle").r, 11);
  const touch = tree(marker).find(n => n.tag === "rect");
  assert.ok(touch.width >= 44 && touch.height >= 44);
  const line = tree(frame).find(n => n.tag === "line");
  assert.equal(marker.transform, `translate(${line.x2} ${line.y2})`);
  const before = marker.transform;
  resized([{ target: image, contentRect: { width: 200, height: 200 } }]);
  assert.deepEqual([layer.width, layer.height], [200, 200]);
  assert.notEqual(marker.transform, before);
  assert.ok(marker.classList.values.has("muted"));
  marker.onkeydown({ key: "Enter", preventDefault() {} });
  assert.ok(row.scrolled && checkbox.focused);
  row.dispatchEvent(new Event("focusin"));
  assert.ok(marker.classList.values.has("highlight"));
  assert.deepEqual(tree(page).filter(n => n.className === "setup-frame").map(n => n.hidden), [true, false]);
  checkbox.checked = true;
  tree(form).find(n => n.name === "scan").checked = false;
  const name = tree(row).find(n => n.type === "text");
  const target = tree(row).find(n => n.tag === "select");
  assert.equal(target.value, "12");
  form.oninput();
  assert.ok(name.disabled && name.parentNode.hidden);
  assert.equal(target.name, "items.0.item_id");
  assert.match(page.textContent, /Odayı kur: 1 mobilya, 1 referans/);
  assert.match(page.textContent, /Yeri henüz bilinmeyen eşyalartermos/);
  target.value = "15";
  form.oninput();
  const withReference = await render();
  assert.equal(tree(withReference).find(n => n.tag === "select").value, "15");
  assert.match(withReference.textContent, /2 kayıtlı referans/);
  assert.match(withReference.textContent, /Yeri henüz bilinmeyen eşyalarMatara/);
  target.value = "";
  form.oninput();
  assert.ok(!name.disabled && !name.parentNode.hidden);
  name.value = "Kırmızı termos";
  form.oninput();
  assert.match(page.textContent, /Odayı kur: 1 mobilya, 1 yeni eşya/);
  assert.match(page.textContent, /Yeri henüz bilinmeyen eşyalarKırmızı termos/);
  assert.ok(!marker.classList.values.has("muted"));
  const restored = await render();
  assert.ok(tree(restored).find(n => n.name === "select-bottle-1").checked);
  assert.equal(tree(restored).find(n => n.name === "scan").checked, false);
  assert.match(restored.textContent, /Kırmızı termos/);
  assert.deepEqual(calls, [base, base, base]);
  const restoredForm = tree(restored).find(n => n.tag === "form");
  restoredForm.elements = [];
  let prevented = false;
  restoredForm.onkeydown({ key: "Enter", target: { tagName: "INPUT" }, preventDefault() { prevented = true; } });
  assert.ok(prevented);
  await restoredForm.onsubmit({ preventDefault() {}, submitter: null });
  assert.deepEqual(calls, [base, base, base]);
  const submitter = tree(restoredForm).find(n => n.tag === "button" && n.className === "primary");
  await restoredForm.onsubmit({ preventDefault() {}, submitter });
  assert.deepEqual(calls.slice(3), [[base + "/confirm", {
    room_name: "Salon", anchors: [{ key: "chair-1", name: "Sandalye" }],
    items: [{ key: "bottle-1", name: "Kırmızı termos" }], scan: false,
  }], 7, ["#/", { focusRoom: 7 }]]);
  assert.equal(history.state, null);
  assert.notEqual(front("wardrobe").height, front("tvstand").height);
  assert.notEqual(front("wardrobe").height, front("surface").height);
  assert.ok(front("coffeetable").height < front("desk").height);
  assert.ok(front("floor").height < front("coffeetable").height);
  controller.abort();
  assert.equal(disconnected, 3);
});

test("Şüpheli öneri grubunun sonuna gelir, notu görünür ve kullanıcı seçebilir", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  const old = { history: globalThis.history, ResizeObserver: globalThis.ResizeObserver };
  globalThis.history = { replaceState(value) { this.state = value; } };
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  t.after(() => {
    controller.abort();
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const id = "b".repeat(32);
  const base = "/room-drafts/" + id;
  const draft = {
    id, status: "done", room_name: "Salon",
    photos: [0, 1].map(i => ({ width: 500, height: 500, preview_url: base + "/photos/" + i })),
    suggestions: [
      ["anchor", "chair", "Sandalye", "doubt", "kutu"],
      ["anchor", "bed", "Yatak", "ok", "yatak ve yorgan", "Koltuk"],
      ["anchor", "desk", "Masa", "ok", "çalışma masası"],
      ["item", "cup", "Bardak", "doubt", "tuvalet kağıdı"],
      ["item", "pen", "Kalem", null, null],
      ["item", "wallet", "Cüzdan", "ok", "cüzdan"],
    ].map(([category, type, name, check, check_object, renamed_from = null]) => ({
      category, type, name, check, check_object, renamed_from, detector_prompt: type, selected: check !== "doubt", similar_items: [],
      key: type + "-1", bbox: [50, 50, 270, 270], photo_index: check === "doubt" ? 0 : 1,
      image_url: base + "/suggestions/" + type + "-1/image",
    })),
  };
  const page = new Element("main");
  await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal,
    api: async () => draft, privacy: () => new Element("p"), notice: () => new Element("p") });
  const rows = tree(page).filter(n => n.className?.startsWith("proposal-row "));
  const checks = rows.map(row => tree(row).find(n => n.type === "checkbox"));
  assert.deepEqual(checks.map(n => n["aria-label"]),
    ["1. Yatak seç", "2. Masa seç", "3. Sandalye seç", "4. Kalem seç", "5. Cüzdan seç", "6. Bardak seç"]);
  assert.deepEqual(checks.map(n => n.checked), [true, true, false, true, true, false]);
  assert.match(rows[0].textContent, /Denetim: Koltuk değil, Yatak gibi görünüyor\. Fotoğrafa bak\./);
  assert.match(rows[2].textContent, /Denetim: Bu, Sandalye olmayabilir\. Fotoğrafa bak\./);
  assert.match(rows[5].textContent, /Denetim: Bu, Bardak olmayabilir/);
  assert.doesNotMatch(page.textContent, /tuvalet kağıdı|kutu olabilir/);  // modelin tarifi tuhaf olabiliyor
  assert.equal(page.textContent.match(/Denetim:/g).length, 3);
  assert.deepEqual(tree(page).filter(n => n.className === "setup-frame").map(n => n.hidden), [true, false]);
  // Reddedilen eşya kapalı listede durur, reddedilen mobilya görünür kalır.
  const details = tree(page).find(n => n.tag === "details");
  assert.ok(!details.open && details.textContent.startsWith("Elenenler (1)"));
  assert.deepEqual(rows.map(row => tree(details).includes(row)), [false, false, false, false, false, true]);
  const marker = tree(page).find(n => n["aria-label"] === "6. Bardak satırına git");
  assert.ok(marker.classList.values.has("gone"));
  details.open = true;
  details.ontoggle();
  assert.ok(!marker.classList.values.has("gone"));
  details.open = false;
  details.ontoggle();
  assert.ok(marker.classList.values.has("gone"));
  checks[5].checked = true;
  const form = tree(page).find(n => n.tag === "form");
  assert.deepEqual(form.oninput().items.map(row => row.key), ["pen-1", "wallet-1", "cup-1"]);
  assert.equal(history.state.choices["cup-1"].checked, true);
  assert.ok(!marker.classList.values.has("gone"));  // işaretlenen eşyanın kutusu liste kapansa da görünür
});

test("Yalnızca elenenlerin bulunduğu karenin düğmesi gizlenir, nottaki eşya ve seçilmiş eşya gizlenmez", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  const old = { history: globalThis.history, ResizeObserver: globalThis.ResizeObserver };
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  t.after(() => {
    controller.abort();
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const id = "d".repeat(32);
  const base = "/room-drafts/" + id;
  for (const checked of [false, true]) {
    globalThis.history = { replaceState(value) { this.state = value; } };
    if (checked) history.state = { draftId: id, choices: { "cup-1": { checked: true } } };
    const draft = {
      id, status: "done", room_id: 1, room_name: "Salon", video: true, note: "kalem benim",
      photos: [0, 1].map(i => ({ width: 500, height: 500, preview_url: base + "/photos/" + i })),
      suggestions: [["cup", "Bardak", 0, null], ["pen", "Kalemim", 1, "mine"]].map(([type, name, photo_index, note]) => ({
        category: "item", type, name, photo_index, note, check: "doubt", detector_prompt: type, selected: false,
        similar_items: [], key: type + "-1", bbox: [50, 50, 270, 270], image_url: base + "/suggestions/" + type + "-1/image",
      })),
    };
    const page = new Element("main");
    await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal,
      api: async path => path.startsWith("/room-drafts") ? draft : [], privacy: () => new Element("p"), notice: () => new Element("p") });
    const details = tree(page).find(n => n.tag === "details");
    assert.match(details.textContent, /Bardak/);
    assert.doesNotMatch(details.textContent, /Kalemim/);
    assert.equal(!!details.open, checked);
    const tab = tree(page).find(n => n.tag === "button" && n.textContent === "Kare 1");
    assert.equal(!!tab.hidden, !checked);
  }
});

test("Videoda yalnız önerili kareler açılır, ilk öneri ve sekme özgün kare numarasını korur", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  const old = { history: globalThis.history, ResizeObserver: globalThis.ResizeObserver };
  globalThis.history = { replaceState() {} };
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  t.after(() => {
    controller.abort();
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const id = "c".repeat(32);
  const base = "/room-drafts/" + id;
  for (const indices of [[9, 2], [9, 0, 1, 2, 3, 4, 5, 6, 7, 8]]) {
    const draft = {
      id, status: "done", room_name: "Salon", video: true,
      photos: Array.from({ length: 10 }, (_, i) => ({ width: 600, height: 800, preview_url: base + "/photos/" + i })),
      suggestions: indices.map((photo_index, i) => {
        const [name, detector_prompt, type] = anchorKinds[i];
        return { category: "anchor", type, name, detector_prompt, photo_index, selected: true, similar_items: [],
          key: type + "-1", image_url: base + "/suggestions/" + type + "-1/image", bbox: [20, 40, 180, 220] };
      }),
    };
    const page = new Element("main");
    await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal,
      api: async () => draft, privacy: () => new Element("p"), notice: () => new Element("p") });
    const tabs = tree(page).filter(n => n.tag === "button" && n.textContent.startsWith("Kare "));
    const sorted = [...indices].sort((a, b) => a - b);
    assert.deepEqual(tabs.map(n => n.textContent), sorted.map(i => "Kare " + (i + 1)));
    const visible = () => tree(page).filter(n => n.className === "setup-frame" && !n.hidden)
      .map(n => tree(n).find(child => child.tag === "img").src);
    assert.deepEqual(visible(), [base + "/photos/9"]);
    assert.equal(tabs.at(-1)["aria-pressed"], "true");
    tabs[0].onclick();
    assert.deepEqual(visible(), [base + "/photos/" + sorted[0]]);
    assert.match(page.textContent, /Kurduktan sonra bu videoyu tara/);
    assert.doesNotMatch(page.textContent, /bu fotoğrafları tara/);
  }
});

test("360 pikselde kare sekmeleri beşer düğmelik iki sıraya sığar", () => {
  const css = readFileSync(new URL("../../web/assets/app.css", import.meta.url), "utf8");
  const board = [...css.matchAll(/\.setup-board \.group\s*\{([^}]+)\}/g)].map(match => match[1]);
  assert.match(board[0], /display:\s*grid/);
  const gap = Number(board[0].match(/gap:\s*([\d.]+)rem/)[1]) * 16;
  const min = Number(board.at(-1).match(/auto-fit,\s*minmax\(min\(100%,\s*([\d.]+)rem\)/)[1]) * 16;
  const width = 360 * Number(css.match(/\.wrap \{ width: min\([^,]+, (\d+)%/)[1]) / 100;
  assert.ok(min >= 44);
  assert.equal(Math.floor((width + gap) / (min + gap)), 5);
});

test("Bekleyen taslak işleyiciyi bildirir ve iptal isteği veri yazmadan taslağı kapatır", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  const id = "1".repeat(32);
  const page = new Element("div");
  const calls = [];
  const old = globalThis.history;
  globalThis.history = { replaceState() {} };
  t.after(() => { controller.abort(); if (old) globalThis.history = old; else delete globalThis.history; });
  await setup({
    id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal,
    notice: f => f({ redis_ok: true, workers: 0 }), go: route => calls.push(route),
    api: async (path, body, method = "GET") => {
      calls.push([path, method]);
      return { id, status: "queued", video: true, photos: [] };
    },
  });
  assert.match(page.textContent, /Videodan en net kareler seçiliyor…/);
  assert.match(page.textContent, /İşleyici çalışmıyor/);
  await tree(page).find(n => n.tag === "button" && n.textContent === "İptal et").onclick();
  assert.deepEqual(calls, [["/room-drafts/" + id, "GET"], ["/room-drafts/" + id, "DELETE"], "#/odalar"]);
});

test("Tarama kendi odasında kalır, çizim değişince başlık ve odağı korunur", async t => {
  stubDom(t);
  const controller = new AbortController();
  t.after(() => controller.abort());
  const timers = [];
  t.mock.method(globalThis, "setTimeout", callback => timers.push(callback));
  let scene = 0, system = 0;
  const calls = [];
  const scans = rooms.map(({ id, name }) => ({ id, room_id: id, room_name: name, status: "queued" }));
  const lists = followScans({
    signal: controller.signal, refresh() { system++; },
    async api(path) {
      calls.push(path);
      return { status: calls.length === 2 ? "processing" : "done" };
    },
  }, scans, (active, render) => {
    render();
    update([]);
    assert.equal(active, scene === 0);
    scene++;
  });
  const { root, update } = roomScene(rooms, [], lists);
  update([]);
  const heading = tree(root).find(n => n.id === "scene-room-2");
  root.querySelector = selector => tree(root).find(n => "#" + n.id === selector);
  assert.equal(focusRoomHeading(root, 99), false);
  assert.equal(focusRoomHeading(root, 2), true);
  assert.equal(heading.tabIndex, -1);
  assert.deepEqual(heading.scrollOptions, { block: "start", behavior: "instant" });
  assert.deepEqual(heading.focusOptions, { preventScroll: true });
  assert.ok(!tree(root).find(n => n.id === "scene-room-1").focused);
  assert.match(root.children[0].textContent, /Tarama 1 Sırada/);
  assert.match(root.children[1].textContent, /Tarama 2 Sırada/);
  assert.doesNotMatch(root.children[1].textContent, /Tarama 1/);
  timers.shift()();
  await new Promise(resolve => setImmediate(resolve));
  assert.match(root.children[1].textContent, /Tarama 2 Taranıyor/);
  assert.doesNotMatch(root.textContent, /Tarama 1/);
  timers.shift()();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ["/observations/1", "/observations/2", "/observations/2"]);
  assert.deepEqual([scene, system, timers.length], [2, 2, 0]);
  assert.doesNotMatch(root.textContent, /Tarama/);
  assert.ok(tree(root).includes(heading) && heading.focused);
});

test("Görünür odanın yeri kadar kaydırılır, ekran dışındaki odaya geri dönülmez", t => {
  stubDom(t);
  const previous = globalThis.window;
  const calls = [];
  globalThis.window = { innerHeight: 600, scrollBy: arg => calls.push(arg) };
  t.after(() => { if (previous) globalThis.window = previous; else delete globalThis.window; });
  const node = (top, focused) => ({
    top, contains: () => focused, getBoundingClientRect() { return { top: this.top, bottom: this.top + 400 }; },
  });
  const first = node(-200, false), second = node(200, true);
  const scene = { querySelectorAll: () => [first, second] };
  preserveRoom(scene, () => { second.top += 60; });
  second.top = 700;
  preserveRoom(scene, () => { first.top -= 40; second.top += 30; });
  first.top = -550;
  preserveRoom(scene, () => { first.top += 20; });
  assert.deepEqual(calls, [{ top: 60, behavior: "instant" }, { top: -40, behavior: "instant" }]);
});

test("Kurulum hata yanıtı işaretli satırın alanına bağlanır", async t => {
  const detail = { field: "items.1.name", message: "Seçtiklerine farklı adlar ver." };
  t.mock.method(globalThis, "fetch", async () => Response.json({ detail }, { status: 422 }));
  await assert.rejects(request(new AbortController().signal, "/room-drafts/test/confirm", {}), error => {
    const { fields, general } = mapErrors(error, new Set(["name", "items.1.name"]));
    assert.equal(fields.get("items.1.name"), detail.message);
    assert.equal(general, "");
    return true;
  });
});

test("Tara her ziyarette açık oda seçimi ister, tek oda seçili gelir", t => {
  stubDom(t);
  const list = [{ id: 7, name: "salon", anchors: [{}] }, { id: 8, name: "Yatak odası", anchors: [] }];
  const first = scanRooms(list);
  const labels = first.fieldset.children.filter(node => node.tag === "label");
  const radios = labels.map(label => label.children[0]);
  assert.deepEqual(labels.map(l => l.textContent), ["salon1 mobilya", "Yatak odası0 mobilya"]);
  assert.equal(radios.length, 2);
  assert.ok(radios.every(r => r.tag === "input" && r.type === "radio" && r.name === "room_id" && !r.checked));
  const error = first.fieldset.children.at(-1);
  for (const radio of radios) radio.closest = () => ({ querySelector: () => error });
  const output = {};
  assert.throws(() => scanUpload(null, {}, first.selected()), failure => {
    showError(failure, output, { elements: radios });
    return output.textContent === "" && error.textContent === "Taranacak odayı seç." && radios[0].focused;
  });
  radios[1].checked = true;
  radios[1].onchange();
  assert.equal(first.selected(), "8");
  assert.equal(first.label.textContent, "Yatak odasını tara");
  assert.equal(error.textContent, "");
  assert.equal(scanRooms(list).selected(), undefined);
  const single = scanRooms(list.slice(0, 1));
  assert.equal(single.selected(), "7");
  assert.equal(single.label.textContent, "Salonu tara");
});

test("Tarama düğmesi oda adını çeker, okunuşu belirsizse ek üretmez", () => {
  assert.deepEqual(["Salon", "Mutfak", "Oda", "İş odası", "TV", "Oda 2"].map(scanLabel), [
    "Salonu tara", "Mutfağı tara", "Odayı tara", "İş odasını tara", "Tara: TV", "Tara: Oda 2",
  ]);
});

test("Birden çok oda hatası cümle alanında veya form sonunda yeniden gönderme seçeneği olmadan görünür", async t => {
  const detail = {
    code: "multiple_rooms",
    message: "Cümlede birden çok oda geçiyor: salon, mutfak. Yalnızca eşyanın şimdi bulunduğu odayı yaz.",
  };
  t.mock.method(globalThis, "fetch", async () => Response.json({ detail }, { status: 422 }));
  await assert.rejects(request(new AbortController().signal, "/stacks", {}), error => {
    assert.equal(error.retryRoom, undefined);
    for (const field of ["text", "where"]) {
      assert.deepEqual(mapErrors(error, new Set(["room_id", field])), {
        fields: new Map([[field, detail.message]]), general: "",
      });
    }
    assert.deepEqual(mapErrors(error, new Set(["room_id", "audio"])), { fields: new Map(), general: detail.message });
    return true;
  });
});

test("Odasız konum cümlesi hatası oda alanına bağlanır", async t => {
  const detail = { code: "room_required", field: "room_id", message: "Konum cümlesi için oda seç." };
  t.mock.method(globalThis, "fetch", async () => Response.json({ detail }, { status: 422 }));
  await assert.rejects(request(new AbortController().signal, "/items", new FormData()), error => {
    assert.ok(error instanceof Feedback);
    assert.equal(error.message, detail.message);
    assert.deepEqual(error.fields, { room_id: detail.message });
    assert.equal(error.retryRoom, undefined);
    assert.deepEqual(mapErrors(error, new Set(["room_id", "where"])), {
      fields: new Map([["room_id", detail.message]]), general: "",
    });
    return true;
  });
});

test("Oda çelişkisi alanda görünür ve ancak tıklanınca yeni odayla gönderilir", async t => {
  const Element = stubDom(t);
  const label = new Element("small");
  const room = Object.assign(new Element("select"), {
    name: "room_id", value: "2", options: [{ value: "1", textContent: "Salon" }],
    closest: () => ({ querySelector: () => label }),
  });
  const calls = [];
  room.addEventListener("change", () => calls.push(["oda", room.value]));
  const form = { elements: [room], requestSubmit: () => calls.push(["gönder", room.value]) };
  const detail = { code: "room_mismatch", spoken_room_id: 1, message: "Salon dedin ama seçili oda yatak odası." };
  t.mock.method(globalThis, "fetch", async () => Response.json({ detail }, { status: 422 }));
  const signal = new AbortController().signal;
  const output = {};
  await assert.rejects(request(signal, "/stacks", {}), failure => {
    showError(failure, output, form);
    return label.textContent.includes(detail.message) && output.textContent === "";
  });
  assert.deepEqual(calls, []);
  assert.equal(label.children.at(-1).type, "button");
  label.children.at(-1).onclick();
  assert.deepEqual(calls, [["oda", "1"], ["gönder", "1"]]);
  const audio = new File(["not"], "not.wav");
  await assert.rejects(sendVoice({ signal, api: (path, body) => request(signal, path, body) }, {}, audio, null, true, "2"),
    failure => failure.audio === audio && failure.retryRoom === 1);
});

test("Son konum yalnızca kendi yerel kanıtını büyütür, dokunmatik eşya bağlantısı 44 px kalır", t => {
  const Element = stubDom(t);
  const last = { title: "Masanın üstünde", room_name: "Salon", source: "photo" };
  assert.equal(lastPlace("Termos", last).children.length, 1);
  assert.equal(lastPlace("Termos", { ...last, evidence_url: "//dış" }).children.length, 1);
  const url = "/sightings/42/evidence";
  const photo = lastPlace("Termos", { ...last, evidence_url: url }).children[1];
  assert.equal(photo.children[0].src, url);
  let viewer;
  photo.closest = () => ({ append: dialog => { viewer = dialog; } });
  Element.prototype.showModal = function () { this.open = true; };
  photo.onclick();
  assert.ok(viewer.open && viewer.children[1].src === url);
  const css = readFileSync(new URL("../../web/assets/app.css", import.meta.url), "utf8");
  assert.match(css, /@media \(any-pointer: coarse\)\s*\{\s*\.answer \.evidence \.item-name\s*\{\s*min-height: 44px/);
});

test("Mikrofon izni geç verilse bile ekran kapandıktan sonra kayıt gönderilmez", async t => {
  const oldNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const oldRecorder = globalThis.MediaRecorder;
  t.after(() => {
    if (oldNavigator) Object.defineProperty(globalThis, "navigator", oldNavigator);
    else delete globalThis.navigator;
    if (oldRecorder) globalThis.MediaRecorder = oldRecorder;
    else delete globalThis.MediaRecorder;
  });
  let opened = 0;
  let closed = 0;
  let stops = 0;
  const track = { stop() { closed++; } };
  const mediaDevices = { async getUserMedia() { return { getTracks: () => [track] }; } };
  Object.defineProperty(globalThis, "navigator", { value: { mediaDevices }, configurable: true });
  globalThis.MediaRecorder = class {
    start() { opened++; }
    stop() { stops++; this.onstop(); }
  };
  const button = { childNodes: [], getAttribute() {}, setAttribute() {}, removeAttribute() {}, replaceChildren() {} };
  for (const late of [true, false]) {
    const controller = new AbortController();
    const ctx = { signal: controller.signal, api: () => assert.fail("Ses gönderilmemeli") };
    const recording = sendVoice(ctx, {}, null, button, false, "");
    if (!late) await Promise.resolve();
    controller.abort();
    await assert.rejects(recording, { name: "AbortError" });
  }
  assert.equal(opened, 1);
  assert.equal(stops, 1);
  assert.equal(closed, 2);
});

test("Konuşmadan kapatılan kayıt gönderilmez ve ne yapılacağı söylenir", async t => {
  const oldNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const oldRecorder = globalThis.MediaRecorder;
  t.after(() => {
    if (oldNavigator) Object.defineProperty(globalThis, "navigator", oldNavigator);
    else delete globalThis.navigator;
    if (oldRecorder) globalThis.MediaRecorder = oldRecorder;
    else delete globalThis.MediaRecorder;
  });
  const mediaDevices = { async getUserMedia() { return { getTracks: () => [] }; } };
  Object.defineProperty(globalThis, "navigator", { value: { mediaDevices }, configurable: true });
  let data;
  globalThis.MediaRecorder = class {
    state = "recording";
    start() {}
    stop() {
      this.state = "inactive";
      this.ondataavailable({ data });
      this.onstop();
    }
  };
  let now = 1000;
  t.mock.method(performance, "now", () => now);
  const button = { childNodes: [], getAttribute() {}, setAttribute() {}, removeAttribute() {}, replaceChildren() {} };
  const sent = [];
  const ctx = { signal: new AbortController().signal, api: async (path, body) => sent.push(body.get("audio").size) };
  async function record(size, duration) {
    data = new Blob([new Uint8Array(size)], { type: "audio/webm" });
    const pending = sendVoice(ctx, {}, null, button, false, "");
    await Promise.resolve();
    await Promise.resolve();
    now += duration;
    button.onclick();
    return pending;
  }
  for (const [size, duration] of [[36, 599], [0, 5000]]) {
    await assert.rejects(record(size, duration), error => {
      assert.match(error.message, /^Kayıt boş geldi\. Düğmeye bas, konuş/);
      assert.deepEqual(error.fields, {});
      return true;
    });
  }
  assert.deepEqual(sent, []);
  await record(5000, 600);
  assert.deepEqual(sent, [5000]);
});

test("Sessiz kayıt işleyici arızası gibi gösterilmez", async t => {
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({ detail: "seste anlaşılır konuşma bulunamadı" }, { status: 400 }));
  await assert.rejects(request(new AbortController().signal, "/voice/ask", {}), error => {
    assert.match(error.message, /^Kayıtta konuşma duyamadım\. Konuşup yeniden dene/);
    assert.deepEqual(error.fields, {});
    return true;
  });
});

test("İstek iptalinden sonra gelen geç yanıt ekrana verilmez", async t => {
  const controller = new AbortController();
  t.mock.method(globalThis, "fetch", async (path, options) => {
    assert.equal(options.signal, controller.signal);
    assert.equal(options.mode, "same-origin");
    return Response.json({ id: 1 });
  });
  const pending = request(controller.signal, "/rooms");
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

test("Bulucu tüm eşleşmeleri sarar ve azaltılmış harekette canlandırma başlatmaz", t => {
  const previous = new Map();
  const animations = [];
  function replace(name, value) {
    previous.set(name, globalThis[name]);
    globalThis[name] = value;
  }
  t.after(() => {
    for (const [name, value] of previous) {
      if (value === undefined) delete globalThis[name];
      else globalThis[name] = value;
    }
  });
  class Element {
    children = [];
    append(child) { this.children.push(child); }
    animate(frames, options) { animations.push({ frames, options }); }
    setAttribute() {}
  }
  replace("document", { createElement: () => new Element() });
  replace("window", { innerHeight: 800 });
  replace("matchMedia", () => ({ matches: false }));
  let scrolls = 0;
  const source = { getBoundingClientRect: () => ({ left: 0, right: 300, top: 10, bottom: 50 }) };
  const hits = [1, 2, 3].map(item => Object.assign(new Element(), {
    dataset: { item: String(item) },
    closest: () => ({ classList: { add() {} } }),
    getBoundingClientRect: () => ({ left: 50, right: 110, top: 840, bottom: 900 }),
    scrollIntoView() { scrolls++; },
  }));
  const root = { querySelectorAll: selector => selector === "[data-item]" ? hits : [] };
  locate(root, source, [1, 3]);
  assert.equal(scrolls, 1);
  assert.deepEqual(hits.map(hit => hit.children.length), [1, 0, 1]);
  assert.equal(animations.length, 8);
  for (const { frames, options } of animations) {
    assert.ok(options.duration > 0 && options.duration <= 600);
    for (const frame of frames) assert.deepEqual(Object.keys(frame).sort(), ["opacity", "transform"]);
  }
  globalThis.matchMedia = () => ({ matches: true });
  locate(root, source, [2]);
  assert.equal(hits[1].children[0].children.length, 4);
  assert.equal(animations.length, 8);
});

test("Her iki temada metin ile kullanıldığı zemin arasındaki karşıtlık en az 4,5", () => {
  const css = readFileSync(new URL("../../web/assets/app.css", import.meta.url), "utf8");
  const themes = [...css.matchAll(/:root\s*\{([^}]+)\}/g)];
  assert.equal(themes.length, 2);
  for (const [, theme] of themes) {
    const colors = {};
    for (const [, key, hex] of theme.matchAll(/--(\w+): #([a-f\d]{6});/gi)) {
      const [r, g, b] = hex.match(/../g).map(v => parseInt(v, 16) / 255)
        .map(c => c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4);
      colors[key] = r * .2126 + g * .7152 + b * .0722;
    }
    for (const [text, backgrounds] of Object.entries({
      ink: ["paper", "wash", "wall", "floor", "wood", "trim"],
      muted: ["paper", "wall", "wash", "floor"],
      item: ["paper", "wall", "wood", "trim", "floor", "edge", "fill"],
      anchor: ["paper", "wall", "wood"],
    })) {
      for (const bg of backgrounds) {
        const pair = [colors[text], colors[bg]];
        assert.ok((Math.max(...pair) + .05) / (Math.min(...pair) + .05) >= 4.5, text + "/" + bg);
      }
    }
  }
});

const catalogRow = (id, name, detector_prompt) => ({ item: { id, name, detector_prompt, aliases: [] }, reference_count: 1 });
const byName = (root, name) => tree(root).filter(n => n.name === name);

function addForm(t, overview, reply = async () => ({ id: 9, name: "Farem" })) {
  stubDom(t);
  const sent = [], went = [];
  const ctx = { roomId: 2, status: { max_upload_bytes: 100 }, selectRoom() {}, go: path => went.push(path),
    api: async (path, body) => { sent.push([path, body]); return reply(path, body); } };
  const form = itemEditor(ctx, [{ id: 2, name: "Oda", anchors: [] }], overview);
  form.elements = [];
  const [prompt] = byName(form, "detector_prompt"), [image] = byName(form, "image"), [name] = byName(form, "name");
  byName(form, "where")[0].value = "";  // tarayıcıda boş alan tanımsız değildir
  const [attach, create] = byName(form, "action");
  const choose = (value, files = []) => { prompt.value = value; image.files = files; prompt.oninput(); };
  const pick = radio => { attach.checked = radio === attach; create.checked = radio === create; radio.onchange(); };
  const panel = tree(form).find(n => n.className === "wide item-choice");
  return { form, sent, went, name, attach, create, panel, choose, pick, target: byName(form, "item_id")[0],
    submit: () => form.onsubmit({ preventDefault() {} }) };
}

test("Aynı türden eşya varken seçim yapılmadan kaydedilmez, fotoğraflar eskisine eklenebilir", async t => {
  const f = addForm(t, [catalogRow(4, "Fare", "mouse"), catalogRow(5, "Dune", "book")]);
  f.choose("wallet");
  assert.ok(f.panel.hidden);
  f.choose("computer mouse, mouse");
  assert.match(f.panel.textContent, /“Fare” adlı bir eşyan zaten var/);
  assert.ok(!f.attach.checked && !f.create.checked && f.attach.disabled);  // fotoğraf yokken ona eklenemez
  f.name.value = "Farem";
  await f.submit();
  assert.deepEqual(f.sent, []);
  const files = [new File(["a"], "on.jpg"), new File(["b"], "arka.jpg")];
  f.choose("computer mouse, mouse", files);
  f.pick(f.attach);
  assert.ok(f.name.disabled);
  await f.submit();
  assert.deepEqual(f.sent.map(([path, body]) => [path, body.get("image").name]),
    [["/items/4/references", "on.jpg"], ["/items/4/references", "arka.jpg"]]);
  assert.deepEqual(f.went, ["#/esya/4"]);
});

test("Yeni eşya seçimi tek kayıt açar, yüklenemeyen fotoğrafı ve eklenenleri söyler", async t => {
  const f = addForm(t, [catalogRow(4, "Fare", "mouse"), catalogRow(6, "Ofis faresi", "mouse")], async (path, body) => {
    if (body.get("image")?.name === "bozuk.jpg") throw new Feedback("Fotoğraf okunamadı.");
    return { id: 9, name: "Farem" };
  });
  f.choose("mouse", [new File(["a"], "on.jpg"), new File(["b"], "bozuk.jpg")]);
  f.pick(f.attach);
  assert.ok(!f.target.hidden && !f.target.disabled);
  await f.submit();
  assert.deepEqual(f.sent, []);  // iki aday varken hedef seçilmeli
  f.pick(f.create);
  f.name.value = "Farem";
  await f.submit();
  assert.deepEqual(f.sent.map(([path]) => path), ["/items", "/items/9/references", "/items/9/references"]);
  assert.equal(f.sent[0][1].get("name"), "Farem");
  assert.match(f.form.textContent, /kayıtlı fotoğraflar\non\.jpg\nYüklenemeyenler\nbozuk\.jpg — Fotoğraf okunamadı/);
  assert.deepEqual(f.went, []);
});

test("Kitap eklerken aynı tür sorulmaz", t => {
  const f = addForm(t, [catalogRow(5, "Dune", "book")]);
  f.choose("book");
  assert.ok(f.panel.hidden);
});

test("Birleştirme aynı türü üste alır, sonucu açıklar ve kalan eşyaya gider", async t => {
  stubDom(t);
  const source = { id: 15, name: "Fare", detector_prompt: "mouse" };
  const overview = [{ item: source }, catalogRow(3, "cüzdan", "wallet"), catalogRow(77, "Farem", "computer mouse, mouse"),
    catalogRow(5, "Dune", "book")];
  const sent = [], went = [];
  const form = mergeForm({ api: async (...args) => { sent.push(args); return { id: 77 }; }, go: path => went.push(path) },
    source, overview);
  form.elements = [];
  const [target] = byName(form, "into");
  assert.deepEqual(target.children.map(o => o.textContent), ["Eşya seç", "Farem · aynı tür", "cüzdan"]);
  target.value = "";
  await form.onsubmit({ preventDefault() {} });
  assert.deepEqual(sent, []);
  target.value = "77";
  target.onchange();
  assert.match(form.textContent, /“Fare” silinir\. Fotoğrafları, konumları ve adı “Farem” eşyasına geçer\. Geri alınamaz\./);
  await form.onsubmit({ preventDefault() {} });
  assert.deepEqual([sent, went], [[["/items/15/merge", { into: 77 }]], ["#/esya/77"]]);
  assert.equal(mergeForm({}, source, [{ item: source }, catalogRow(5, "Dune", "book")]), null);
});

test("İkinci mobilya ayarı açıkken eksikler ve çoklu mobilya ipucu güncellenir, kapalıyken eski metin kalır", async t => {
  const Element = stubDom(t);
  const controller = new AbortController();
  const old = { history: globalThis.history, ResizeObserver: globalThis.ResizeObserver };
  globalThis.history = { replaceState() {} };
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  t.after(() => {
    controller.abort();
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const id = "f".repeat(32);
  const base = "/room-drafts/" + id;
  const draft = {
    id, status: "done", room_name: "Yurt odası", note: "Üç yatak var", note_missing: ["Üçüncü yatak"],
    photos: [{ width: 500, height: 500, preview_url: base + "/photos/0" }],
    suggestions: [
      { category: "anchor", type: "bed", name: "Yatak", detector_prompt: "bed", seen_count: 2,
        similar_items: [], selected: true, key: "bed-1", bbox: [50, 50, 250, 250], photo_index: 0,
        image_url: base + "/suggestions/bed-1/image" },
      { category: "item", type: "cup", name: "Bardak", detector_prompt: "cup", seen_count: 2,
        similar_items: [], selected: true, key: "cup-1", bbox: [280, 50, 350, 150], photo_index: 0,
        image_url: base + "/suggestions/cup-1/image" },
    ],
  };

  for (const status of [undefined, { twin_anchors_enabled: false }]) {
    const page = new Element("main");
    await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal, status,
      api: async () => draft, privacy: () => new Element("p"), notice: () => new Element("p") });
    assert.ok(page.textContent.includes(
      "Görüntüde bulamamış olabilirim. Bir odaya aynı türden ikinci mobilyayı da şimdilik ekleyemiyorum."));
    assert.ok(page.textContent.includes("Bu fotoğrafta 2 yatak görünüyor. Şimdilik biri eklenebilir."));
  }

  const page = new Element("main");
  await setup({ id: { draftId: id }, page, title: new Element("h1"), signal: controller.signal,
    status: { twin_anchors_enabled: true }, api: async () => draft, privacy: () => new Element("p"), notice: () => new Element("p") });
  assert.ok(page.textContent.includes(
    "Görüntüde bulamamış olabilirim. Aynı türden iki mobilya, biri senin biri başkasınınsa eklenebiliyor."));
  assert.ok(page.textContent.includes(
    "Bu fotoğrafta 2 yatak görünüyor. İkisini de eklemek için notunda veya konuşmanda ikisini de adıyla söyle."));
  assert.ok(page.textContent.includes("Bu fotoğrafta 2 bardak görünüyor. Şimdilik biri eklenebilir."));
});

test("Yerel modelle yapılan tarama sürerken ve bitince söylenir", () => {
  const obs = { status: "done", local_fallback: true };
  assert.match(localScan({ ...obs, status: "processing" }, true), /ulaşılamadı.*bu bilgisayardaki modelle sürüyor/);
  assert.match(localScan(obs, false), /ulaşılamadı.*bu bilgisayardaki modelle yapıldı.*eksik/);
  const chosen = { status: "done", local_fallback: false, large_local_model: true };
  assert.match(localScan(chosen, false), /^Bu tarama bu bilgisayardaki güçlü modelle \(8B\) yapıldı\.$/);
  assert.match(localScan({ ...chosen, status: "processing" }, true), /^Tarama bu bilgisayardaki güçlü modelle \(8B\) sürüyor/);
  assert.equal(localScan({ ...obs, status: "failed" }, false), "");
  assert.equal(localScan({ ...obs, local_fallback: false }, true), "");
});

test("Güçlü yerel model tuşu yalnızca model tanımlıyken çıkar, seçim hatırlanır ve taramayla gider", async t => {
  const Element = stubDom(t);
  const stored = new Map();
  const old = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
    getItem: key => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value),
  } });
  t.after(() => { if (old) Object.defineProperty(globalThis, "localStorage", old); else delete globalThis.localStorage; });
  const status = { max_upload_bytes: 5, video_max_upload_bytes: 5, vlm_provider: "openai_compat" };
  async function open() {
    const page = new Element("main"), calls = [], updates = [];
    await scans({ id: {}, page, title: new Element("h1"), signal: new AbortController().signal, status,
      notice(format) {
        const node = new Element("p");
        const update = () => { node.textContent = format(status); };
        updates.push(update);
        update();
        return node;
      },
      privacy: () => Object.assign(new Element("p"), { textContent: "BULUTA GİDER" }), go() {}, selectRoom() {},
      api: async (path, body) => {
        if (!body) return path === "/rooms" ? [{ id: 7, name: "Salon" }] : [];
        calls.push(body);
        return { id: 1, room_id: 7 };
      },
    });
    const find = fn => tree(page).find(fn);
    const form = find(n => n.tag === "form");
    form.elements = [];
    find(n => n.type === "file").files = [new File(["123"], "oda.jpg")];
    return { page, calls, updates, control: find(n => n.name === "large_model"),
      cloud: find(n => n.textContent === "BULUTA GİDER"),
      send: () => form.onsubmit({ preventDefault() {} }) };
  }
  let view = await open();
  assert.ok(view.control.disabled && !view.control.checked && !view.page.textContent.includes("Açıkken") && !view.cloud.hidden);
  status.large_model_available = true;
  view.updates.forEach(update => update());
  assert.ok(!view.control.disabled && view.control.role === "switch");
  assert.match(view.page.textContent, /Açıkken taramayı bu bilgisayardaki 8B yapar.*bulut kullanılmaz.*Kapalıyken hızlı bulut taraması/);
  await view.send();
  assert.ok(!view.calls[0].has("large_model"));
  view.control.checked = true;
  view.control.dispatchEvent(new Event("change"));
  assert.ok(view.cloud.hidden);  // buluta gidenleri anlatan metin artık doğru değil
  await view.send();
  assert.equal(view.calls[1].get("large_model"), "true");
  status.vlm_provider = "ollama";
  view = await open();
  assert.ok(view.control.checked && view.cloud.hidden);
  assert.match(view.page.textContent, /Açıkken 8B çalışır.*Kapalıyken.*4B/);
  // Tuş gizliyken eski seçim gönderilmez.
  status.large_model_available = false;
  view.updates.forEach(update => update());
  await view.send();
  assert.ok(!view.calls[0].has("large_model"));
});
