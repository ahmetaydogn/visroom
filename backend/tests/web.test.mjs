import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { readFileSync } from "node:fs";
import { locate } from "../../web/assets/scene.js";
import {
  ageLabel, answerSummary, deletionLines, imageAllowed, parseStackTitles, privacy, scanError, scanLabel, scanTitle,
  time, visualProvider,
} from "../../web/assets/format.js";
import {
  anchorKinds, anchorType, groupPlaces, itemKinds, itemType, riserLevels, shelfLevel, windowSlot,
} from "../../web/assets/places.js";
import { Feedback, mapErrors, message, poll, removeRecord, request, scanUpload } from "../../web/assets/api.js";
import { changes } from "../../web/assets/forms.js";
import { showError, whileDisabled, wait } from "../../web/assets/dom.js";
import { active, scanRooms, stateLabel } from "../../web/assets/scans.js";
import { resultText } from "../../web/assets/scan.js";
import { sendVoice } from "../../web/assets/voice.js";
import "../../web/assets/home.js";
import { lastPlace } from "../../web/assets/item.js";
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
  for (const [, prompt, type] of anchorKinds) assert.equal(anchorType({ detector_prompt: prompt }), type);
  assert.equal(itemType("something, OPEN NOTEBOOK"), "notebook");
  assert.equal(itemType("earbuds case"), "case");
  assert.equal(itemType("unlisted"), "tag");
  assert.equal(anchorType({ detector_prompt: "unlisted" }), "surface");
  assert.equal(anchorType({ detector_prompt: "cabinet", shelf_levels: 4 }), "shelf");
  for (const [label, expected] of [["Termos", "thermos, bottle, water bottle"], ["Defter", "open notebook"],
    ["Sehpa", "stool"], ["Komodin", "nightstand, dresser, cabinet"]]) {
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
  for (const scan of [false, true]) assert.doesNotMatch(privacy(null, scan), /bu bilgisayarda|bulut/);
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
    constructor(tag) { super(); this.tag = tag; }
    append(...nodes) { this.children.push(...nodes); }
    set textContent(text) { this.children = [text]; }
    get textContent() { return this.children.map(child => child.textContent ?? child).join(""); }
    setAttribute(key, value) { this[key] = value; }
    removeAttribute(key) { delete this[key]; }
    focus() { this.focused = true; }
  }
  const old = { Node: globalThis.Node, document: globalThis.document };
  globalThis.Node = Element;
  globalThis.document = { createElement: tag => new Element(tag), createTextNode: () => new Element("text") };
  t.after(() => {
    for (const [key, value] of Object.entries(old)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  return Element;
}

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
