import { request, message } from "./api.js";
import { bytes, visualProvider, privacy } from "./format.js";
import { button, el, link, status } from "./dom.js";
import { home } from "./home.js";
import { focusRoomHeading } from "./scene.js";
import { item } from "./item.js";
import { scans } from "./scans.js";
import { scan } from "./scan.js";
import { rooms } from "./rooms.js";
import { room } from "./room.js";
import { setup, setupRoute } from "./setup.js";

const screen = document.getElementById("screen");
const system = document.getElementById("system");
const refresh = document.getElementById("refresh");
const names = { ollama: "yerel", openai_compat: "bulut", off: "kapalı" };
let current;
let selectedRoom;
let pendingRoom;

function displayStatus(ctx, data) {
  ctx.status = data;
  const s = data;
  const language = names[s?.llm_provider] ?? "bilinmiyor";
  const visual = names[visualProvider(s)] ?? "bilinmiyor";
  const full = `Görsel model ${visual} · Dil modeli ${language}`;
  const short = visual === language ? `Modeller ${visual}` : `Görsel ${visual} · Dil ${language}`;
  const models = document.getElementById("models");
  models.replaceChildren(el("span", "full-models", full), el("span", "short-models", short));
  models.title = full;
  document.getElementById("warning").textContent = !s ? "Sistem durumu alınamadı. Model bilgilerini yenilemeyi dene." :
    !s.redis_ok ? "Kuyruğa ulaşılamıyor. Tarama, ses ve referans işleri bekleyebilir." :
    !s.workers ? "İşleyici çalışmıyor. Tarama, ses ve referans işlemleri bekliyor." : "";
  const counts = document.getElementById("counts");
  const description = s ? [
    `${s.rooms} oda, ${s.anchors} mobilya, ${s.items} eşya, ${s.sightings} konum`,
    `${s.queued_observations} tarama sırada, ${s.processing_observations} tarama işleniyor`,
    s.redis_ok && `${s.workers} işleyici · Kuyrukta ${s.queue_visroom} görüntü ve ${s.queue_voice} ses işi`,
    `Medya alanı ${bytes(s.media_bytes)}`,
  ].filter(Boolean).join("\n") : "Bilgi alınamadı.";
  if (counts.textContent !== description) counts.textContent = description;
  for (const target of ctx.notices) target.update(s);
}

function monitor(ctx) {
  let pending = false;
  async function loadStatus() {
    if (pending || ctx.signal.aborted) return;
    refresh.disabled = pending = true;
    let data;
    try {
      data = await ctx.api("/status");
    } catch {
      data = null;
    } finally {
      pending = false;
      if (!ctx.signal.aborted) {
        refresh.disabled = false;
        displayStatus(ctx, data);
      }
    }
  }
  refresh.onclick = ctx.refresh = loadStatus;
  loadStatus();
  const timer = setInterval(loadStatus, 30000);
  ctx.signal.addEventListener("abort", () => clearInterval(timer), { once: true });
}

function route(hash) {
  const draft = setupRoute(hash);
  if (draft) return [setup, "#/odalar", draft];
  const match = /^#\/(esya|tara|odalar)(?:\/([1-9]\d*))?$/.exec(hash);
  if (hash === "#/" || !hash) return [home, "#/"];
  if (!match) return [];
  const [, page, key] = match;
  const id = Number(key);
  if (key && !Number.isSafeInteger(id)) return [];
  if (page === "esya") return id ? [item, "#/", id] : [];
  if (page === "odalar") return [id ? room : rooms, "#/odalar", id];
  return [id ? scan : scans, "#/tara", id];
}

async function render() {
  current?.abort();
  current = new AbortController();
  const { signal } = current;
  const [view, tab, id] = route(location.hash);
  const focusRoom = view === home && pendingRoom;
  pendingRoom = undefined;
  const page = el("div", "page");
  const title = el("h1");
  title.tabIndex = -1;
  const ctx = {
    signal, id, page, title, notices: [], roomId: selectedRoom,
    api: (path, body, method) => request(signal, path, body, method),
    selectRoom(id) { if (!signal.aborted) selectedRoom = Number(id); },
    go(path, { focusRoom } = {}) {
      if (signal.aborted) return;
      pendingRoom = focusRoom;
      location.hash = path;
    },
    reload() { if (!signal.aborted) render(); },
    notice(format) {
      const node = el("p", "hint");
      const update = data => { node.textContent = format(data); };
      this.notices.push({ update });
      update(this.status);
      return node;
    },
    privacy(scan) { return this.notice(data => privacy(data, scan)); },
  };
  system.open = false;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash === tab) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  screen.replaceChildren(status("Yükleniyor…"));
  monitor(ctx);
  try {
    if (view) await view(ctx);
    else {
      title.textContent = "Sayfa bulunamadı";
      page.append(title, link("Eşyalarıma dön", "#/"));
    }
  } catch (error) {
    title.textContent = "Sayfa açılamadı";
    page.replaceChildren(title, status(message(error)), button("Yeniden dene", ctx.reload), link("Eşyalarıma dön", "#/"));
  }
  if (signal.aborted) return;
  screen.replaceChildren(page);
  document.title = title.textContent + " · Visroom";
  if (focusRoom && focusRoomHeading(page, focusRoom)) return;
  window.scrollTo(0, 0);
  title.focus({ preventScroll: true });
}

window.addEventListener("hashchange", render);
window.addEventListener("pagehide", () => current?.abort());
window.addEventListener("pageshow", event => { if (event.persisted) render(); });
render();
