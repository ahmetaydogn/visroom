import { el, fold, link } from "./dom.js";
import { ageLabel, relations, time } from "./format.js";
import { crowdedShelf, groupPlaces, itemType, onlyBookSpines, packBooks, riserLevels, windowSlot } from "./places.js";
import { back, bookSpine, front, legs, objectDrawing, risers, roomWindow } from "./drawings.js";

function token({ item, last_seen: place }, stacked) {
  const type = stacked ? "book" : itemType(item.detector_prompt);
  const age = ageLabel(place.seen_at);
  const a = link(null, `#/esya/${item.id}`, "token" + (age ? " old" : ""));
  a.dataset.item = item.id;
  const label = [item.name, place.title, place.relation === "inside" && relations.inside,
    place.room_name, time(place.seen_at), age].filter(Boolean).join(", ");
  a.setAttribute("aria-label", label);
  a.title = label;
  const caption = el("span", "caption");
  if (type !== "book") caption.append(el("span", "object-name", item.name));
  if (!["on", "inside"].includes(place.relation)) caption.append(el("small", "", relations[place.relation]));
  if (age) caption.append(el("small", "", age));
  if (!stacked && caption.childElementCount) a.append(caption);
  if (type === "book") {
    const spine = el("span", "spine", bookSpine(stacked), stacked && caption.childElementCount ? caption : null,
      el("span", "book-title", item.name));
    spine.setAttribute("aria-hidden", "true");
    a.append(spine);
  } else {
    a.append(objectDrawing(type, item.name));
  }
  return a;
}

function items(groups, zone) {
  return el("div", "objects " + zone, ...groups.map(({ rows, stack }) => {
    if (!stack) return token(rows[0], false);
    const pile = el("div", "pile", ...rows.map(row => token(row, true)));
    pile.setAttribute("role", "group");
    pile.setAttribute("aria-label", stack.name + " · üstten alta");
    return pile;
  }));
}

// İnce sırta dokunmak zor. Adlar ve bağlantılar başlığın altındaki listede, sırtlar yalnızca çizimdir.
function packedBooks(rows) {
  const shelf = el("div", "objects shelf-items packed", ...rows.map(({ item, last_seen: place }) => {
    const spine = el("span", "token" + (ageLabel(place.seen_at) ? " old" : ""), el("span", "spine", bookSpine(false)));
    spine.dataset.item = item.id;
    spine.title = item.name;
    return spine;
  }));
  shelf.setAttribute("aria-hidden", "true");
  shelf.onclick = () => {
    const names = shelf.closest(".unit")?.querySelector(".book-names");
    if (names) names.open = !names.open;
  };
  return shelf;
}

// Bir sıra raf boyunca daralır. Daha fazlası seçilemeyecek kadar incelir, yeni sıraya geçsin.
const ROW = 60;
const bookRows = books => Array.from({ length: Math.ceil(books.length / ROW) }, (_, i) => books.slice(i * ROW, (i + 1) * ROW));

function bookNames(shelves) {
  const crowded = crowdedShelf(shelves);
  const rows = shelves.flatMap(({ level, groups }) => packBooks(groups, crowded).packed.map(({ item }) => ({ item, level })));
  if (!rows.length) return null;
  rows.sort((a, b) => a.item.name.localeCompare(b.item.name, "tr"));
  const names = fold(`Kitapların adları (${rows.length})`, el("ul", "", ...rows.map(({ item, level }) =>
    el("li", "", link(item.name, `#/esya/${item.id}`, "item-name"), level && el("small", "", `${level}. raf`)))));
  names.classList.add("book-names");
  return names;
}

export function furniture({ type, shelves = [], top = [], under = [] }) {
  const crowded = crowdedShelf(shelves);
  const body = el("div", "furniture " + type + (crowded ? " crowded" : ""));
  const surface = items(top, "surface-items");
  const rest = back(type);
  if (rest) {
    rest.classList.add("back");
    surface.prepend(rest);
  }
  const board = front(type);
  board.classList.add("front");
  body.append(surface, board);
  if (type === "shelf" && !shelves.length) body.append(el("div", "level blank"));
  for (const { level, groups } of shelves) {
    const { packed, rest } = packBooks(groups, crowded);
    const zone = onlyBookSpines(rest) ? "shelf-items spines" : "shelf-items";
    body.append(el("div", groups.length ? "level" : "level blank",
      el("small", "level-label" + (level ? "" : " unknown"), level ? `${level}. raf` : "Katı bilinmiyor"),
      rest.length ? items(rest, zone) : null, ...bookRows(packed).map(packedBooks)));
  }
  const space = items(under, "under");
  space.prepend(legs(type));
  body.append(space);
  return body;
}

function unit(block) {
  const { anchor, count, side } = block;
  const floor = el("div", "ground", furniture(block), side.length ? items(side, "side") : null);
  const heading = el("h3", "", anchor.name, el("small", "", count ? `${count} eşya` : "Boş"));
  return el("div", count ? "unit" : "unit empty", el("div", "wall-space"), heading,
    block.shelves ? bookNames(block.shelves) : null, floor);
}

export function drawSetup(anchors, items) {
  const { scenes } = groupPlaces([{ anchors }], [], []);
  const stage = el("div", "stage", ...scenes[0].blocks.map(unit));
  const pending = el("div", "ground pending-items", ...items.map(item =>
    el("span", "token", el("span", "caption", item.name), objectDrawing(item.type ?? itemType(item.detector_prompt), item.name))));
  return el("div", "setup-scene", stage, items.length ? el("p", "hint", "Yeri henüz bilinmeyen eşyalar") : null, pending);
}

export function focusRoomHeading(page, id) {
  const heading = page.querySelector(`#scene-room-${id}`);
  if (!heading) return false;
  heading.scrollIntoView({ block: "start", behavior: "instant" });
  heading.focus({ preventScroll: true });
  return true;
}

// Tarama bitince başlık ve tarama bağlantıları yerlerinde kalır. Yalnızca
// mobilyaları ve henüz görülmeyen eşyaları yeniden çiz.
export function roomScene(rooms, stacks, scanLists) {
  const root = el("div", "scenes");
  const stages = new Map();
  for (const room of rooms) {
    const title = el("h2", "", link(room.name, `#/odalar/${room.id}`));
    title.id = "scene-room-" + room.id;
    title.tabIndex = -1;
    const area = el("section", "room", el("div", "heading", title, scanLists.get(room.id)));
    if (room.anchors.length) {
      const stage = el("div", "stage");
      stages.set(room.id, stage);
      area.append(stage, el("div", "key",
        el("span", "", "Çizim temsilidir, yerler kayıtlardan gelir."), el("span", "item-name", "Eşya"),
        el("span", "anchor-name", "Mobilya"), el("span", "", "Son 7 günde görülenler dolu, daha eskiler yalnızca konturla gösterilir.")));
    } else {
      area.append(link("Bu odaya mobilya ekle", `#/odalar/${room.id}`));
    }
    root.append(area);
  }
  const pending = el("section");
  root.append(pending);
  function update(overview) {
    const { scenes, unseen } = groupPlaces(rooms, overview, stacks);
    for (const { room, blocks } of scenes) stages.get(room.id)?.replaceChildren(...blocks.map(unit));
    pending.hidden = !unseen.length;
    pending.replaceChildren(el("h2", "", "Henüz görülmedi"),
      ...unseen.map(({ item }) => el("div", "row", link(item.name, `#/esya/${item.id}`, "item-name"))));
  }
  return { root, update };
}

// Ek çizimler mutlak konumlu. Boyutları ve satır kırılmalarını değiştirmezler.
function decorate(stage) {
  const slots = [...stage.querySelectorAll(".wall-space")];
  const spaces = slots.map(slot => {
    const { top, width, height } = slot.getBoundingClientRect();
    return { top, width, height, shelf: !!slot.parentNode.querySelector(".shelf") };
  });
  const target = slots[windowSlot(spaces, 168, 108)];
  const supports = [...stage.querySelectorAll(".objects")].map(area => {
    const { top, width, height } = area.getBoundingClientRect();
    const groups = area.querySelectorAll(":scope > .token, :scope > .pile");
    const levels = riserLevels([...groups].map(group => group.getBoundingClientRect().bottom - top));
    return { area, width, height, levels };
  });
  stage.querySelector(".window")?.remove();
  target?.append(roomWindow());
  for (const { area, width, height, levels } of supports) {
    area.querySelector(".risers")?.remove();
    if (levels.length && width > 10) area.append(risers(width, height, levels));
  }
}

export function observeScene(root, signal) {
  const observer = new ResizeObserver(entries => {
    const stages = new Set(entries.map(entry => entry.target.closest(".stage")));
    for (const stage of stages) if (stage?.isConnected) decorate(stage);
  });
  function observe() {
    observer.disconnect();
    for (const node of root.querySelectorAll(".objects, .wall-space")) observer.observe(node);
  }
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  observe();
  return observe;
}

export function clearFinder(root) {
  for (const node of root.querySelectorAll(".finder")) node.remove();
  for (const node of root.querySelectorAll(".found")) node.classList.remove("found");
}

export function locate(root, source, ids) {
  clearFinder(root);
  const wanted = new Set(ids);
  const hits = [...root.querySelectorAll("[data-item]")].filter(node => wanted.has(Number(node.dataset.item)));
  if (!hits.length) return;
  // Kaydırmadan önce kutunun ekrandaki yerini sakla. Uzun yanıtlarda da uçuş buradan başlar.
  const origin = source.getBoundingClientRect();
  const first = hits[0].getBoundingClientRect();
  const answer = root.parentNode?.querySelector(".answer");
  const bottom = document.querySelector?.("nav")?.getBoundingClientRect().top;
  const limit = bottom > window.innerHeight / 2 ? bottom : window.innerHeight;
  if (first.top < (answer?.offsetHeight ?? 0) + 6 || first.bottom > limit - 6) {
    hits[0].scrollIntoView({ behavior: "instant", block: "center" });
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  // Bütün ölçümleri önce al. Yüz eşyalı ters sorguda her köşe için yerleşimi yeniden hesaplama.
  const targets = hits.map(node => node.getBoundingClientRect());
  hits.forEach((node, index) => {
    node.closest(".unit").classList.add("found");
    const frame = el("span", "finder");
    frame.setAttribute("aria-hidden", "true");
    node.append(frame);
    for (const x of ["left", "right"]) {
      for (const y of ["top", "bottom"]) {
        const corner = el("i", x + " " + y);
        frame.append(corner);
        if (reduced || !corner.animate) continue;
        const dx = origin[x] - targets[index][x];
        const dy = origin[y] - targets[index][y];
        corner.animate([
          { transform: `translate(${dx}px, ${dy}px)`, opacity: 0.45 },
          { transform: "translate(0, 0)", opacity: 1 },
        ], { duration: 540, easing: "cubic-bezier(.2,.72,.22,1)" });
      }
    }
  });
}
