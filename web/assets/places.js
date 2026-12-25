// Ad, önerilen tespit kelimeleri, çizim türü ve diğer yaygın yazımlar.
export const itemKinds = [
  ["Termos", "thermos, bottle, water bottle", "bottle", "flask, vacuum flask, plastic bottle"],
  ["Defter", "open notebook", "notebook", "notebook, spiral notebook"],
  ["Kulaklık kutusu", "earbuds case", "case", "earbud case, earphone case, airpods case, charging case"],
  ["Kulaklık", "headphones", "headphones", "headset, headphone, earbuds, earphones"],
  ["Oyun kumandası", "game controller", "gamepad", "gamepad, controller, video game controller, joystick"],
  ["Cüzdan", "wallet", "wallet"],
  ["Kol saati", "wristwatch", "watch", "watch, wrist watch, smart watch, smartwatch"],
  ["Dizüstü bilgisayar", "laptop", "laptop", "laptop computer, notebook computer"],
  ["Telefon", "cell phone", "phone", "phone, smartphone, mobile phone"],
  ["Tablet", "tablet", "tablet", "tablet computer, ipad"],
  ["Anahtar", "keys", "key", "key, keychain, key ring"],
  ["Bardak", "cup, mug", "cup", "glass, drinking glass"],
  ["Kalem", "pen, pencil", "pen"],
  ["Çanta", "backpack, bag", "bag", "handbag, shoulder bag"],
  ["Gözlük", "glasses", "glasses", "eyeglasses, sunglasses"],
  ["Klavye", "keyboard", "keyboard", "computer keyboard"],
  ["Fare", "mouse", "mouse", "computer mouse"],
  ["Mikrofon", "microphone", "mic", "mic"],
  ["Kumanda", "remote control", "remote", "remote, tv remote"],
  ["Kitap", "book", "book", "books"],
];

export const anchorKinds = [
  ["Çalışma masası", "desk, table", "desk", "dining table, computer desk, office desk"],
  ["Kitaplık", "bookshelf, shelving unit", "shelf", "bookcase, shelf, shelves, book shelf"],
  ["Sandalye", "chair", "chair", "office chair, desk chair"],
  ["Yatak", "bed", "bed"],
  ["Koltuk", "sofa, couch", "sofa", "armchair, arm chair"],
  ["Sehpa", "stool", "stool", "side table"],
  ["Orta sehpa", "coffee table", "coffeetable"],
  ["Komodin", "nightstand, dresser, cabinet", "nightstand", "bedside table, night stand"],
  ["TV ünitesi", "tv stand, tv cabinet", "tvstand", "media console"],
  ["Dolap", "closet, wardrobe", "wardrobe"],
];

// Dedektör bu iki yeri bulamaz. Tarama, görsel modelin cevabıyla kendisi ekler.
export const surfaceKinds = [
  ["Zemin", "floor", "floor", "ground"],
  ["Duvar rafı", "wall shelf", "wallshelf", "floating shelf, wall mounted shelf"],
];

export const words = prompt => prompt.toLowerCase().split(",").map(s => s.trim().replace(/\s+/g, " ")).filter(Boolean);
export const bookPrompt = prompt => /(^|[^\p{L}\p{N}_])books?($|[^\p{L}\p{N}_])/iu.test(prompt);

export function bookIds(overview, stacks) {
  const ids = new Set(stacks.flatMap(stack => stack.members.map(member => member.item_id)));
  for (const { item } of overview) if (bookPrompt(item.detector_prompt)) ids.add(item.id);
  return ids;
}

export function sharedPrompt(first, second) {
  const keys = words(first);
  return words(second).some(key => keys.includes(key));
}

function lookup(kinds) {
  const map = new Map();
  for (const [, prompt, type, extra = ""] of kinds) {
    for (const word of words(prompt + "," + extra)) map.set(word, type);
  }
  return prompt => words(prompt).map(word => map.get(word)).find(Boolean);
}

const lookupItem = lookup(itemKinds);
const lookupAnchor = lookup([...anchorKinds, ...surfaceKinds]);
export const itemType = prompt => lookupItem(prompt) ?? "tag";
export const anchorType = anchor => anchor.shelf_levels ? "shelf" : lookupAnchor(anchor.detector_prompt) ?? "surface";

const looseBook = ({ stack, rows }) => !stack && itemType(rows[0].item.detector_prompt) === "book";

export function onlyBookSpines(groups) {
  return groups.every(looseBook);
}

// Katların toplamına bak: kitaplar katlara dağılınca adlı sırtlar kitaplığı odanın beş katı boya çıkarıyordu.
const PACK_AFTER = 8;
export const crowdedShelf = shelves => shelves.flatMap(({ groups }) => groups.filter(looseBook)).length > PACK_AFTER;

// Kalabalık kitaplıkta kitapları ince sırtlara çevir. Yığınlar ve diğer eşyalar kendi boyutunda kalır.
export function packBooks(groups, crowded) {
  return crowded
    ? { packed: groups.filter(looseBook).map(({ rows }) => rows[0]), rest: groups.filter(group => !looseBook(group)) }
    : { packed: [], rest: groups };
}

export function shelfLevel(place, anchor) {
  const level = place.shelf_level;
  return Number.isSafeInteger(level) && level > 0 && (!anchor.shelf_levels || level <= anchor.shelf_levels) ? level : null;
}

// Tarayıcı önce gerçek ad ve çizim genişlikleriyle satırları dizer. Ortak tabanları
// birer kez destekle. Son satır zaten tablanın, rafın veya zeminin üzerinde.
export function riserLevels(bottoms) {
  const levels = [];
  for (const bottom of bottoms) {
    if (!levels.length || bottom - levels.at(-1) > 1) levels.push(bottom);
  }
  return levels.slice(0, -1);
}

// Başlığın üstünde gerçekten boş kalan bölgeyi kullan. Aynı sırada kitaplık olmalı.
export function windowSlot(spaces, width, height) {
  const shelves = spaces.filter(space => space.shelf);
  return spaces.reduce((best, space, index) => {
    if (space.shelf || space.width < width || space.height < height) return best;
    if (!shelves.some(shelf => Math.abs(shelf.top - space.top) < 1)) return best;
    return best < 0 || space.width > spaces[best].width ? index : best;
  }, -1);
}

function zone(block, place) {
  switch (place.relation) {
    case "on": return block.top;
    case "under": return block.under;
    case "near":
    case "next_to": return block.side;
    case "inside": {
      const level = shelfLevel(place, block.anchor);
      if (!level) return block.unknown;
      if (!block.levels.has(level)) block.levels.set(level, []);
      return block.levels.get(level);
    }
  }
}

// Her kaydı yalnızca kendi bölgesindeki yığına al. Başka yere taşınan kitabı geri taşıma.
function arrange(rows, membership) {
  const groups = [];
  const stacks = new Map();
  for (const row of rows) {
    const entry = membership.get(row.item.id);
    if (!entry) {
      groups.push({ rows: [row] });
      continue;
    }
    const { stack } = entry;
    if (!stacks.has(stack.id)) {
      const group = { stack, rows: [] };
      stacks.set(stack.id, group);
      groups.push(group);
    }
    stacks.get(stack.id).rows.push(row);
  }
  for (const group of stacks.values()) {
    group.rows.sort((a, b) => membership.get(a.item.id).position - membership.get(b.item.id).position);
  }
  return groups;
}

export function groupPlaces(rooms, items, stacks) {
  const membership = new Map();
  for (const stack of stacks) {
    for (const member of stack.members) {
      if (!membership.has(member.item_id)) membership.set(member.item_id, { stack, position: member.position });
    }
  }
  const byId = new Map();
  const scenes = rooms.map(room => {
    const blocks = room.anchors.map(anchor => {
      const block = { anchor, type: anchorType(anchor), top: [], side: [], under: [], unknown: [], levels: new Map(), count: 0 };
      byId.set(anchor.id, block);
      return block;
    });
    return { room, blocks };
  });
  const unseen = [];
  for (const row of items) {
    const block = byId.get(row.last_seen?.anchor_id);
    const target = block && zone(block, row.last_seen);
    if (!target) unseen.push(row);
    else {
      target.push(row);
      block.count++;
    }
  }
  for (const block of byId.values()) {
    const { levels, anchor } = block;
    // API raf sayısını sınırlamıyor. Çok uzun boş aralıkları tek satırla göster.
    block.shelves = [];
    let next = anchor.shelf_levels;
    function emptyUntil(end) {
      if (next - end > 500) {
        block.shelves.push({ level: `${next}–${end + 1}`, groups: [] });
        next = end;
      }
      while (next > end) block.shelves.push({ level: next--, groups: [] });
    }
    for (const level of [...levels.keys()].sort((a, b) => b - a)) {
      if (anchor.shelf_levels) emptyUntil(level);
      block.shelves.push({ level, groups: arrange(levels.get(level), membership) });
      next = level - 1;
    }
    if (anchor.shelf_levels) emptyUntil(0);
    if (block.unknown.length) block.shelves.push({ level: null, groups: arrange(block.unknown, membership) });
    for (const key of ["top", "side", "under"]) block[key] = arrange(block[key], membership);
  }
  for (const scene of scenes) scene.blocks.sort((a, b) => Number(!a.count) - Number(!b.count));
  return { scenes, unseen };
}
