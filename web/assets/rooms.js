import { Feedback, requireRoom, roomCatalog } from "./api.js";
import { deleteButton, editor, el, field, fold, hint, link, section } from "./dom.js";
import { locationInput, nameInput, roomSelect } from "./forms.js";
import { parseStackTitles } from "./format.js";

function stackEditor(ctx, rooms) {
  const name = nameInput("Kitap yığını");
  const room = roomSelect(ctx, rooms);
  const titles = Object.assign(el("textarea"), { rows: 5, required: true, name: "titles" });
  return editor("Yığını kaydet", [
    field("Yığın adı", name), field("Oda", room),
    field("Her satıra bir kitap yaz. En üstteki kitap ilk satırda olsun.", titles, true), locationInput(),
  ], async output => {
    const roomId = requireRoom(room.value);
    const books = parseStackTitles(titles.value);
    if (!books.length) throw new Feedback("En az bir kitap adı yaz.", "titles");
    await ctx.api("/stacks", {
      name: name.value.trim(), room_id: roomId, titles: books,
      where: output.closest("form").elements.where.value.trim() || null,
    });
    ctx.reload();
  });
}

export async function rooms(ctx) {
  const [list, stacks] = await Promise.all([roomCatalog(ctx.api), ctx.api("/stacks")]);
  const name = nameInput();
  const create = editor("Oda ekle", [field("Oda adı", name)], async () => {
    const created = await ctx.api("/rooms", { name: name.value.trim() });
    ctx.selectRoom(created.id);
    ctx.go(`#/odalar/${created.id}`);
  });
  ctx.title.textContent = "Odalar";
  ctx.page.append(ctx.title);
  if (!list.length) ctx.page.append(el("h2", "", "İlk odanı ekle"));
  ctx.page.append(link("Fotoğraf veya videodan oda kur", "#/odalar/kur", "primary action"), fold("Elle ekle", create));
  for (const room of list) {
    ctx.page.append(el("div", "row", link(room.name, `#/odalar/${room.id}`, "grow room-link"),
      hint(room.anchors.length ? `${room.anchors.length} mobilya` : "Mobilya ekle")));
  }
  const piles = section("Kitap yığınları", hint("Yığınlar tüm odalar için ortaktır. Kitaplar üstten alta sıralanır."));
  for (const stack of stacks) {
    piles.append(el("div", "row", el("div", "grow", el("h3", "", stack.name),
      el("ol", "", ...stack.members.map(member => el("li", "", link(member.item_name, `#/esya/${member.item_id}`))))),
      deleteButton(ctx, "Yığını sil", `“${stack.name}” silinsin mi? Kitaplar ve konum geçmişi kalır.`, `/stacks/${stack.id}`)));
  }
  if (list.length) piles.append(el("h3", "", "Yığın ekle"), stackEditor(ctx, list));
  if (list.length || stacks.length) ctx.page.append(piles);
}
