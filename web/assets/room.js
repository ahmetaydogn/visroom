import { Feedback } from "./api.js";
import { deleteButton, editor, el, field, fold, group, hint, link, section } from "./dom.js";
import { anchorEditor, changes, nameInput } from "./forms.js";
import { furniture } from "./scene.js";
import { anchorType, surfaceKinds } from "./places.js";

export async function room(ctx) {
  const id = ctx.id;
  const [rooms, anchors] = await Promise.all([ctx.api("/rooms"), ctx.api(`/rooms/${id}/anchors`)]);
  const current = rooms.find(r => r.id === id);
  if (!current) throw new Feedback("Oda bulunamadı.");
  ctx.selectRoom(id);
  current.anchors = anchors;
  ctx.title.textContent = current.name;
  const name = nameInput(current.name);
  ctx.page.append(link("Tüm odalar", "#/odalar"), ctx.title,
    link("Fotoğraf veya videodan ekle", `#/odalar/kur?room_id=${id}`, "primary action"), fold("Oda adını düzenle",
    editor("Kaydet", [field("Oda adı", name)], async () => {
      await ctx.api(`/rooms/${id}`, changes(current, { name: name.value.trim() }), "PATCH");
      ctx.reload();
    })));
  const places = section("Mobilyalar", hint("Masa, kitaplık gibi sabit mobilyaları ekle. Eşyaların konumu bunlara göre kaydedilir."));
  for (const anchor of anchors) {
    const surface = surfaceKinds.some(([, prompt]) => prompt === anchor.detector_prompt);
    const label = [surface ? "Yerini görsel model belirler" : `Tespit kelimesi: ${anchor.detector_prompt}`, anchor.shelf_levels && `${anchor.shelf_levels} raf`]
      .filter(Boolean).join(" · ");
    const icon = furniture({ type: anchorType(anchor) });
    icon.setAttribute("aria-hidden", "true");
    places.append(el("div", "row furniture-row", el("div", "mini empty", icon),
      el("div", "grow", el("h3", "anchor-name", anchor.name), hint(label),
        fold("Mobilyayı düzenle", anchorEditor(ctx, current, anchor))),
      deleteButton(ctx, "Mobilyayı sil", `“${anchor.name}” silinsin mi?`, `/anchors/${anchor.id}`)));
  }
  places.append(el("h3", "", anchors.length ? "Yeni mobilya" : "İlk mobilyanı ekle"), anchorEditor(ctx, current));
  if (anchors.length) places.append(group(link("Eşyalarımı aç", "#/"), link("Bu odayı tara", "#/tara")));
  ctx.page.append(places, deleteButton(ctx, "Odayı sil", `“${current.name}” odası silinsin mi?`, `/rooms/${id}`,
    () => ctx.go("#/odalar")));
}
