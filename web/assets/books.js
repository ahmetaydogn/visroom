import { message } from "./api.js";
import { button, el, fold, group, hint, input, section, status } from "./dom.js";

export function bookSummary({ added, skipped, unlocated }) {
  const parts = [`${added.length} kitap eklendi.`];
  if (unlocated) parts.push(`${unlocated} kitap için konum kaydedilemedi.`);
  if (skipped.length) parts.push(`Kayıtlı veya tekrarlanan adlar atlandı. ${skipped.join(", ")}`);
  return parts.join(" ");
}

export function bookSelection(ctx, path, books, saved, previous = new Map()) {
  const rows = new Map();
  const sure = [], uncertain = [];
  const output = status();
  const submit = el("button", "primary");
  const all = button("Tümünü seç", () => selectAll(true));
  const clear = button("Seçimi temizle", () => selectAll(false), "quiet");
  let busy = false;

  for (const book of books) {
    const { key, title, author, anchor_name: anchor, shelf_level: level } = book;
    const old = previous.get(key);
    const check = input("select-" + key, "", { type: "checkbox", checked: old ? old.check.checked : book.sure });
    const name = input(key, "Kitap adı", { value: old?.name.value ?? title, maxLength: 200 });
    check.setAttribute("aria-label", `“${title}” kitabını seç`);
    name.setAttribute("aria-label", `Kitap adı · ${title}`);
    check.onchange = update;
    const meta = [author, anchor || "Konum bilinmiyor", level && `${level}. raf`].filter(Boolean).join(" · ");
    const row = el("div", "book-choice", el("label", "", check), el("div", "", name, el("small", "", meta)));
    (book.sure ? sure : uncertain).push(row);
    rows.set(key, { check, name, sure: book.sure });
  }

  const details = fold(`Emin olunamayanlar (${uncertain.length})`, ...uncertain);
  if (!sure.length) details.open = true;
  const small = books.some(book => !book.readable) &&
    hint("Raf fotoğrafta küçük kaldığı için bazı adlar uydurma olabilir. Rafa yaklaşıp yeniden çekersen daha doğru okunur.");
  const form = el("form", "book-list", small, group(all, clear), ...sure, uncertain.length ? details : null,
    el("div", "book-actions", submit, output));
  function selectAll(checked) {
    for (const { check } of rows.values()) check.checked = checked;
    if (checked) details.open = true;
    update();
  }
  function update() {
    const count = [...rows.values()].filter(row => row.check.checked).length;
    submit.textContent = busy ? "Ekleniyor…" : `${count} kitabı ekle`;
    submit.disabled = busy || !count || count > 200;
    output.textContent = count > 200 ? "Tek seferde en fazla 200 kitap seçebilirsin." : "";
  }
  function setBusy(value) {
    busy = value;
    all.disabled = clear.disabled = value;
    for (const { check, name } of rows.values()) check.disabled = name.disabled = value;
    update();
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const selected = [];
    for (const [key, row] of rows) {
      if (!row.check.checked) continue;
      const name = row.name.value.trim();
      if (!name) {
        if (!row.sure) details.open = true;
        output.textContent = "Seçtiğin kitaba bir ad yaz.";
        row.name.focus();
        return;
      }
      selected.push({ key, name });
    }
    setBusy(true);
    let result;
    try {
      result = await ctx.api(path, { books: selected });
    } catch (error) {
      setBusy(false);
      if (!ctx.signal.aborted) output.textContent = message(error);
      return;
    }
    if (!ctx.signal.aborted) await saved(result, rows);
  };
  update();
  return section("Raftan okunan kitaplar", form);
}
