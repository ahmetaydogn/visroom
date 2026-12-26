import { message, poll } from "./api.js";
import { bookSelection, bookSummary } from "./books.js";
import { button, deleteButton, el, fold, hint, imageLink, link, section, sighting, status, wait } from "./dom.js";
import { localFallback, scanError, scanTitle, time } from "./format.js";
import { active, retryButton, stateLabel } from "./scans.js";

export function resultText(rows) {
  const located = rows.filter(row => row.relation != null && row.anchor_id != null).length;
  const uncertain = rows.length - located;
  return (located ? `${located} eşyanın konumu doğrulandı.` : "Konumu doğrulanan eşya bulunamadı.") +
    (uncertain ? ` ${uncertain} eşya görüldü ama konumu belirsiz.` : "");
}

export async function scan(ctx) {
  const path = `/observations/${ctx.id}`;
  const [first, rooms] = await Promise.all([ctx.api(path), ctx.api("/rooms")]);
  const room = rooms.find(r => r.id === first.room_id);
  ctx.title.textContent = scanTitle(first.source);
  const state = status();
  const sightings = el("div");
  const results = section("Sonuçlar", sightings);
  const summary = status();
  summary.tabIndex = -1;
  const choices = el("div");
  const progress = status();
  const privacy = ctx.privacy(true);
  const fallback = status();
  const technical = el("div");
  ctx.page.append(link("Tarama geçmişi", "#/tara"), ctx.title,
    el("div", "row", first.source === "photo" && imageLink(path + "/image", "Tarama önizlemesi"),
      el("div", "grow", hint(`${room?.name ?? "Oda bilinmiyor"} · ${time(first.created_at)}`), state)),
    privacy, fallback, progress, technical, results, summary, choices,
    deleteButton(ctx, "Taramayı sil", "Bu tarama silinsin mi?", path, () => ctx.go("#/tara")));

  async function loadResults(previous) {
    const rows = await ctx.api(path + "/sightings");
    sightings.replaceChildren(status(resultText(rows)), ...rows.map(row => sighting(ctx, row, row.item)));
    const books = await ctx.api(path + "/books");
    choices.replaceChildren();
    if (books.length) choices.append(bookSelection(ctx, path + "/books", books, saved, previous));
  }

  async function saved(result, previous) {
    summary.textContent = bookSummary(result);
    choices.replaceChildren();
    ctx.refresh();
    await loadResults(previous).catch(failed);
    if (!ctx.signal.aborted) summary.focus();
  }

  async function display(obs) {
    const note = localFallback(obs, active(obs));
    if (fallback.textContent !== note) fallback.textContent = note;
    privacy.hidden = active(obs) ? Boolean(note) : !obs.retryable;
    const label = obs.status === "failed" ? "Tarama tamamlanamadı" : stateLabel(obs);
    if (state.textContent !== label) state.textContent = label;
    results.hidden = obs.status !== "done";
    if (obs.status === "done") {
      await loadResults();
    } else if (obs.status === "failed") {
      progress.textContent = scanError(obs.error).replace(/^Tarama tamamlanamadı\. /, "");
      if (obs.error) technical.replaceChildren(fold("Teknik ayrıntı", el("p", "facts", obs.error)));
    } else if (obs.stalled) {
      progress.textContent = obs.status === "processing"
        ? "Tarama 20 dakikadır tamamlanamadı." : "Tarama 6 saattir sırada bekliyor.";
    }
    if (obs.retryable) technical.append(retryButton(ctx, obs.id, ctx.reload));
    return obs;
  }
  function failed(error) {
    if (!ctx.signal.aborted) progress.replaceChildren(message(error), button("Durumu yenile", ctx.reload));
  }
  await display(first).catch(failed);
  if (active(first)) {
    poll(async () => display(await ctx.api(path)), active, () => wait(ctx.signal, 2000))
      .then(ctx.refresh).catch(failed);
  }
}
