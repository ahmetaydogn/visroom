import { mapErrors, removeRecord } from "./api.js";
import { deletionLines, imageAllowed, sources, time } from "./format.js";

export function el(tag, className = "", ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  for (const child of children) {
    if (child == null || child === false) continue;
    if (child instanceof Node) node.append(child);
    else {
      const text = document.createTextNode("");
      text.textContent = String(child);
      node.append(text);
    }
  }
  return node;
}

export const group = (...children) => el("div", "group", ...children);
export const hint = text => el("p", "hint", text);
export const fold = (label, ...children) => el("details", "", el("summary", "", label), ...children);
export const section = (title, ...children) => el("section", "", el("h2", "", title), ...children);

export function status(text = "") {
  const node = el("p", "notice", text);
  node.setAttribute("role", "status");
  return node;
}

export function link(text, href, className = "") {
  const a = el("a", className, text);
  a.href = href;
  return a;
}

export function previewImage(url, alt, fallback) {
  if (!imageAllowed(url)) return fallback;
  const img = el("img");
  img.alt = alt;
  img.loading = "lazy";
  img.onerror = () => img.replaceWith(fallback);
  img.src = url;
  return img;
}

export function imageLink(url, alt) {
  if (!imageAllowed(url)) return null;
  const img = previewImage(url, alt, null);
  const open = button(img, () => {
    const dialog = el("dialog", "viewer");
    dialog.setAttribute("aria-label", alt);
    const close = button("Kapat", () => dialog.close());
    close.autofocus = true;
    dialog.append(close, previewImage(url, alt, hint("Görsel yüklenemedi.")));
    dialog.onclose = () => dialog.remove();
    open.closest(".page").append(dialog);
    dialog.showModal();
  }, "thumb");
  open.title = "Büyüt";
  open.setAttribute("aria-label", alt + " · Büyüt");
  img.onerror = () => open.replaceWith(el("small", "", alt + " yüklenemedi."));
  return open;
}

export function button(text, action, className = "") {
  const node = el("button", className, text);
  node.type = "button";
  node.onclick = action;
  return node;
}

export function input(name, placeholder = "", options = {}) {
  return Object.assign(el("input"), { name, placeholder, type: "text", ...options });
}

export function options(select, pairs, value) {
  select.replaceChildren(...pairs.map(([key, label]) => Object.assign(el("option", "", label), { value: key })));
  if (value != null && pairs.some(([key]) => String(key) === String(value))) select.value = String(value);
}

export function select(name, pairs, value) {
  const node = el("select");
  node.name = name;
  options(node, pairs, value);
  return node;
}

let serial = 0;
export function panelButton(label, panel, className = "") {
  panel.hidden = true;
  panel.id ||= `panel-${++serial}`;
  const toggle = button(label, () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) panel.querySelector("input, select")?.focus();
  }, className);
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-controls", panel.id);
  return toggle;
}

export function field(label, control, wide = false) {
  control.id ||= `field-${++serial}`;
  const error = el("small", "field-error");
  error.id = control.id + "-error";
  control.setAttribute("aria-describedby", error.id);
  const title = el("label", "", label);
  title.htmlFor = control.id;
  return el("div", wide ? "field wide" : "field", title, control, error);
}

export function showError(error, output, form, retry = () => form.requestSubmit()) {
  if (error.name === "AbortError") return;
  const controls = new Map();
  for (const node of form?.elements ?? []) {
    const label = node.closest(".field")?.querySelector(".field-error");
    if (label && !node.disabled && !controls.has(node.name)) controls.set(node.name, { control: node, label });
  }
  const { fields, general } = mapErrors(error, controls);
  output.textContent = general;
  let first;
  for (const [name, text] of fields) {
    const { control, label } = controls.get(name);
    control.setAttribute("aria-invalid", "true");
    label.textContent = text;
    if (name === "room_id" && error.retryRoom) {
      const option = [...control.options].find(o => o.value === String(error.retryRoom));
      if (option) label.append(button(`“${option.textContent}” seç ve yeniden gönder`, () => {
        control.value = option.value;
        control.dispatchEvent(new Event("change", { bubbles: true }));
        retry();
      }, "retry-room"));
    }
    first ??= control;
  }
  first?.focus();
}

export function clearFields(form) {
  for (const control of form.elements) {
    control.removeAttribute("aria-invalid");
    const error = control.closest(".field")?.querySelector(".field-error");
    if (error) error.textContent = "";
  }
}

export async function whileDisabled(button, output, work, form) {
  if (button.disabled) return;
  button.disabled = true;
  output.textContent = "";
  if (form) clearFields(form);
  try {
    await work();
  } catch (error) {
    showError(error, output, form);
  } finally {
    button.disabled = false;
  }
}

export function editor(label, fields, save) {
  const output = status();
  const submit = el("button", "primary", label);
  const form = el("form", "editor", ...fields, group(submit), output);
  form.onsubmit = event => {
    event.preventDefault();
    return whileDisabled(submit, output, () => save(output), form);
  };
  return form;
}

function askDelete(signal, title, counts) {
  return new Promise(resolve => {
    if (signal.aborted) return resolve(false);
    const dialog = el("dialog");
    const cancel = button("Vazgeç", () => dialog.close());
    cancel.autofocus = true;
    const yes = button(counts ? "Birlikte sil" : "Sil", () => dialog.close("yes"), "primary");
    const heading = el("h2", "", title);
    heading.id = `confirm-${++serial}`;
    dialog.setAttribute("aria-labelledby", heading.id);
    dialog.append(heading);
    if (counts) {
      dialog.append(el("p", "", "Şu kayıtlar da kalıcı olarak silinecek."),
        el("ul", "", ...deletionLines(counts).map(text => el("li", "", text))));
    }
    dialog.append(group(cancel, yes));
    const abort = () => dialog.close();
    signal.addEventListener("abort", abort, { once: true });
    dialog.onclose = () => {
      signal.removeEventListener("abort", abort);
      dialog.remove();
      resolve(!signal.aborted && dialog.returnValue === "yes");
    };
    document.body.append(dialog);
    dialog.showModal();
  });
}

export function deleteButton(ctx, label, title, path, done = ctx.reload) {
  const output = status();
  const action = button(label, () => whileDisabled(action, output, async () => {
    const deleted = await removeRecord(ctx.api, path, counts => askDelete(ctx.signal, title, counts));
    if (deleted && !ctx.signal.aborted) done();
  }), "quiet");
  action.setAttribute("aria-label", label + " · " + title);
  return el("div", "delete", action, output);
}

export function referenceImages(row) {
  return (row.reference_urls ?? []).map((url, i) => imageLink(url, `${row.item_name} referansı ${i + 1}`));
}

export function sighting(ctx, row, name, answer = false, details = null, summary = "") {
  const { video_frames: frames, video_total_frames: total } = row.detail ?? {};
  const meta = [details && name, row.room_name, sources[row.source], time(row.seen_at),
    frames && `${frames}/${total} karede görüldü`].filter(Boolean).join(" · ");
  const photo = imageLink(row.evidence_url, name + " için kanıt karesi");
  const remove = deleteButton(ctx, answer ? "Yeri yanlış" : "Bu yanlış, sil",
    `“${name}” için “${row.title}” kaydı silinsin mi?`, `/sightings/${row.sighting_id}`);
  if (answer && details) {
    return el("article", "answer-row", el("div", "answer-info", el("p", "place", row.title),
      hint(meta), summary && el("p", "summary", summary),
      el("div", "answer-tools", link("Geçmişi gör", `#/esya/${row.item_id}`), remove, details)), photo);
  }
  const item = row.item_id && link(name, `#/esya/${row.item_id}`, "item-name");
  return el("article", "row evidence", photo, el("div", "grow", item,
    el("span", "location", row.title), hint(meta)), remove);
}

export function wait(signal, ms) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    function abort() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener("abort", abort, { once: true });
  });
}
