// Marks personal data in the message box while the user types. The mouse over a mark shows a small popup: what it looks like. A click on
// the mark or on that popup opens it: why, and what to do with it: mask it, keep it, or mask everything.
//
// The marks are drawn over the box in a closed shadow root. The box is only changed when the user chooses to mask, so the page's editor,
// the cursor and Ctrl+Z are not affected, and clicks on a mark go through to the text. When a check here fails there are no marks;
// the check before sending (content.js) is made in any case, and asks here whether the user has seen the values.

(() => {
  const { el } = PIIDialog, { t } = PII;
  const PAUSE = 400;                                 // ms without typing before the text is checked
  const LONGEST = 2000;                              // characters. Longer texts take seconds and would delay the check before sending
  const SEEN = 1000;                                 // ms a mark must have been there before a message goes without a question
  const LEAVE = 350;                                 // ms to get from the mark into the popup
  const STYLE = `
    .layer { position: fixed; inset: 0; z-index: 2147483646; overflow: hidden; pointer-events: none }
    .mark { --c: #3b82f6; position: absolute; border-radius: 3px; border-bottom: 2px solid var(--c); background: color-mix(in srgb, var(--c) 24%, transparent) }
    .mark.stop { --c: #e5484d } .mark.careful { --c: #e08a00 } .mark.notice { border-bottom-style: dotted }
    .mark.kept { --c: #8b8b93; border-bottom-style: dotted; background: none }
    .copy { position: absolute; visibility: hidden; overflow: hidden; white-space: pre-wrap; overflow-wrap: break-word }
    .tip { position: absolute; width: max-content; max-width: min(400px, calc(100vw - 16px)); max-height: min(560px, calc(100vh - 16px)); overflow: auto; color-scheme: light dark; padding: 10px 13px; pointer-events: auto;
           border: 1px solid var(--line); border-left: 4px solid var(--level); border-radius: 10px; background: var(--bg); color: var(--ink); font-size: 14px; line-height: 1.45; box-shadow: 0 4px 18px #0005 }
    .tip.small { cursor: pointer } .tip .more { color: var(--main); font-size: 12.5px }
    .tip b { overflow-wrap: anywhere }
    .tip .do { position: sticky; bottom: -10px; display: flex; flex-wrap: wrap; gap: 6px; margin: 9px -13px -10px; padding: 8px 13px 10px; background: var(--bg) }
    .tip .do button { padding: 6px 12px; font-size: 13.5px }`;
  const FONT = ["fontFamily", "fontSize", "fontWeight", "fontStyle", "fontStretch", "fontVariant", "fontFeatureSettings", "fontKerning", "lineHeight", "letterSpacing", "wordSpacing",
    "textIndent", "textAlign", "textTransform", "tabSize", "direction", "wordBreak", "lineBreak", "paddingTop", "paddingRight", "paddingBottom", "paddingLeft"];

  let box = null, known = "", items = [];            // `items` have their positions in the text `known`
  let together = "";                                 // what the values say about one person when they are read together
  let timer = 0, frame = 0, asking = false, again = false;
  let host = null, layer = null, copy = null;
  let marks = [], drawn = "", view = null;            // view = the part of the box that can be seen
  let tip = null, leaving = 0;                       // tip = {key, node, full, at}: the popup, small or opened with a click
  const since = new Map(), kept = new Set();         // for this message: when a value was first marked; the values the user keeps
  const range = document.createRange();              // one for all: every live range makes changes of the page slower

  const keyOf = (item, text) => `${item.type} ${text.slice(...item.spans[0]).toLowerCase()}`;

  // ---------------------------------------------------------- the check

  function schedule() { clearTimeout(timer); timer = setTimeout(check, PAUSE); }

  async function check() {
    if (asking) { again = true; return; }
    const from = box, text = box?.isConnected ? PII.text(box) : "";
    if (!text.trim()) forget();
    if (!text.trim() || text.length > LONGEST) return use([], text);
    asking = true;
    const found = await PII.ask({ type: "detect", text, language: PII.language });
    asking = false;
    if (box === from) use(found.items ?? [], text, found.together);
    if (again || box !== from) { again = false; schedule(); }
  }

  function use(found, text, all = "") {
    [items, known, together] = [found, text, all];
    if (!items.length) clear(); else if (!frame) tick();
  }

  function forget() { since.clear(); kept.clear(); }                                        // the message was sent or deleted

  // ---------------------------------------------------------- drawing: runs only while there is something to mark

  function tick() {
    frame = 0;
    const text = box?.isConnected ? PII.text(box) : "";
    if (text !== known) {                            // typed since the check: move the marks along
      items = PII.follow(items, known, text);
      known = text;
      if (!text.trim()) forget();
      schedule();
    }
    if (!items.length) return clear();
    draw();
    frame = requestAnimationFrame(tick);
  }

  function clear() {
    cancelAnimationFrame(frame);
    clearTimeout(leaving);
    host?.remove();
    items = []; marks = [];
    host = layer = copy = tip = null;
    frame = 0; drawn = "";
  }

  function mount() {
    host = document.createElement("pii-marks");
    const root = host.attachShadow({ mode: "closed" }), sheet = new CSSStyleSheet();
    sheet.replaceSync(PIIDialog.STYLE + STYLE);
    root.adoptedStyleSheets = [sheet];
    root.append(layer = el("div", { className: "layer" }));
    for (const kind of ["keydown", "keyup", "keypress", "click", "mousedown", "pointerdown"]) host.addEventListener(kind, (e) => e.stopPropagation());
    host.addEventListener("mousedown", (e) => e.preventDefault());                          // the cursor stays in the message
    document.documentElement.append(host);
  }

  // A text field does not tell where its words are: a hidden copy with the same font and size does.
  function places() {
    if (box.nodeName !== "TEXTAREA") return PII.read(box).place;
    const style = getComputedStyle(box), at = box.getBoundingClientRect();
    if (!copy) layer.append(copy = el("div", { className: "copy" }));
    if (copy.textContent !== known) copy.textContent = known;
    for (const name of FONT) if (copy.style[name] !== style[name]) copy.style[name] = style[name];
    Object.assign(copy.style, { left: `${at.left + box.clientLeft}px`, top: `${at.top + box.clientTop}px`, width: `${box.clientWidth}px`, height: `${box.clientHeight}px` });
    copy.scrollTop = box.scrollTop;
    return (offset) => [copy.firstChild, offset];
  }

  // The part of the box that is not scrolled out of view.
  function visible() {
    let { left, top, right, bottom } = box.getBoundingClientRect();
    for (let up = box; up && up !== document.body; up = up.parentElement) {
      if (up !== box && getComputedStyle(up).overflowY === "visible") continue;
      const r = up.getBoundingClientRect();
      [left, top, right, bottom] = [Math.max(left, r.left), Math.max(top, r.top), Math.min(right, r.right), Math.min(bottom, r.bottom)];
    }
    return { left, top, right, bottom };
  }

  function draw() {
    if (!host?.isConnected) { host?.remove(); copy = tip = null; drawn = ""; mount(); }
    view = visible();
    const place = places(), around = box.closest("form") ?? box, next = [];
    items.forEach((item) => item.spans.forEach(([start, end]) => {
      const from = place(start, false), to = place(end, true), key = keyOf(item, known);
      if (!from || !to) return;
      range.setStart(...from); range.setEnd(...to);
      for (const r of range.getClientRects()) {
        const [x, y, right, bottom] = [Math.max(r.left, view.left), Math.max(r.top, view.top), Math.min(r.right, view.right), Math.min(r.bottom, view.bottom)].map(Math.round);
        if (right - x < 2 || bottom - y < 4) continue;
        const top = document.elementFromPoint((x + right) / 2, (y + bottom) / 2);
        if (top !== host && !around.contains(top)) continue;                                // a menu or a window lies over it
        if (!next.some((m) => m.x === x && m.y === y && m.right === right)) next.push({ key, x, y, right, bottom, look: kept.has(key) ? "kept" : item.level });
      }
    }));
    const now = JSON.stringify(next);
    if (now !== drawn) {
      [drawn, marks] = [now, next];
      for (const m of marks) if (!since.has(m.key)) since.set(m.key, Date.now());
      layer.querySelectorAll(".mark").forEach((m) => m.remove());
      layer.prepend(...marks.map((m) => {
        const mark = el("div", { className: `mark ${m.look}` });
        Object.assign(mark.style, { left: `${m.x}px`, top: `${m.y}px`, width: `${m.right - m.x}px`, height: `${m.bottom - m.y}px` });
        return mark;
      }));
    }
    if (tip) {
      const m = marks.find((x) => x.key === tip.key && x.y === tip.at.y) ?? marks.find((x) => x.key === tip.key);
      if (m) { tip.at = m; put(); } else close();
    }
  }

  // ---------------------------------------------------------- the popup

  const inside = ({ x, y, right, bottom }, at) => at.x >= x && at.x <= right && at.y >= y && at.y <= bottom;
  const inTip = (at) => { const r = tip?.node.getBoundingClientRect(); return !!r && inside({ x: r.left, y: r.top, right: r.right, bottom: r.bottom }, at); };

  function close() { clearTimeout(leaving); leaving = 0; tip?.node.remove(); tip = null; }

  // Small: next to the value, where it covers no other mark; over a first line, under the others. Opened: below or over the whole box, so the message stays readable while deciding.
  function put() {
    const { width, height } = tip.node.getBoundingClientRect(), { x, y, bottom } = tip.at;
    const [below, above, belowBox, aboveBox] = [bottom + 3, y - height - 3, view.bottom + 3, view.top - height - 3];
    const firstLine = y - view.top < bottom - y;
    const places = (tip.full ? [belowBox, aboveBox, below, above] : firstLine ? [above, below, aboveBox] : [below, aboveBox, above]).filter((at) => at >= 4 && at + height <= innerHeight - 4);
    const free = (at) => !marks.some((m) => m.key !== tip.key && m.y < at + height && m.bottom > at && m.x < x + width && m.right > x);
    const fits = (tip.full ? null : places.find(free)) ?? places[0];
    const [left, top] = [`${Math.max(8, Math.min(x, innerWidth - width - 8))}px`, `${fits ?? Math.max(4, innerHeight - height - 4)}px`];
    if (tip.node.style.left !== left) tip.node.style.left = left;
    if (tip.node.style.top !== top) tip.node.style.top = top;
  }

  function openTip(mark, full) {
    clearTimeout(leaving); leaving = 0;
    if (tip?.key === mark.key && (tip.full || !full)) return;
    close();
    const item = items.find((i) => keyOf(i, known) === mark.key), text = known;
    if (!item) return;
    const button = (label, className, action) => {
      const b = el("button", { type: "button", textContent: label, className });
      b.addEventListener("click", (e) => { if (e.isTrusted) action(); });
      return b;
    };
    const open = items.filter((i) => !kept.has(keyOf(i, known)));
    const node = el("div", { className: full ? "tip" : "tip small", lang: PII.language },
      el("b", {}, text.slice(...item.spans[0])), el("span", { className: `tag ${item.level}` }, t(`level_${item.level}`)),
      ...(full ? [...PIIDialog.details(text, item, (start) => PII.ask({ type: "explain", text, start })),
        together ? el("p", { className: "soft" }, together) : null,
        el("div", { className: "do" }, button(t("mask_one"), "main", () => hide([mark.key])),
          kept.has(mark.key) ? null : button(t("keep_one"), "", () => { kept.add(mark.key); close(); }),
          open.length > 1 ? button(t("mask_all", open.length), "", () => hide(open.map((i) => keyOf(i, known)))) : null)]
        : [el("div", {}, item.what), el("div", { className: "more" }, t("options"))]));
    if (full) { node.setAttribute("role", "dialog"); node.setAttribute("aria-label", item.what); }
    else node.addEventListener("click", (e) => { if (e.isTrusted) openTip(mark, true); });
    node.style.setProperty("--level", `var(--${item.level})`);
    layer.append(node);
    tip = { key: mark.key, node, full, at: mark };
    put();
  }

  // Puts the masks in place of these values.
  async function hide(keys) {
    const at = box, text = known;
    close();
    if (PII.text(at) !== text) return;                                                      // typed in the same moment
    const chosen = new Set(items.flatMap((item, i) => (keys.includes(keyOf(item, text)) ? [i] : [])));
    const edits = PII.edits(items, chosen), wanted = PII.apply(text, edits);
    if (await PII.replace(at, edits, wanted)) return PII.select(at, wanted.length, wanted.length);
    await PIIDialog.problem(t("not_masked"), t("not_masked_more"), { copy: wanted, send: false });
    at.focus();
  }

  // ---------------------------------------------------------- when

  function look(event) {
    const now = event.composedPath()[0]?.closest?.(PII.BOX);
    if (!now) return;
    if (now !== box) { clear(); forget(); box = now; }
    if (event.type === "input") close();                                                    // not in the way while typing
    schedule();
  }
  addEventListener("input", look, true);
  addEventListener("focusin", look, true);                                                  // a draft that is there already
  addEventListener("mousemove", (event) => {
    if (!marks.length) return;
    const at = { x: event.clientX, y: event.clientY };
    if (inTip(at)) { clearTimeout(leaving); leaving = 0; return; }
    const mark = marks.find((m) => inside(m, at));
    if (mark && !tip?.full) return openTip(mark, false);
    if (tip && !tip.full && !leaving) leaving = setTimeout(close, LEAVE);
  }, { capture: true, passive: true });
  addEventListener("click", (event) => {                                                    // the text gets the click too: the cursor goes there
    if (!event.isTrusted || !marks.length || event.composedPath()[0] === host) return;
    const at = { x: event.clientX, y: event.clientY }, mark = marks.find((m) => inside(m, at));
    const selected = box.nodeName === "TEXTAREA" ? box.selectionStart !== box.selectionEnd : !getSelection().isCollapsed;
    if (mark && !selected) openTip(mark, true); else close();                               // it stays open until the next click
  }, { capture: true, passive: true });
  addEventListener("keydown", (event) => { if (event.key === "Escape" && tip) { close(); event.stopImmediatePropagation(); } }, true);
  chrome.storage.onChanged.addListener(({ language }) => { if (language && box) { close(); schedule(); } });

  globalThis.PIILive = {
    forget,
    fits: (text) => text.length <= LONGEST,
    // Was every value marked long enough to be noticed, or kept by the user?
    seen: (text, found) => found.every((item) => { const key = keyOf(item, text); return kept.has(key) || Date.now() - (since.get(key) ?? Infinity) >= SEEN; }),
    // Marks these values now. They count as shown also when they are scrolled out of view.
    show(at, text, { items: found, together: all }) {
      if (at !== box) { clear(); forget(); box = at; }
      for (const item of found) if (!since.has(keyOf(item, text))) since.set(keyOf(item, text), Date.now());
      use(found, text, all);
    },
  };
})();
