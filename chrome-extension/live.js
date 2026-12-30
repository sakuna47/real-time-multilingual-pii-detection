// Marks personal data in the message box while the user types. The mouse over a mark shows what it looks like.
//
// The marks are drawn over the box in a closed shadow root. The box itself is never changed, so the page's editor, the cursor and
// Ctrl+Z are not affected, and clicks go through to the text. This is only a help: the check before sending does not depend on it,
// and when a check here fails there are simply no marks.

(() => {
  const PAUSE = 400;                                 // ms without typing before the text is checked
  const LONGEST = 2000;                              // characters. Longer texts take seconds and would delay the check before sending
  const STYLE = `
    :host { all: initial }
    * { box-sizing: border-box; font-family: system-ui, "Segoe UI", "Nirmala UI", "Noto Sans Sinhala", "Noto Sans Tamil", sans-serif }
    .layer { position: fixed; inset: 0; z-index: 2147483646; overflow: hidden; pointer-events: none }
    .stop { --level: #e5484d } .careful { --level: #e08a00 } .notice { --level: #3b82f6 }
    .mark { position: absolute; border-radius: 3px; border-bottom: 2px solid var(--level); background: color-mix(in srgb, var(--level) 24%, transparent) }
    .mark.notice { border-bottom-style: dotted }
    .copy { position: absolute; visibility: hidden; overflow: hidden; white-space: pre-wrap; overflow-wrap: break-word }
    .tip { position: absolute; max-width: min(360px, calc(100vw - 16px)); padding: 8px 12px; border: 1px solid #dcdce1; border-left: 4px solid var(--level); border-radius: 9px;
           background: #fff; color: #1c1c1e; font-size: 14px; line-height: 1.45; box-shadow: 0 4px 18px #0004 }
    .tip b { overflow-wrap: anywhere }
    .tip span { display: inline-block; margin-left: 7px; padding: 0 7px; border: 1px solid var(--level); border-radius: 99px; font-size: 12px; font-weight: 600 }
    @media (prefers-color-scheme: dark) { .tip { background: #232326; color: #f2f2f4; border-color: #45454b; border-left-color: var(--level) } }`;
  const FONT = ["fontFamily", "fontSize", "fontWeight", "fontStyle", "fontStretch", "fontVariant", "fontFeatureSettings", "fontKerning", "lineHeight", "letterSpacing", "wordSpacing",
    "textIndent", "textAlign", "textTransform", "tabSize", "direction", "wordBreak", "lineBreak", "paddingTop", "paddingRight", "paddingBottom", "paddingLeft"];

  let box = null, known = "", items = [];            // `items` have their positions in the text `known`
  let timer = 0, frame = 0, asking = false, again = false;
  let host = null, layer = null, copy = null;
  let marks = [], drawn = "", mouse = null, shown = "";
  const range = document.createRange();              // one for all: every live range makes changes of the page slower

  const add = (name, className) => Object.assign(document.createElement(name), { className });

  // ---------------------------------------------------------- the check

  function schedule() { clearTimeout(timer); timer = setTimeout(check, PAUSE); }

  async function check() {
    if (asking) { again = true; return; }
    const from = box, text = box?.isConnected ? PII.text(box) : "";
    if (!text.trim() || text.length > LONGEST) return use([], text);
    asking = true;
    let found = null;
    try { found = await chrome.runtime.sendMessage({ type: "detect", text, language: PII.language }); } catch { /* the extension was updated */ }
    asking = false;
    if (box === from) use(found?.items ?? [], text);
    if (again || box !== from) { again = false; schedule(); }
  }

  function use(found, text) {
    [items, known] = [found, text];
    if (!items.length) clear(); else if (!frame) tick();
  }

  // ---------------------------------------------------------- drawing: runs only while there is something to mark

  function tick() {
    frame = 0;
    const text = box?.isConnected ? PII.text(box) : "";
    if (text !== known) {                            // typed since the check: move the marks along
      items = PII.follow(items, known, text);
      known = text;
      schedule();
    }
    if (!items.length) return clear();
    draw();
    frame = requestAnimationFrame(tick);
  }

  function clear() {
    cancelAnimationFrame(frame);
    host?.remove();
    items = []; marks = [];
    host = layer = copy = null;
    frame = 0; drawn = shown = "";
  }

  function mount() {
    host = document.createElement("pii-marks");
    host.setAttribute("aria-hidden", "true");        // the same information is in the warning before sending, which can be read aloud
    const root = host.attachShadow({ mode: "closed" }), sheet = new CSSStyleSheet();
    sheet.replaceSync(STYLE);
    root.adoptedStyleSheets = [sheet];
    root.append(layer = add("div", "layer"));
    document.documentElement.append(host);
  }

  // A text field does not tell where its words are: a hidden copy with the same font and size does.
  function places() {
    if (!(box instanceof HTMLTextAreaElement)) return PII.read(box).place;
    const style = getComputedStyle(box), at = box.getBoundingClientRect();
    if (!copy) layer.append(copy = add("div", "copy"));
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
    if (!host?.isConnected) { host?.remove(); copy = null; drawn = shown = ""; mount(); }
    const place = places(), view = visible(), around = box.closest("form") ?? box, next = [];
    items.forEach((item, i) => item.spans.forEach(([start, end]) => {
      const from = place(start, false), to = place(end, true);
      if (!from || !to) return;
      range.setStart(...from); range.setEnd(...to);
      for (const r of range.getClientRects()) {
        const [x, y, right, bottom] = [Math.max(r.left, view.left), Math.max(r.top, view.top), Math.min(r.right, view.right), Math.min(r.bottom, view.bottom)].map(Math.round);
        if (right - x < 2 || bottom - y < 4) continue;
        if (!around.contains(document.elementFromPoint((x + right) / 2, (y + bottom) / 2))) continue;        // a menu or a window lies over it
        if (!next.some((m) => m.x === x && m.y === y && m.right === right)) next.push({ i, x, y, right, bottom, value: known.slice(start, end) });
      }
    }));
    const now = JSON.stringify([next, items.map((item) => [item.level, item.what])]);
    if (now === drawn) return;
    [drawn, marks] = [now, next];
    layer.querySelectorAll(".mark").forEach((m) => m.remove());
    layer.prepend(...marks.map((m) => {
      const mark = add("div", `mark ${items[m.i].level}`);
      Object.assign(mark.style, { left: `${m.x}px`, top: `${m.y}px`, width: `${m.right - m.x}px`, height: `${m.bottom - m.y}px` });
      return mark;
    }));
    hover();
  }

  function hover() {
    const m = mouse && marks.find(({ x, y, right, bottom }) => mouse.x >= x && mouse.x <= right && mouse.y >= y && mouse.y <= bottom);
    const now = m ? drawn + marks.indexOf(m) : "";
    if (now === shown) return;
    shown = now;
    layer?.querySelector(".tip")?.remove();
    if (!m) return;
    const { level, what } = items[m.i], tip = add("div", `tip ${level}`), text = add("div", "");
    tip.lang = PII.language;
    text.textContent = what;
    tip.append(Object.assign(add("b", ""), { textContent: m.value }), Object.assign(add("span", ""), { textContent: PII.t(`level_${level}`) }), text);
    layer.append(tip);
    const { width, height } = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(m.x, innerWidth - width - 8))}px`;
    tip.style.top = `${m.y - height - 6 >= 8 ? m.y - height - 6 : m.bottom + 6}px`;
  }

  // ---------------------------------------------------------- when

  function look(event) {
    const now = event.composedPath()[0]?.closest?.(PII.BOX);
    if (!now) return;
    if (now !== box) { clear(); box = now; }
    if (event.type === "input") { mouse = null; hover(); }                                  // the popup is not in the way while typing
    schedule();
  }
  addEventListener("input", look, true);
  addEventListener("focusin", look, true);                                                  // a draft that is there already
  addEventListener("mousemove", (event) => { mouse = { x: event.clientX, y: event.clientY }; if (marks.length) hover(); }, { capture: true, passive: true });
  document.addEventListener("mouseleave", () => { mouse = null; hover(); });
  chrome.storage.onChanged.addListener(({ language }) => { if (language && box) schedule(); });
})();
