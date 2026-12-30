// Functions without state of their own: texts, masks, reading and changing a message box. Those for texts and masks are tested alone.

globalThis.PII = {
  language: "en",                                    // of the window, not of the message. Chosen in the popup

  // A text of the window, with the values in place of {1}, {2}. English when it is missing in this language.
  t(key, ...values) {
    const text = PII_TEXTS[PII.language]?.[key] ?? PII_TEXTS.en[key] ?? "";
    return text.replace(/\{(\d)\}/g, (_, n) => values[n - 1]);
  },

  // An error of the service or of the extension. `explaining` = the question was which words mattered.
  problem({ error, message }, explaining = false) {
    return PII.t(explaining && error === "failed" ? "error_explain" : `error_${error}`) || message || PII.t("error_failed");
  },

  // Chrome writes some spaces as non-breaking ones in rich-text boxes: they count as the same text.
  same: (a, b) => a.replaceAll("\u00a0", " ") === b.replaceAll("\u00a0", " "),

  BOX: '#prompt-textarea, form textarea, form [contenteditable="true"]',

  text: (box) => (box.nodeName === "TEXTAREA" ? box.value : PII.read(box).text),

  // The items after the text changed from `before` to `after`. A value that was changed itself is left out until the next check.
  follow(items, before, after) {
    const most = Math.min(before.length, after.length), by = after.length - before.length;
    let start = 0, tail = 0;
    while (start < most && before[start] === after[start]) start++;
    while (tail < most - start && before[before.length - 1 - tail] === after[after.length - 1 - tail]) tail++;
    const end = before.length - tail;
    return items.map((item) => ({ ...item, spans: item.spans.filter(([a, b]) => b <= start || a >= end).map(([a, b]) => (b <= start ? [a, b] : [a + by, b + by])) }))
      .filter((item) => item.spans.length);
  },

  // Without the masks that are in the text already: "my password is [PASSWORD_1]" is found as a password too.
  unmasked(items, text) {
    const masks = [...text.matchAll(/\[[A-Z_]+_\d+\]/g)].map((m) => [m.index, m.index + m[0].length]);
    const real = ([start, end]) => {
      for (let i = start; i < end; i++) if (/[^\s[\](){}.,;:]/.test(text[i]) && !masks.some(([a, b]) => i >= a && i < b)) return true;
      return false;
    };
    return items.map((item) => ({ ...item, spans: item.spans.filter(real) })).filter((item) => item.spans.length);
  },

  // [{start, end, tag}] in the order of the text. `chosen` = positions in `items` of the values to mask.
  edits(items, chosen) {
    return items.flatMap((item, i) => (chosen.has(i) ? item.spans.map(([start, end]) => ({ start, end, tag: item.mask })) : []))
      .sort((a, b) => a.start - b.start);
  },

  apply(text, edits) {
    return edits.reduceRight((t, e) => t.slice(0, e.start) + e.tag + t.slice(e.end), text);
  },

  // Which values are marked at first. A name or place alone is often harmless (a famous person), so it is left to the user;
  // next to a phone number or a NIC it is marked too.
  preselect(items) {
    const serious = items.some((i) => i.level !== "notice");
    return new Set(items.map((_, i) => i).filter(() => serious));
  },

  // The words of an explanation in the order of the text, with the text between them. `weight` = 0 to 1, against the largest share.
  // Shares under a twentieth of the largest are shown as plain text: they say nothing.
  shares(text, answer) {
    const all = [{ ...answer.value, value: true }, ...answer.words].sort((a, b) => a.start - b.start);
    const most = Math.max(...all.map((w) => Math.abs(w.share)), 1e-9);
    const parts = [];
    let last = Math.max(0, all[0].start);
    for (const w of all) {
      if (w.start > last) parts.push({ text: text.slice(last, w.start), share: 0, weight: 0 });
      const weight = Math.abs(w.share) / most;
      parts.push({ text: text.slice(w.start, w.end), value: !!w.value, share: w.share, weight: weight < 0.05 || Math.abs(w.share) < 0.01 ? 0 : weight });
      last = w.end;
    }
    return parts;
  },

  // One sentence: did the value itself decide, or the words around it?
  verdict(answer) {
    const [value, words] = [answer.value.share, answer.words.reduce((sum, w) => sum + w.share, 0)];
    if (value >= 2 * Math.abs(words)) return PII.t("verdict_value");
    if (words >= 2 * Math.abs(value)) return PII.t("verdict_words");
    return PII.t("verdict_both");
  },

  // The text of a rich-text box, and for every position in it the place in the page.
  read(root) {
    const parts = [];
    let text = "";
    const isBlock = (n) => /^(P|DIV|LI|UL|OL|PRE|BLOCKQUOTE|H[1-6])$/.test(n.nodeName);
    let pending = false;                             // a new line is due before the next block or text
    const walk = (node) => {
      for (const child of node.childNodes) {
        if (child.nodeType === 3) {
          if (!child.data) continue;
          if (pending) { text += "\n"; pending = false; }
          parts.push({ node: child, start: text.length, end: text.length + child.data.length });
          text += child.data;
        } else if (child.nodeName === "BR") {
          if (child.nextSibling) { if (pending) { text += "\n"; pending = false; } text += "\n"; }
        } else if (isBlock(child)) {
          if (pending) { text += "\n"; pending = false; }
          else if (parts.length && child.previousSibling && !isBlock(child.previousSibling)) text += "\n";
          walk(child);
          pending = true;
        } else if (child.nodeType === 1) walk(child);
      }
    };
    walk(root);
    const place = (offset, atEnd) => {
      const p = atEnd ? parts.find((x) => x.start < offset && offset <= x.end) : parts.find((x) => x.start <= offset && offset < x.end);
      return p && [p.node, offset - p.start];
    };
    return { text, place };
  },

  async ask(message) {
    try {
      const answer = (await chrome.runtime.sendMessage(message)) ?? { error: "failed" };
      return answer.items ? { ...answer, items: PII.unmasked(answer.items, message.text) } : answer;
    } catch {
      return { error: "reload" };
    }
  },

  select(box, start, end) {
    box.focus();
    if (box.nodeName === "TEXTAREA") return box.setSelectionRange(start, end), true;
    const { place } = PII.read(box);
    const from = place(start, false) ?? place(start, true), to = place(end, true);
    if (from && to) getSelection().setBaseAndExtent(...from, ...to);
    return !!(from && to);
  },

  // As if typed, so the page notices it and Ctrl+Z works. -> does the box hold the wanted text?
  async replace(box, edits, wanted) {
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    for (const e of [...edits].reverse()) {
      if (!PII.select(box, e.start, e.end)) return false;
      await wait(0);                                 // the editor learns about the new selection
      document.execCommand("insertText", false, e.tag);
      await wait(0);
    }
    if (!PII.same(PII.text(box), wanted) && box.nodeName === "TEXTAREA") {
      box.value = wanted;
      box.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText" }));
    }
    await wait(50);                                  // time for the page to change it back, if it does
    return PII.same(PII.text(box), wanted);
  },
};
