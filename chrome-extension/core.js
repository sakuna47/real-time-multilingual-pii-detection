// Text and mask functions without any page or browser state, so they can be tested alone.

globalThis.PII = {
  // Chrome writes some spaces as non-breaking ones in rich-text boxes: they count as the same text.
  same: (a, b) => a.replaceAll("\u00a0", " ") === b.replaceAll("\u00a0", " "),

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
};
