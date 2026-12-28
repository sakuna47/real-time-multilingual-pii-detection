// The warning window. It lives in a closed shadow root, so the page's styles do not reach it, and it is built without HTML
// strings: a value from the message can never become code.

(() => {
  const STYLE = `
    :host { all: initial }
    * { box-sizing: border-box; font-family: system-ui, "Segoe UI", "Nirmala UI", "Noto Sans Sinhala", "Noto Sans Tamil", sans-serif }
    dialog, .toast { --bg: #fff; --ink: #1c1c1e; --soft: #5b5b62; --line: #dcdce1; --box: #f5f5f7; --stop: #b3261e; --careful: #8a5300; --notice: #1f5fa8; --main: #1f5fa8 }
    @media (prefers-color-scheme: dark) { dialog, .toast { --bg: #232326; --ink: #f2f2f4; --soft: #b4b4bc; --line: #45454b; --box: #2e2e33; --stop: #ff8a80; --careful: #ffc266; --notice: #8fc1ff; --main: #8fc1ff } }
    dialog { width: min(580px, calc(100vw - 24px)); max-height: calc(100vh - 32px); padding: 0; border: 1px solid var(--line); border-radius: 14px;
             background: var(--bg); color: var(--ink); font-size: 15px; line-height: 1.45; overflow: hidden; box-shadow: 0 12px 48px #0006 }
    dialog[open] { display: flex; flex-direction: column }
    dialog::backdrop { background: #0007 }
    header { padding: 18px 20px 12px; border-left: 6px solid var(--level) }
    h1 { margin: 0 0 4px; font-size: 19px; color: var(--level) }
    p { margin: 0 }
    .body { overflow: auto; padding: 0 20px 12px }
    .soft { color: var(--soft); font-size: 13.5px }
    .item { display: grid; grid-template-columns: 22px 1fr; gap: 4px 8px; padding: 12px 0; border-top: 1px solid var(--line) }
    input { width: 17px; height: 17px; margin: 3px 0 0; accent-color: var(--main) }
    label { font-weight: 600; overflow-wrap: anywhere }
    .tag { display: inline-block; margin-left: 6px; padding: 0 7px; border: 1px solid currentColor; border-radius: 99px; font-size: 12px; font-weight: 600 }
    .stop { color: var(--stop) } .careful { color: var(--careful) } .notice { color: var(--notice) }
    ul { margin: 2px 0; padding-left: 18px }
    h2 { margin: 12px 0 4px; font-size: 13.5px }
    pre { margin: 0; padding: 10px 12px; max-height: 130px; overflow: auto; border-radius: 8px; background: var(--box); white-space: pre-wrap; overflow-wrap: anywhere; font-size: 14px }
    footer { display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; padding: 12px 20px; border-top: 1px solid var(--line) }
    button { padding: 9px 15px; border: 1px solid var(--line); border-radius: 9px; background: transparent; color: var(--ink); font-size: 14.5px; cursor: pointer }
    button.main { background: var(--main); border-color: var(--main); color: var(--bg); font-weight: 600 }
    button:disabled { opacity: .5; cursor: default }
    button:focus-visible, input:focus-visible { outline: 3px solid var(--main); outline-offset: 2px }
    .toast { position: fixed; z-index: 2147483647; left: 50%; bottom: 110px; transform: translateX(-50%); max-width: min(520px, calc(100vw - 24px)); padding: 10px 16px;
             border: 1px solid var(--line); border-radius: 10px; background: var(--bg); color: var(--ink); font-size: 14px; box-shadow: 0 4px 18px #0004 }`;
  const TOO_FAST = 400;                              // ms in which a second Enter still belongs to the message, not to this window
  const LEVEL = { stop: "Stop", careful: "Careful", notice: "Notice" };

  const el = (name, props = {}, ...children) => {
    const node = Object.assign(document.createElement(name), props);
    node.append(...children.filter((c) => c != null && c !== ""));
    return node;
  };

  function mount(node) {
    const host = document.createElement("pii-warning");
    const root = host.attachShadow({ mode: "closed" });
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(STYLE);
    root.adoptedStyleSheets = [sheet];
    root.append(node);
    // the page must not react to keys that belong to this window
    for (const kind of ["keydown", "keyup", "keypress", "paste", "input", "click", "submit"]) host.addEventListener(kind, (e) => e.stopPropagation());
    document.documentElement.append(host);
    return host;
  }

  // One window with buttons. Resolves with the name of the button; Escape is "edit". Only real clicks count, not those of a script.
  function open(level, title, head, body, buttons, wire) {
    return new Promise((resolve) => {
      const dialog = el("dialog");
      dialog.style.setProperty("--level", `var(--${level})`);
      dialog.setAttribute("aria-label", title);
      const host = mount(dialog);
      const opened = performance.now();
      const done = (answer) => { host.remove(); resolve(answer); };
      const made = Object.fromEntries(buttons.map(([name, text, main]) => {
        const b = el("button", { type: "button", textContent: text, className: main ? "main" : "" });
        b.addEventListener("click", (e) => e.isTrusted && performance.now() - opened > TOO_FAST && done(name));
        return [name, b];
      }));
      dialog.append(el("header", {}, el("h1", { textContent: title }), ...head), el("div", { className: "body" }, ...body), el("footer", {}, ...Object.values(made)));
      dialog.addEventListener("keydown", (e) => e.repeat && e.key === "Enter" && e.preventDefault());        // Enter still held down
      dialog.addEventListener("cancel", (e) => { e.preventDefault(); done("edit"); });
      dialog.showModal();
      wire?.(made);
      made[buttons.find((b) => b[2])[0]].focus();
    });
  }

  // -> {answer: "edit" | "mask" | "send", chosen: positions in answer.items}
  async function warning(text, found) {
    const chosen = PII.preselect(found.items);
    const preview = el("pre");
    let buttons;
    const show = () => {
      preview.textContent = PII.apply(text, PII.edits(found.items, chosen));
      if (buttons) buttons.mask.disabled = chosen.size === 0;
    };
    const items = found.items.map((item, i) => {
      const value = [...new Set(item.spans.map(([a, b]) => text.slice(a, b)))].join(", ");
      const box = el("input", { type: "checkbox", id: `i${i}`, checked: chosen.has(i) });
      box.addEventListener("change", () => { chosen[box.checked ? "add" : "delete"](i); show(); });
      return el("div", { className: "item" }, box, el("div", {},
        el("label", { htmlFor: `i${i}` }, value), el("span", { className: `tag ${item.level}`, textContent: LEVEL[item.level] }),
        el("p", {}, item.what),
        el("ul", { className: "soft" }, ...item.why.map((w) => el("li", {}, w)), item.decoded ? el("li", {}, `It says: ${item.decoded}.`) : null),
        el("p", { className: "soft" }, `${item.risk} ${item.advice}`)));
    });
    show();
    const gentle = chosen.size === 0;
    const answer = await open(found.level, found.title, [el("p", {}, found.summary), found.together ? el("p", {}, found.together) : null],
      [found.note ? el("p", { className: "soft", textContent: found.note }) : null, el("p", { className: "soft", textContent: "Ticked values are masked." }),
        ...items, el("h2", { textContent: "With the ticked values masked" }), preview,
        el("p", { className: "soft", textContent: "The check can miss something. Read your message once more." })],
      [["edit", "Edit message"], ["send", "Send as it is", gentle], ["mask", "Mask and send", !gentle]],
      (made) => { buttons = made; show(); });
    return { answer, chosen };
  }

  // Something kept the message from being checked or masked. -> "edit" | "send"
  function problem(title, message, { copy = "", send = true } = {}) {
    return open("careful", title, [el("p", {}, message)], copy ? [el("h2", { textContent: "Copy this text" }), el("pre", { textContent: copy })] : [],
      [["edit", "Go back", true], ...(send ? [["send", "Send without a check"]] : [])]);
  }

  function toast(message, ms) {
    const box = el("div", { className: "toast", textContent: message });
    box.setAttribute("role", "status");
    const host = mount(box);
    if (ms) setTimeout(() => host.remove(), ms);
    return () => host.remove();
  }

  globalThis.PIIDialog = { warning, problem, toast };
})();
