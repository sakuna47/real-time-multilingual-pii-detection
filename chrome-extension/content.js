// Holds a message before the page sends it and has it checked.
//
// The user decides about personal data while typing, at the marks (live.js), so a message goes without a question when its marks were on
// the screen. It is held once when they were not: sent too fast. A text that is too long for marks gets the warning window (dialog.js).
//
// A message leaves by Enter, by the send button or by the form. All three are caught first (capture on window, before the page's own
// code), stopped, and repeated when the text may go. The page then sends it in its own way.
//
// If the check fails, the message is not sent silently: the user decides. A masked message is only sent when the box really holds
// the masked text.

(() => {
  const { BOX, text: read } = PII;
  const ANY_BOX = 'textarea, [contenteditable="true"]';
  const PASS_FOR = 5000;                             // ms in which an accepted text may go: Enter can lead to a click and a submit

  chrome.storage.local.get("language").then(({ language }) => { PII.language = language ?? "en"; });
  chrome.storage.onChanged.addListener(({ language }) => { if (language) PII.language = language.newValue ?? "en"; });

  let busy = false;
  let passed = { text: null, until: 0 };

  const mayGo = (text) => passed.text !== null && Date.now() < passed.until && PII.same(text, passed.text);

  function isSend(button) {
    const label = `${button.getAttribute("aria-label") ?? ""} ${button.textContent}`.trim();
    if (/^stop/i.test(label)) return false;
    return button.matches('[data-testid="send-button"], #composer-submit-button, [data-composer-submit]') || /^send\b/i.test(label) ||
      (button.type === "submit" && !!button.form?.querySelector(ANY_BOX));
  }

  function boxNear(button) {
    for (let up = button.parentElement; up && up !== document.body; up = up.parentElement) {
      const box = [...up.querySelectorAll(ANY_BOX)].find((b) => b.checkVisibility());
      if (box) return box;
    }
    return null;
  }

  // ---------------------------------------------------------- the check

  async function review(box, repeat) {
    const text = read(box);
    const slow = setTimeout(() => { hide = PIIDialog.toast(PII.t("checking")); }, 250);
    let hide = () => {};
    const found = await PII.ask({ type: "detect", text, language: PII.language });
    clearTimeout(slow);
    hide();

    let wanted = text;
    if (found.error) {
      if (await PIIDialog.problem(PII.t("not_checked"), PII.problem(found)) === "edit") return box.focus();
    } else if (found.items.length && PIILive.fits(text)) {
      if (!PII.same(read(box), text)) return changed();
      if (!PIILive.seen(text, found.items)) {
        PIILive.show(box, text, found);
        PIIDialog.toast(PII.t("look"), 7000);
        return box.focus();
      }
      if (!found.complete) PIIDialog.toast(found.note, 6000);
    } else if (found.items.length) {
      const { answer, chosen } = await PIIDialog.warning(text, found, (start) => PII.ask({ type: "explain", text, start }));
      if (answer === "edit") return box.focus();
      if (!PII.same(read(box), text)) return changed();
      if (answer === "mask") {
        const edits = PII.edits(found.items, chosen);
        wanted = PII.apply(text, edits);
        if (!await PII.replace(box, edits, wanted)) {
          await PIIDialog.problem(PII.t("not_masked"), PII.t("not_masked_more"), { copy: wanted, send: false });
          return box.focus();
        }
      }
    } else if (!found.complete) PIIDialog.toast(found.note, 6000);

    if (!PII.same(read(box), wanted)) return changed();
    passed = { text: wanted, until: Date.now() + PASS_FOR };
    PIILive.forget();                                // what was seen in this message does not count for the next one
    repeat();
  }

  const changed = () => PIIDialog.toast(PII.t("changed"), 5000);

  // -> true when the event was stopped
  function hold(event, box, repeat) {
    const text = box ? read(box) : "";
    if (!text.trim() || mayGo(text)) return false;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (busy) return true;
    busy = true;
    review(box, repeat)
      .catch(() => PIIDialog.problem(PII.t("not_checked"), PII.t("broken"), { send: false }))
      .finally(() => { busy = false; });
    return true;
  }

  // ---------------------------------------------------------- the three ways out

  addEventListener("keydown", (event) => {
    // isComposing: Enter that ends a word in a Sinhala or Tamil keyboard does not send
    if (event.key !== "Enter" || event.shiftKey || event.altKey || event.isComposing || event.keyCode === 229) return;
    const box = event.composedPath()[0]?.closest?.(BOX);
    if (!box) return;
    const { ctrlKey, metaKey } = event;
    hold(event, box, () => {
      box.focus();
      const again = new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, which: 13, ctrlKey, metaKey, bubbles: true, cancelable: true, composed: true });
      if (box.dispatchEvent(again)) document.execCommand("insertLineBreak");       // the page did not want it: Enter is a new line here
    });
  }, true);

  addEventListener("click", (event) => {
    const button = event.composedPath()[0]?.closest?.("button, input[type=submit]");
    if (button && isSend(button)) hold(event, boxNear(button), () => button.click());
  }, true);

  addEventListener("submit", (event) => {
    const form = event.target, by = event.submitter;
    hold(event, [...form.querySelectorAll(ANY_BOX)].find((b) => b.checkVisibility()), () => form.requestSubmit(by?.isConnected ? by : undefined));
  }, true);
})();
