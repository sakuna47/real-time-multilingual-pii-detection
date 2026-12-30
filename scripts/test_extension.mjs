// Tests chrome-extension/ in a real Chrome or Edge with an empty temporary profile, against the real detection service.
//
//     node scripts/test_extension.mjs [--shots <folder>] [--browser <chrome.exe>] [--running] [--only <regular expression for test names>]
//
// chatgpt.com is answered by the small pages below, so nothing is sent to ChatGPT. Port 8765 must be free: the script starts the
// service itself, after testing what happens without it. With --running it uses the service that runs already,
// and leaves out the test without a service. Needs Node 22+ and the model in data/models/xlmr_b3.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import assert from "node:assert/strict";

const arg = (name) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : undefined; };
const ROOT = resolve(import.meta.dirname, "..");
const SHOTS = arg("--shots");
const BROWSER = arg("--browser") ?? ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
const PYTHON = [join(ROOT, ".venv/Scripts/python.exe"), join(ROOT, ".venv/bin/python")].find(existsSync);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------ pages like ChatGPT's

const HEAD = `<!doctype html><meta charset=utf-8><title>test</title><style>body{font:16px system-ui;margin:40px}form{border:1px solid #bbb;border-radius:20px;padding:14px}
#prompt-textarea,textarea{width:90%;min-height:60px;outline:0;border:0;white-space:pre-wrap}</style><h2>Test page, not ChatGPT</h2>`;
const PAGES = {
  // not logged in: a text field in a form
  "/": `${HEAD}<form><textarea name=prompt id=mobile-composer-prompt></textarea><button type=submit aria-label="Send message" data-composer-submit>↑</button></form><script>
    sent=[]; const t=document.querySelector("textarea"), f=document.querySelector("form");
    t.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();f.requestSubmit()}});
    f.addEventListener("submit",e=>{e.preventDefault();sent.push(t.value);t.value=""})</script>`,
  // logged in: a rich-text box, one paragraph per line
  "/rich": `${HEAD}<form><textarea style="display:none"></textarea><div id=prompt-textarea contenteditable=true><p><br></p></div><button type=button data-testid=send-button aria-label="Send prompt">↑</button></form><script>
    sent=[]; const t=document.querySelector("#prompt-textarea"), send=()=>{const s=[...t.children].map(p=>p.textContent).join("\\n");if(s){sent.push(s);t.innerHTML="<p><br></p>"}};
    t.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();setTimeout(send,30)}});
    document.querySelector("button").addEventListener("click",send)</script>`,
  // a box that takes back every change by a program
  "/stubborn": `${HEAD}<form><textarea name=prompt></textarea><button type=submit>Send</button></form><script>
    sent=[]; const t=document.querySelector("textarea"); let real="";
    t.addEventListener("input",e=>{if(t.value.includes("[")){t.value=real}else real=t.value});
    document.querySelector("form").addEventListener("submit",e=>{e.preventDefault();sent.push(t.value)})</script>`,
};

// ------------------------------------------------------------ browser

const profile = mkdtempSync(join(tmpdir(), "pii-ext-"));
const browser = spawn(BROWSER, ["--headless=new", "--remote-debugging-pipe", "--enable-unsafe-extension-debugging", `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-background-networking", "--window-size=1000,900", "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] });
let service, nextId = 1, buffer = "";
const waiting = new Map(), listeners = [];
browser.stdio[4].setEncoding("utf8").on("data", (data) => {
  buffer += data;
  for (let end; (end = buffer.indexOf("\0")) >= 0;) {
    const m = JSON.parse(buffer.slice(0, end));
    buffer = buffer.slice(end + 1);
    if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); m.error ? w.no(new Error(m.error.message)) : w.yes(m.result); } else listeners.forEach((f) => f(m));
  }
});
const cdp = (method, params = {}, sessionId) => new Promise((yes, no) => {
  const id = nextId++;
  waiting.set(id, { yes, no });
  browser.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + "\0");
});

let page;
const tab = (method, params) => cdp(method, params, page);
const js = async (expression) => {
  const r = await tab("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
  return r.result.value;
};
const until = async (test, what, ms = 8000) => {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(40)) { const v = await test(); if (v) return v; }
  throw new Error(`waited for: ${what}`);
};
const open = async (path) => {
  await tab("Page.navigate", { url: `https://chatgpt.com${path}` });
  await until(() => js(`location.pathname===${JSON.stringify(path)}&&document.readyState==="complete"&&typeof sent!=="undefined"`), "page");
  await js(`(document.querySelector("#prompt-textarea")??document.querySelector("textarea")).focus()`);
};
const type = (text) => tab("Input.insertText", { text });
const key = async (k, extra = {}) => {
  const p = { key: k, code: k, windowsVirtualKeyCode: { Enter: 13, Tab: 9, Escape: 27 }[k], ...(k === "Enter" ? { text: "\r" } : {}), ...extra };
  await tab("Input.dispatchKeyEvent", { type: "keyDown", ...p });
  await tab("Input.dispatchKeyEvent", { type: "keyUp", ...p, text: undefined });
};
const click = async (node) => {
  const { model } = await tab("DOM.getBoxModel", { nodeId: node.nodeId });
  const [x1, y1, , , x2, y2] = model.content, at = { x: (x1 + x2) / 2, y: (y1 + y2) / 2, button: "left", clickCount: 1 };
  await tab("Input.dispatchMouseEvent", { type: "mousePressed", ...at });
  await tab("Input.dispatchMouseEvent", { type: "mouseReleased", ...at });
};
const nodes = async () => {                          // every element, closed shadow roots too
  const out = [], walk = (n) => { out.push(n); [...(n.shadowRoots ?? []), ...(n.children ?? [])].forEach(walk); };
  walk((await tab("DOM.getDocument", { depth: -1, pierce: true })).root);
  return out;
};
const textOf = (n) => (n.nodeType === 3 ? n.nodeValue : (n.children ?? []).map(textOf).join(n.nodeName === "SPAN" ? "" : " "));
const ours = async (name, element = "PII-WARNING") => { const all = await nodes(); const host = all.find((n) => n.nodeName === element); if (!host) return []; const out = []; const walk = (n) => { if (n.nodeName === name) out.push(n); (n.children ?? []).forEach(walk); }; host.shadowRoots.forEach(walk); return out; };
const dialog = () => until(async () => (await ours("DIALOG"))[0], "the window").then(async (d) => { await sleep(450); return textOf(d); });
const press = async (label, element) => click(await until(async () => (await ours("BUTTON", element)).find((b) => textOf(b).trim() === label), label));
const choose = (label) => press(label, "PII-MARKS");  // a button of the opened popup
const classOf = (n) => n.attributes?.[n.attributes.indexOf("class") + 1] ?? "";
const drawn = async (kind) => (await ours("DIV", "PII-MARKS")).filter((n) => classOf(n).split(" ")[0] === kind);
const marked = (count) => until(async () => { const m = await drawn("mark"); return m.length === count && m; }, `${count} marks`);
// a node is only known until the next look at the page, or until the extension draws again
const rect = async (node) => { const [x, y, right, , , bottom] = (await tab("DOM.getBoxModel", { nodeId: node.nodeId })).model.border; return { x, y, right, bottom }; };
const moved = (test) => until(async () => { const [m] = await drawn("mark"); return m && rect(m).then(test, () => false); }, "the mark to move");
const move = (x, y) => tab("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
const pointAt = async (node) => { const r = await rect(node); await move((r.x + r.right) / 2, (r.y + r.bottom) / 2); };
const one = (s) => s.replace(/\s+/g, " ").trim();
const tipText = async () => { const [t] = await drawn("tip"); return t ? one(textOf(t)) : ""; };
const openMark = async (count, i) => {               // clicks a mark -> the text of the opened popup
  await pointAt((await marked(count))[i]); await sleep(80); await click((await marked(count))[i]);
  return until(async () => (await ours("BUTTON", "PII-MARKS")).length && tipText(), "the opened popup");
};
const noTip = () => until(async () => !(await drawn("tip")).length, "no popup");
const toast = () => ours("DIV").then((all) => one(all.map(textOf).join(" ")));
const noticed = () => sleep(1100);                   // a mark counts as seen after one second
const wasSent = async (...texts) => { await until(async () => (await sent()).length >= texts.length, "sent"); await sleep(150); assert.deepEqual(await sent(), texts); };
const focus = () => js(`(document.querySelector("#prompt-textarea")??document.querySelector("textarea")).focus()`);
const sent = () => js("sent");
const boxText = () => js(`document.querySelector("#prompt-textarea")?.innerText ?? document.querySelector("textarea").value`);
const gone = () => until(async () => !(await ours("DIALOG")).length, "the window to close");
const shot = async (name) => SHOTS && writeFileSync(join(SHOTS, name + ".png"), Buffer.from((await tab("Page.captureScreenshot")).data, "base64"));

// ------------------------------------------------------------ tests

const TEXT = "😀 mage nama Kamal Perera, NIC eka 902483459V, call 0774829163";
const MASKED = "😀 mage nama [NAME_1], NIC eka [NIC_1], call [PHONE_1]";
const CLEAN = "How do I cook rice?";
const MORE = " " + "Please help me to write a short story about rice farming in the dry season. ".repeat(27).trim();       // too long for marks: the window is used
const LONG = TEXT + MORE, LONG_MASKED = MASKED + MORE;

const offline = {
  async "service not running: the message is held, the user decides"() {
    await open("/"); await type(CLEAN); await key("Enter");
    assert.match(await dialog(), /not checked.*not running/s);
    assert.deepEqual(await sent(), []);
    await shot("offline");
    await press("Go back"); await gone();
    assert.deepEqual([await sent(), await boxText()], [[], CLEAN]);
    await key("Enter"); await dialog(); await press("Send without a check");
    await until(async () => (await sent()).length, "sent");
    assert.deepEqual(await sent(), [CLEAN]);
  },
};
const online = {};
for (const path of ["/", "/rich"]) {
  Object.assign(online, {
    async [`${path} a clean message goes at once, with Enter and with the button`]() {
      await open(path); await type(CLEAN); await key("Enter");
      await until(async () => (await sent()).length === 1, "Enter");
      await js(`(document.querySelector("#prompt-textarea")??document.querySelector("textarea")).focus()`);
      await type(CLEAN + " 2"); await click((await nodes()).find((n) => n.nodeName === "BUTTON"));
      await until(async () => (await sent()).length === 2, "button");
      assert.deepEqual(await sent(), [CLEAN, CLEAN + " 2"]);
      assert.equal((await ours("DIALOG")).length, 0);
    },
    async [`${path} marks that were on the screen: sent at once, no window`]() {
      await open(path); await type(TEXT); await marked(3); await noticed(); await key("Enter");
      await wasSent(TEXT);
      assert.equal((await ours("DIALOG")).length, 0);
      await focus(); await type(TEXT + " now"); await click((await nodes()).find((n) => n.nodeName === "BUTTON"));   // seen for the last message, not for this one
      await until(async () => (await toast()).includes("Not sent yet"), "held");
      assert.deepEqual(await sent(), [TEXT]);
    },
    async [`${path} sent too fast: held once with the marks, then it goes`]() {
      await open(path); await type(TEXT); await key("Enter");
      await until(async () => (await toast()).includes("Not sent yet"), "held");
      await marked(3); await key("Enter"); await sleep(300);                                                          // pressed twice: still held
      assert.deepEqual([await sent(), (await boxText()).trim()], [[], TEXT]);
      if (path === "/rich") await shot("held");
      await noticed(); await key("Enter"); await wasSent(TEXT);
    },
    async [`${path} options at a mark: mask it, keep it, mask all`]() {
      await open(path); await type(TEXT);
      const seen = await openMark(3, 0);
      for (const part of ["902483459V", "Stop", "1990-09-04", "Mask it", "Keep it", "Mask all (3)", "Which words mattered?"]) assert.ok(seen.includes(part), part);
      if (path === "/rich") await shot("options");
      await choose("Mask it");
      const once = TEXT.replace("902483459V", "[NIC_1]");
      await until(async () => (await boxText()).trim() === once, "one masked"); await noTip();
      await marked(2); await openMark(2, 0); await choose("Keep it"); await noTip();
      await until(async () => (await drawn("mark")).filter((m) => classOf(m).includes("kept")).length === 1, "a grey mark");
      await sleep(900); await marked(2);
      if (path === "/rich") await shot("kept");
      await noticed(); await key("Enter"); await wasSent(once);
      await focus(); await type(TEXT); await openMark(3, 1); await choose("Mask all (3)");
      await until(async () => (await boxText()).trim() === MASKED, "all masked"); await marked(0);
      await sleep(1000); await marked(0);                                                                             // the masks themselves are not marked
      await type("!"); await key("Enter"); await wasSent(once, MASKED + "!");                                         // the cursor is at the end
    },
    async [`${path} a long text: the window, mask and send`]() {
      await open(path); await type(LONG); await key("Enter");
      const seen = await dialog();
      for (const part of ["Stop and check", "902483459V", "1990-09-04", "Kamal Perera", MASKED]) assert.ok(seen.includes(part), part);
      assert.deepEqual(await sent(), []);
      if (path === "/rich") await shot("warning");
      await press("Mask and send"); await wasSent(LONG_MASKED);
    },
    async [`${path} the window: edit keeps the message, send as it is sends it once`]() {
      await open(path); await type(LONG); await click((await nodes()).find((n) => n.nodeName === "BUTTON"));
      await dialog(); await press("Edit message"); await gone();
      assert.deepEqual([await sent(), (await boxText()).trim()], [[], LONG]);
      await key("Enter"); await dialog(); await key("Escape"); await gone();
      assert.deepEqual(await sent(), []);
      await key("Enter"); await dialog(); await press("Send as it is"); await wasSent(LONG);
    },
    async [`${path} the window: only the ticked values are masked`]() {
      await open(path); await type(LONG); await key("Enter"); await dialog();
      const box = (await ours("INPUT"))[2];                                             // NIC, phone, name
      await click(box); await press("Mask and send");
      await wasSent("😀 mage nama Kamal Perera, NIC eka [NIC_1], call [PHONE_1]" + MORE);
    },
  });
}
Object.assign(online, {
  async "several lines in a rich-text box, the same number twice"() {
    await open("/rich");
    await js(`(()=>{const b=document.querySelector("#prompt-textarea");b.innerHTML="<p>call 0774829163</p><p><br></p><p>my <b>phone</b> 077 482 9163, email a@b.lk</p>";b.dispatchEvent(new InputEvent("input",{bubbles:true}))})()`);
    await openMark(3, 0); await choose("Mask all (2)"); await marked(0); await sleep(100); await key("Enter");
    await wasSent("call [PHONE_1]\n\nmy phone [PHONE_1], email [EMAIL_1]");
  },
  async "values that point to one person together: said at each of them"() {
    await open("/rich"); await type("I am Kamal Perera, call 0774829163 or a@b.lk");
    for (const i of [0, 1, 2]) { assert.match(await openMark(3, i), /can point to one person/); await key("Escape"); await noTip(); }
  },
  async "one after the other: every value gets its own mask"() {
    await open("/rich"); await type("call 0774829163 or 0712345678");
    await openMark(2, 0); await choose("Mask it"); await marked(1); await sleep(1200);
    await openMark(1, 0); await choose("Mask it"); await marked(0); await sleep(1200); await key("Enter");
    await wasSent("call [PHONE_1] or [PHONE_2]");
  },
  async "which words mattered: only on a click, at a mark and in the window"() {
    await open("/rich"); await type(TEXT); await openMark(3, 0);
    const began = Date.now();
    await choose("Which words mattered?");
    const card = await until(async () => { const t = await tipText(); return t.includes("Points out of 100") && t; }, "the words", 30000);
    console.log(`     answer after ${((Date.now() - began) / 1000).toFixed(1)} s`);
    assert.match(card, /decided/); assert.match(card, /902483459V \+\d/);
    await sleep(150); await shot("shap");
    await choose("Mask all (3)"); await until(async () => (await boxText()).trim() === MASKED, "all masked");
    await open("/rich"); await type(LONG); await key("Enter"); await dialog();
    assert.equal((await ours("BUTTON")).filter((b) => /Which words/.test(textOf(b))).length, 3);
    await press("Which words mattered?");
    await until(async () => textOf((await ours("DIALOG"))[0]).includes("Points out of 100"), "the words in the window", 30000);
    await press("Mask and send"); await wasSent(LONG_MASKED);
  },
  async "Sinhala and Tamil text"() {
    await open("/rich"); await type("මගේ දුරකථන අංකය 0774829163. என் தொலைபேசி எண் 0712345678"); await openMark(2, 1);
    await shot("sinhala_tamil"); await choose("Mask all (2)"); await marked(0); await sleep(100); await key("Enter");
    await wasSent("මගේ දුරකථන අංකය [PHONE_1]. என் தொலைபேசி எண் [PHONE_2]");
  },
  async "a famous name alone in a long text: a soft note, nothing ticked"() {
    await open("/"); await type("Who was Mahatma Gandhi?" + MORE); await key("Enter");
    assert.match(await dialog(), /small note/);
    await shot("notice");
    await key("Enter");                                                                    // the main button is "Send as it is"
    await wasSent("Who was Mahatma Gandhi?" + MORE);
  },
  async "Enter pressed twice or held does not accept the warning"() {
    await open("/"); await type(LONG); await key("Enter"); await key("Enter");
    await until(async () => (await ours("DIALOG")).length, "the window");
    await key("Enter"); await sleep(500);
    await tab("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r", autoRepeat: true });
    await sleep(100);
    assert.equal((await ours("DIALOG")).length, 1);
    assert.deepEqual(await sent(), []);
  },
  async "the page's own code cannot press the buttons or read the window"() {
    await open("/"); await type(LONG); await key("Enter"); await dialog();
    assert.equal(await js(`document.querySelector("pii-warning").shadowRoot`), null);
    await js(`document.querySelector("form").requestSubmit()`); await sleep(200);
    assert.deepEqual(await sent(), []);
  },
  async "a box that refuses the mask: nothing is sent"() {
    await open("/stubborn"); await type(LONG); await click((await nodes()).find((n) => n.nodeName === "BUTTON"));
    await dialog(); await press("Mask and send"); await sleep(300);
    const seen = await dialog();
    assert.ok(seen.includes("could not be masked") && seen.includes(MASKED));
    assert.deepEqual(await sent(), []);
    await open("/stubborn"); await type(TEXT); await openMark(3, 0); await choose("Mask all (3)");
    assert.ok((await dialog()).includes("could not be masked"));
    assert.deepEqual([await sent(), await boxText()], [[], TEXT]);
  },
  async "Shift+Enter and an unfinished word do not start a check"() {
    await open("/"); await type("call 0774829163"); await key("Enter", { modifiers: 8 });
    await js(`document.querySelector("textarea").dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",isComposing:true,bubbles:true,cancelable:true}))`);
    await sleep(400);
    assert.equal(await toast(), "");
  },
  async "marks while typing: at the right place in a rich-text box, and the box is not changed"() {
    await open("/rich"); await type(TEXT);
    const before = await js(`document.querySelector("#prompt-textarea").innerHTML`);
    const marks = await marked(3), values = ["Kamal Perera", "902483459V", "0774829163"], levels = ["stop", "careful", "notice"];           // NIC, phone, name
    assert.deepEqual(marks.map((m) => classOf(m).split(" ")[1]), levels);
    for (const [mark, value] of [[marks[0], values[1]], [marks[1], values[2]], [marks[2], values[0]]]) {
      const real = await js(`(()=>{const n=document.querySelector("#prompt-textarea p").firstChild,i=n.data.indexOf("${value}"),r=document.createRange();r.setStart(n,i);r.setEnd(n,i+${value.length});const b=r.getBoundingClientRect();return{x:b.left,y:b.top,right:b.right,bottom:b.bottom}})()`);
      const ours = await rect(mark);
      for (const side of ["x", "y", "right", "bottom"]) assert.ok(Math.abs(real[side] - ours[side]) <= 1, `${value} ${side} ${real[side]} ${ours[side]}`);
    }
    assert.equal(await js(`document.querySelector("#prompt-textarea").innerHTML`), before);
    assert.equal(await js(`document.querySelector("pii-marks").shadowRoot`), null);
    assert.deepEqual(await sent(), []);
  },
  async "marks: the mouse over a value shows the popup, away or typing hides it"() {
    await open("/rich"); await type(TEXT); await js(`document.body.style.cssText="background:#000;color:#eee"`);
    await marked(3); assert.equal((await drawn("tip")).length, 0);
    await pointAt((await marked(3))[1]);
    const tip = await until(async () => (await drawn("tip"))[0], "the popup");
    assert.equal(textOf(tip).replace(/\s+/g, " ").trim(), "0774829163 Careful This looks like a phone number. Click for options");
    await shot("live_hover");
    const small = await rect((await drawn("tip"))[0]); await move(small.x + 20, small.bottom - 8); await sleep(600);                       // the way to the popup does not close it
    await click((await drawn("tip"))[0]);
    await until(async () => (await tipText()).includes("Mask it"), "opened by a click on the popup");
    await move(5, 5); await sleep(600); assert.ok((await tipText()).includes("Mask it"), "stays open");
    await key("Escape"); await noTip(); await sleep(100);
    await pointAt((await marked(3))[1]); await until(tipText, "the popup");
    await move(5, 5); await until(async () => !(await drawn("tip")).length, "no popup");
    await pointAt((await marked(3))[0]); await until(async () => (await drawn("tip"))[0], "the popup"); await type("!");
    await until(async () => !(await drawn("tip")).length, "no popup while typing");
  },
  async "marks: the popup does not cover the line above"() {
    for (const path of ["/rich", "/"]) {
      await open(path);
      if (path === "/") await type("call 0774829163\nor 0712345678"); else await js(`(()=>{const b=document.querySelector("#prompt-textarea");b.innerHTML="<p>call 0774829163</p><p>or 0712345678</p>";b.dispatchEvent(new InputEvent("input",{bubbles:true}))})()`);
      for (const i of [0, 1]) {
        await pointAt((await marked(2))[i]);
        await until(async () => { const [t] = await drawn("tip"); return t && textOf(t).includes(["0774829163", "0712345678"][i]); }, "the popup");
        const tip = await rect((await drawn("tip"))[0]), mark = await rect((await marked(2))[i]);
        assert.ok(i === 0 ? tip.bottom <= mark.y || tip.y >= mark.bottom : tip.y >= mark.bottom, `${path} line ${i + 1} ${JSON.stringify([tip, mark])}`);
      }
      if (path === "/rich") await shot("live_second_line");
    }
  },
  async "marks follow the text and go away with it"() {
    await open("/rich"); await type("call 0774829163"); const [first] = await marked(1), was = await rect(first);
    await js(`(()=>{const n=document.querySelector("#prompt-textarea p").firstChild;getSelection().collapse(n,0)})()`); await type("please ");
    await moved((r) => r.x > was.x + 20);
    await js(`document.querySelector("#prompt-textarea").style.marginTop="60px"`);
    await moved((r) => r.y > was.y + 40);
    await openMark(1, 0); await choose("Mask it"); await marked(0); await sleep(100); await key("Enter");
    await wasSent("please call [PHONE_1]");
    await until(async () => !(await ours("DIV", "PII-MARKS")).length, "no marks");
  },
  async "marks are hidden while a menu of the page lies over them"() {
    await open("/rich"); await type(TEXT); await marked(3);
    await js(`document.body.insertAdjacentHTML("beforeend","<div id=menu style='position:fixed;inset:0;background:#fff'>menu</div>")`); await marked(0);
    await js(`document.getElementById("menu").remove()`); await marked(3);
  },
  async "marks in a text field, over two lines and scrolled"() {
    await open("/"); await js(`Object.assign(document.querySelector("textarea").style,{width:"300px",height:"80px",fontSize:"16px"})`);
    await type("one\ntwo\nthree\nfour\nfive\nmy long story starts here, then call 0774829163");
    const [mark] = await marked(1), r = await rect(mark), field = await js(`(()=>{const b=document.querySelector("textarea").getBoundingClientRect();return{x:b.left,y:b.top,right:b.right,bottom:b.bottom}})()`);
    assert.ok(r.x >= field.x && r.right <= field.right && r.y >= field.y && r.bottom <= field.bottom + 1, JSON.stringify([r, field]));
    await shot("live_field");
    await js(`document.querySelector("textarea").scrollTop=0`);
    await until(async () => !(await drawn("mark")).length, "scrolled out of view");
  },
  async "no marks for a clean text or a very long one"() {
    await open("/rich"); await type(CLEAN); await sleep(1200); assert.equal((await drawn("mark")).length, 0);
    await open("/rich"); await type("word ".repeat(410) + "call 0774829163"); await sleep(1200); assert.equal((await drawn("mark")).length, 0);
  },
  async "a text that is too long is not sent silently"() {
    await open("/"); await type("word ".repeat(4200)); await key("Enter");
    assert.match(await dialog(), /longer than 20,000/);
    assert.deepEqual(await sent(), []);
  },
});

let failed = 0;
const run = async (tests) => {
  for (const [name, test] of Object.entries(tests)) {
    if (!new RegExp(arg("--only") ?? "").test(name)) continue;
    try { await test(); console.log("PASS", name); } catch (e) { failed++; console.log("FAIL", name, String(e.message).slice(0, 400)); }
  }
};
try {
  if (SHOTS) mkdirSync(SHOTS, { recursive: true });
  const running = await fetch("http://127.0.0.1:8765/health").then((r) => r.json(), () => null);
  if (running && !process.argv.includes("--running")) throw new Error("port 8765 is in use: stop the service first, or use --running");
  const { id } = await cdp("Extensions.loadUnpacked", { path: join(ROOT, "chrome-extension") });
  console.log("extension loaded:", id, "in", BROWSER);
  const { targetId } = await cdp("Target.createTarget", { url: "about:blank" });
  page = (await cdp("Target.attachToTarget", { targetId, flatten: true })).sessionId;
  listeners.push((m) => {
    if (m.method !== "Fetch.requestPaused" || m.sessionId !== page) return;
    const { requestId, request } = m.params, html = PAGES[new URL(request.url).pathname];
    tab("Fetch.fulfillRequest", { requestId, responseCode: html ? 200 : 404, responseHeaders: [{ name: "content-type", value: "text/html; charset=utf-8" },
      { name: "content-security-policy", value: "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; require-trusted-types-for 'none'" }], body: Buffer.from(html ?? "").toString("base64") });
  });
  await tab("Page.enable"); await tab("DOM.enable"); await tab("Runtime.enable");
  await tab("Fetch.enable", { patterns: [{ urlPattern: "*" }] });

  if (running) console.log("SKIP service not running: using the service that runs already", JSON.stringify(running.versions));
  else await run(offline);
  service = running ? null : spawn(PYTHON, ["-m", "backend.app"], { cwd: ROOT, stdio: "ignore" });
  await until(() => fetch("http://127.0.0.1:8765/health").then((r) => r.ok, () => false), "the service", 60000);
  await run(online);

  await tab("Fetch.disable");
  await tab("Page.navigate", { url: `chrome-extension://${id}/popup.html` });
  await run({ async "Sinhala and Tamil: chosen in the small window, used at the marks and in the window, the masks stay"() {
    const texts = JSON.parse(readFileSync(join(ROOT, "chrome-extension/texts.js"), "utf8").replace("globalThis.PII_TEXTS = ", "").trim().replace(/;$/, ""));
    for (const language of ["si", "ta", "en"]) {
      const t = texts[language];
      await tab("Fetch.disable"); await tab("Page.navigate", { url: `chrome-extension://${id}/popup.html` });
      await until(() => js(`document.getElementById("state")?.textContent.startsWith("●")`), "the small window");
      await js(`(()=>{const s=document.getElementById("language");s.value="${language}";s.dispatchEvent(new Event("change"))})()`);
      await until(() => js(`document.getElementById("state").textContent==="● "+${JSON.stringify(t.popup_on)}`), "its new language");
      await shot(`popup_${language}`);
      await tab("Fetch.enable", { patterns: [{ urlPattern: "*" }] });
      await open("/rich"); await sleep(100); await type(TEXT);
      const english = (seen) => seen.replaceAll(MORE.trim(), "").replace(/Kamal Perera|902483459V|0774829163|NIC|CVV|mage nama|eka|call|NAME_1|PHONE_1/g, "").match(/[A-Za-z]{2,}/);
      await pointAt((await marked(3))[0]);
      const small = await until(tipText, "the popup");
      assert.ok(small.includes(t.level_stop) && small.includes(t.options), `${language}: popup`);
      await shot(`live_${language}`);
      const all = t.mask_all.replace("{1}", 3), card = await openMark(3, 0);
      for (const part of [t.mask_one, t.keep_one, all, t.why, t.level_stop, "1990-09-04"]) assert.ok(card.includes(part), `${language}: ${part}`);
      if (language !== "en") assert.equal(english(card), null);
      await shot(`options_${language}`);
      if (language === "si") {
        await choose(t.why);
        await until(async () => (await tipText()).includes(t.why_points), "the words", 30000);
        await sleep(150); await shot("shap_si");
      }
      await choose(all); await marked(0); await sleep(100); await key("Enter"); await wasSent(MASKED);
      await focus(); await type(TEXT); await key("Enter"); await until(async () => (await toast()).includes(one(t.look)), `${language}: held`);
      await open("/rich"); await type(LONG); await key("Enter");
      const seen = await dialog();
      for (const part of [t.ticked, t.preview, t.reread, t.edit, t.send, t.level_stop, "1990-09-04", MASKED]) assert.ok(seen.includes(part), `${language}: ${part}`);
      if (language !== "en") assert.equal(english(seen), null);
      await shot(`warning_${language}`);
      await press(t.mask); await wasSent(LONG_MASKED);
    }
    await tab("Fetch.disable"); await tab("Page.navigate", { url: `chrome-extension://${id}/popup.html` });
  }, async "the small window of the extension shows that the service runs"() { await until(() => js(`document.getElementById("state")?.textContent==="● Running"`), "Running"); assert.equal(await js(`document.getElementById("command").offsetParent`), null); await shot("popup"); } });
} catch (e) { failed++; console.log("FAIL", e.message); } finally {
  service?.kill();
  await Promise.race([cdp("Browser.close").catch(() => {}), sleep(3000)]);
  browser.kill();
  await sleep(500);
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); } catch { console.log("temporary profile left in", profile); }
}
console.log(failed, "failed");
process.exit(failed ? 1 : 0);
