const at = (id) => document.getElementById(id), { t } = PII;
let health = null;

function show() {
  document.documentElement.lang = at("language").value = PII.language;
  const [state, more] = !health ? [t("popup_checking"), ""]
    : health.error ? [`● ${t("popup_off")}`, `${PII.problem(health)} ${t("popup_start")}`]
      : !health.complete ? [`● ${t("popup_partial")}`, t("popup_partial_more")]
        : [`● ${t("popup_on")}`, t("popup_on_more", health.model)];
  at("state").textContent = state;
  at("more").textContent = more;
  at("command").hidden = !health?.error;
  at("where").textContent = t("popup_where");
  at("choose").textContent = t("popup_language");
}

at("language").addEventListener("change", () => { PII.language = at("language").value; chrome.storage.local.set({ language: PII.language }); show(); });
chrome.storage.local.get("language").then(({ language }) => { PII.language = language ?? "en"; show(); });
chrome.runtime.sendMessage({ type: "health" }).then((answer) => { health = answer; show(); });
