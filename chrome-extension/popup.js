chrome.runtime.sendMessage({ type: "health" }).then((h) => {
  const show = (state, more) => { document.getElementById("state").textContent = state; document.getElementById("more").textContent = more; };
  if (h.error) {
    show("● Not running", `${h.message} Start it in the project folder:`);
    document.getElementById("command").hidden = false;
  } else if (!h.complete) show("● Running without the language model", "Names, addresses, passwords and bank accounts are not checked.");
  else show("● Running", `Model ${h.model}. Your text stays on this computer until you send it.`);
});
