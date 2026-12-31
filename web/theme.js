// The light and dark button. Without a choice, the page follows the setting of the device.
const root = document.documentElement;
const button = document.getElementById("theme");
const device = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : device.matches);

function label() {
  button.setAttribute("aria-label", isDark() ? "Use the light theme" : "Use the dark theme");
}

function change() {
  root.dataset.theme = isDark() ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch { /* private windows can refuse this */ }
  label();
}

button.addEventListener("click", () => {
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return change();
  // The new theme opens as a circle from the button.
  const box = button.getBoundingClientRect();
  root.style.setProperty("--from-x", `${box.left + box.width / 2}px`);
  root.style.setProperty("--from-y", `${box.top + box.height / 2}px`);
  root.classList.add("opening");
  document.startViewTransition(change).finished.finally(() => root.classList.remove("opening"));
});
device.addEventListener("change", label);
label();
button.hidden = false;
