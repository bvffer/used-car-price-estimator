// Fills the form from the catalog and shows the estimate. The model itself is in price.js.
import { estimate, warnings } from "./price.js";

const find = (id) => document.getElementById(id);
const form = find("form");
const field = form.elements;
const SPECS = ["engine_cc", "power_bhp", "seats", "fuel_economy_kmpl"];

const GROUPS = {
  Budget: "This is a budget car.", "Mid-range": "This is a mid-range car.",
  Premium: "This is a premium car.", Luxury: "This is a luxury car.",
};

const money = (dollars) => {
  const step = dollars >= 1000 ? 100 : 10; // rounded to what the model can really tell
  return `$${(Math.round(dollars / step) * step).toLocaleString("en-US")}`;
};

let shown = 0;
let frame = 0;
let speaking = 0;

/** Count from the old price to the new one, so a change is easy to notice. */
function countTo(price) {
  cancelAnimationFrame(frame);
  const from = shown;
  const begin = performance.now();
  const still = !from || document.hidden || matchMedia("(prefers-reduced-motion: reduce)").matches;
  const step = (now) => {
    const part = still ? 1 : Math.min(1, Math.max(0, (now - begin) / 450));
    shown = from + (price - from) * (1 - (1 - part) ** 3);
    find("price").textContent = money(shown);
    if (part < 1) frame = requestAnimationFrame(step);
  };
  step(begin);
}

/** The results of the tests, from the last training. */
function proof({ proof: { india, market } }) {
  const count = (number) => number.toLocaleString("en-US");
  find("proof").textContent = `It was the best of ${india.models} models. On ${count(india.cars)} cars it had never seen, `
    + `half of its prices were within ${india.typical.toFixed(1)}% of the real price, and ${Math.round(india.within20)}% were within 20%.`;
  find("market").hidden = !market;
  if (market) {
    find("market-proof").textContent = `A second model learned from ${count(market.train)} cars in ${market.countries} countries. `
      + `Half of its prices were within ${market.typical.toFixed(1)}% of the real price. It is too large for a website, so it is a download.`;
  }
}

function fill(select, options, chosen) {
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  if (chosen !== undefined) select.value = chosen;
}

/** The different values of a key, with the most common cars first. */
function byCount(rows, key) {
  const counts = new Map();
  for (const row of rows) counts.set(key(row), (counts.get(key(row)) ?? 0) + row.cars_seen);
  return [...counts].sort((a, b) => b[1] - a[1]).map(([value]) => value);
}

function start(model) {
  const catalog = model.catalog.rows.map((row) => Object.fromEntries(model.catalog.columns.map((name, i) => [name, row[i]])));
  const gearbox = (row) => `${row.fuel}, ${row.transmission.toLowerCase()}`;
  let versions = [];

  function pickBrand() {
    const rows = catalog.filter((row) => row.brand === field.brand.value);
    fill(field.model, byCount(rows, (row) => row.model).map((name) => [name, name.replace(`${field.brand.value} `, "")]));
    pickModel();
  }
  function pickModel() {
    const rows = catalog.filter((row) => row.model === field.model.value);
    fill(field.gearbox, byCount(rows, gearbox).map((name) => [name, name]));
    pickGearbox();
  }
  function pickGearbox() {
    versions = catalog.filter((row) => row.model === field.model.value && gearbox(row) === field.gearbox.value)
      .sort((a, b) => b.cars_seen - a.cars_seen);
    fill(field.version, versions.map((row, place) => [place, row.trim || "Standard"]));
    pickVersion();
  }
  function pickVersion() {
    const version = versions[field.version.value];
    field.year.value = Math.floor((version.first_year + version.last_year + 1) / 2);
    for (const name of SPECS) field[name].value = version[name] ?? "";
  }

  function show() {
    if (!form.checkValidity()) {
      find("status").textContent = "Please check the marked fields: a number is missing or outside the possible range.";
      find("answer").hidden = find("more").hidden = true;
      return;
    }
    find("status").textContent = "";
    find("answer").hidden = find("more").hidden = false;
    const version = versions[field.version.value];
    const car = {
      brand: version.brand, model: version.model, fuel: version.fuel, transmission: version.transmission,
      trim: version.trim, owner: field.owner.value, city: field.city.value,
      year: Number(field.year.value), kilometers: Number(field.kilometers.value),
    };
    for (const name of SPECS) car[name] = field[name].value === "" ? null : Number(field[name].value);
    const result = estimate(model, car);
    find("car").textContent = `${car.year} ${car.model} ${car.trim}`.trim();
    countTo(result.price);
    find("group").textContent = `Usual range ${money(result.low)} to ${money(result.high)}. ${GROUPS[result.category]}`;
    scale(result, Number(field.asking.value));
    find("verdict").textContent = verdict(Number(field.asking.value), result);
    clearTimeout(speaking);
    speaking = setTimeout(() => { // screen readers hear the result once, not every step of the counting
      find("say").textContent = `${money(result.price)}. ${find("group").textContent} ${find("verdict").textContent}`;
    }, 600);
    find("notes").replaceChildren(...warnings(versions, car.year).map((text) => {
      const note = document.createElement("p");
      note.className = "note";
      note.textContent = text;
      return note;
    }));
    changes(car);
  }

  /** The usual range as a band, the estimate as a line and the asking price as a marker. The scale starts below the range. */
  function scale({ price, low, high }, asking) {
    const start = 0.4 * price;
    const end = Math.min(Math.max(1.6 * price, 1.1 * asking), 2.6 * price);
    const at = (dollars) => Math.max(0, Math.min(100, (100 * (dollars - start)) / (end - start)));
    find("band").style.left = `${at(low)}%`;
    find("band").style.width = `${at(high) - at(low)}%`;
    find("needle").style.left = `${at(price)}%`;
    find("low").style.right = `${100 - at(low)}%`;
    find("high").style.left = `${at(high)}%`;
    for (const [id, name, dollars] of [["low", "low", low], ["high", "high", high]]) {
      const small = document.createElement("small");
      small.textContent = name;
      find(id).replaceChildren(money(dollars), small);
    }
    find("asked").hidden = !asking;
    find("asked").textContent = `Asking ${money(asking)}`;
    // The text stays inside the box, and its small arrow points at the price.
    find("asked").style.left = `${at(asking)}%`;
    find("asked").style.transform = `translateX(-${at(asking)}%)`;
    find("asked").style.setProperty("--tip", `${at(asking)}%`);
  }

  function verdict(asking, { price, low, high }) {
    if (!asking) return "";
    const gap = Math.round(Math.abs(asking / price - 1) * 100);
    if (asking < low) return `The asking price is ${gap}% below the estimate and outside the usual range. Check for damage or missing papers.`;
    if (asking > high) return `The asking price is ${gap}% above the estimate and outside the usual range. Ask what makes this car special.`;
    return "The asking price is inside the usual range.";
  }

  function changes(car) {
    const what = find("what").querySelector(":checked").value;
    let values = { owner: ["First", "Second", "Third"], city: model.cities }[what];
    if (what === "year") {
      const first = Math.min(car.year, ...versions.map((row) => row.first_year));
      const last = Math.max(car.year, ...versions.map((row) => row.last_year));
      values = Array.from({ length: last - first + 1 }, (_, i) => last - i);
    } else if (what === "kilometers") {
      values = [...new Set([...Array.from({ length: 8 }, (_, i) => (i + 1) * 20000), car.kilometers])].sort((a, b) => a - b);
    }
    const prices = values.map((value) => estimate(model, { ...car, [what]: value }).price);
    const highest = Math.max(...prices);
    // Rows that stay only change their length. A new set of rows grows from zero.
    const table = find("changes");
    const same = table.dataset.what === what && table.rows.length === values.length;
    if (!same) table.replaceChildren(...values.map((_, i) => newRow(i)));
    table.classList.toggle("new", !same);
    table.dataset.what = what;
    values.forEach((value, i) => {
      const row = table.rows[i];
      const mine = value === car[what];
      row.className = mine ? "best" : "";
      row.cells[0].textContent = what === "kilometers" ? `${value.toLocaleString("en-US")} km` : value;
      row.querySelector(".column").style.setProperty("--share", prices[i] / highest);
      row.querySelector("span").textContent = money(prices[i]) + (mine ? ", your car" : "");
    });
  }

  function newRow(place) {
    const row = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    const cell = document.createElement("td");
    const column = document.createElement("div");
    column.className = "column";
    column.style.setProperty("--row", place);
    column.append(document.createElement("i"), document.createElement("span"));
    cell.append(column);
    row.append(name, cell);
    return row;
  }

  fill(field.brand, [...new Set(catalog.map((row) => row.brand))].sort().map((name) => [name, name]), "Hyundai");
  fill(field.city, model.cities.map((name) => [name, name]), "Mumbai");
  field.year.max = model.lastYear;
  field.kilometers.max = model.mostKilometers;
  find("coverage").textContent = `In a test on cars the model had never seen, ${Math.round(model.coverage * 100)}% had a real price inside this kind of range.`;
  pickBrand();
  const pick = { brand: pickBrand, model: pickModel, gearbox: pickGearbox, version: pickVersion };
  form.addEventListener("input", (event) => { pick[event.target.name]?.(); show(); });
  form.addEventListener("submit", (event) => event.preventDefault());
  find("what").addEventListener("change", show);
  proof(model);
  find("app").hidden = false;
  show();
}

try {
  const answer = await fetch("model.json");
  if (!answer.ok) throw new Error(`model.json: ${answer.status}`);
  start(await answer.json());
} catch (error) {
  console.error(error);
  find("status").textContent = "The model could not be loaded. Please reload the page.";
}
