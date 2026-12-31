// Fills the form from the catalog and shows the estimate. The model itself is in price.js.
import { estimate, warnings } from "./price.js";

const find = (id) => document.getElementById(id);
const form = find("form");
const field = form.elements;
const SPECS = ["engine_cc", "power_bhp", "seats", "fuel_economy_kmpl"];

const money = (dollars) => {
  const step = dollars >= 1000 ? 100 : 10; // rounded to what the model can really tell
  return `$${(Math.round(dollars / step) * step).toLocaleString("en-US")}`;
};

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
      find("answer").hidden = true;
      return;
    }
    find("status").textContent = "";
    find("answer").hidden = false;
    const version = versions[field.version.value];
    const car = {
      brand: version.brand, model: version.model, fuel: version.fuel, transmission: version.transmission,
      trim: version.trim, owner: field.owner.value, city: field.city.value,
      year: Number(field.year.value), kilometers: Number(field.kilometers.value),
    };
    for (const name of SPECS) car[name] = field[name].value === "" ? null : Number(field[name].value);
    const result = estimate(model, car);
    find("price").textContent = money(result.price);
    find("category").textContent = result.category;
    find("range").textContent = `${money(result.low)} to ${money(result.high)}`;
    find("verdict").textContent = verdict(Number(field.asking.value), result);
    find("notes").replaceChildren(...warnings(versions, car.year).map((text) => {
      const note = document.createElement("p");
      note.className = "note";
      note.textContent = text;
      return note;
    }));
    changes(car);
  }

  function verdict(asking, { price, low, high }) {
    if (!asking) return "";
    const gap = Math.round(Math.abs(asking / price - 1) * 100);
    if (asking < low) return `The asking price is ${gap}% below the estimate and outside the usual range. Check for damage or missing papers.`;
    if (asking > high) return `The asking price is ${gap}% above the estimate and outside the usual range. Ask what makes this car special.`;
    return "The asking price is inside the usual range.";
  }

  function changes(car) {
    const what = find("what").value;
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
    find("changes").replaceChildren(...values.map((value, i) => {
      const row = document.createElement("tr");
      if (value === car[what]) row.className = "best";
      const name = document.createElement("th");
      name.scope = "row";
      name.className = "text";
      name.textContent = what === "kilometers" ? `${value.toLocaleString("en-US")} km` : value;
      const bar = document.createElement("td");
      bar.append(document.createElement("i"));
      bar.firstChild.style.width = `${(100 * prices[i]) / highest}%`;
      const price = document.createElement("td");
      price.textContent = money(prices[i]) + (value === car[what] ? " (your car)" : "");
      row.append(name, bar, price);
      return row;
    }));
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
