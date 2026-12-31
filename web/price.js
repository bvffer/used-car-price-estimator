// The winning model (an SVR) as plain JavaScript. It gives the same prices as the Python model in
// car_price/light.py, and tests/test_web.py checks that. The numbers come from model.json.

const known = (value) => value !== null && value !== undefined;

/** The columns of one car: scaled numbers, and the places of the yes/no columns that are "yes". */
function columns(model, car) {
  const numbers = model.numbers.map((name, place) => {
    let value = name === "age" ? model.lastYear - car.year : car[name];
    if (!known(value) && name in model.overall) {
      value = model.byModel[name][car.model] ?? model.byBrand[name][car.brand] ?? model.overall[name];
    }
    return ((known(value) ? value : model.medians[place]) - model.means[place]) / model.scales[place];
  });

  const yes = new Set();
  let start = 0;
  for (const group of model.oneHot) {
    const place = group.values.indexOf(car[group.column]);
    if (place >= 0) yes.add(start + place);
    else if (group.hasOther) yes.add(start + group.values.length);
    start += group.values.length + (group.hasOther ? 1 : 0);
  }
  for (const word of (car.trim ?? "").toLowerCase().match(/[^\s()]+/g) ?? []) {
    if (Object.hasOwn(model.words, word)) yes.add(start + model.words[word]);
  }
  return { numbers, yes };
}

/** The estimated price in US dollars, with the range that most similar cars sell in. */
export function estimate(model, car) {
  const { numbers, yes } = columns(model, car);
  let sum = model.intercept;
  model.cars.forEach(([weight, itsNumbers, itsYes]) => {
    let distance = yes.size + itsYes.length;
    for (const place of itsYes) if (yes.has(place)) distance -= 2;
    itsNumbers.forEach((value, place) => { distance += (value - numbers[place]) ** 2; });
    sum += weight * Math.exp(-model.gamma * distance);
  });
  const price = Math.exp(sum);
  const level = model.ranges.find((row) => row.up_to === null || price < row.up_to);
  const category = model.categories[model.edges.filter((edge) => price > edge).length];
  return { price, low: price * level.low, high: price * level.high, category };
}

/** Reasons to trust an estimate less. "versions" are the catalog rows with the same model, fuel and gearbox. */
export function warnings(versions, year) {
  const notes = [];
  const seen = versions.reduce((total, row) => total + row.cars_seen, 0);
  if (seen < 10) notes.push(`The model learned from only ${seen} ${seen === 1 ? "car" : "cars"} like this one.`);
  const first = Math.min(...versions.map((row) => row.first_year));
  const last = Math.max(...versions.map((row) => row.last_year));
  if (year < first || year > last) {
    const years = first === last ? `from ${first}` : `from ${first} to ${last}`;
    notes.push(`The cars like this one that it saw were ${years}, so this year is a guess.`);
  }
  return notes;
}
