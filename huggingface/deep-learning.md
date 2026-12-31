# Deep learning report

Can a neural network price used cars better than LightGBM? One network was tested: **RealMLP**, which is made for
tables. This test ran on a personal computer with a graphics card. Everything else in the project is trained on
GitHub Actions.

## Result

{{DRESULT}}

On {{DLOCKED}} cars that no model had seen:

{{DTEST}}

Average of the {{DROUNDS}} cross-validation rounds:

{{DCV}}

"Average of both" is the middle of the two predictions, on a logarithmic scale.

## How the test was done

- **The same data for both.** Each model learned from the same {{DTRAIN}} published cars and was checked on the same
  other cars. Listings of the same car always stay on one side.
- **The same first step.** A simple model reads the words of the version, such as "1.6 TDI", and gives a first price.
  LightGBM and RealMLP both start from it.
- **RealMLP was not tuned.** It used its standard settings, while the settings of LightGBM were chosen in earlier
  tests. Tuning could make RealMLP better, but each try takes much longer.
- **Fewer cars than the final model.** The final model of the project learns from many more cars, so its result is not
  comparable with this page.

## The computer

{{DMACHINE}}

{{DTOGETHER}} tests ran at the same time, because one training left the graphics card mostly idle. All of them together
took {{DMINUTES}} minutes. The times in the tables are longer than for a training that runs alone.

## Run it yourself

```
pip install -r requirements/dev.txt -r requirements/deep.txt
python run.py data
python run.py deep
```

The code is in [market/deep.py]({{GITHUB}}/blob/main/market/deep.py), and all numbers are in [deep.json](deep.json).
