# dropoutwatch

A transparent baseline model for missed follow-up and program drop-out.

Programs usually learn that someone stopped coming through an audit or a quarterly report, after the time when a phone call or a ride could have closed the gap. `dropoutwatch` fits the simplest model that can help: a regularised logistic regression that a program manager can read as odds ratios. It tests the model on the most recent records and compares it with the plain base rate. Any more complex model should have to beat this one by a clear margin.

Python 3.9 or later. No other dependencies; the model is written in plain Python so that it can be read and checked.

## Use

```
dropoutwatch fit examples/visits.csv --outcome missed_next --ignore client_id,visit_date,language --model model.json
dropoutwatch score examples/visits.csv --model model.json -o scored.csv
```

`fit` prints:

```
Outcome: missed_next = 1   training records: 1800   base rate: 28.3%

feature                                              odds ratio
age (per 1 SD = 8.41)                                      1.07
county_type = rural (vs urban)                             1.03
county_type = frontier (vs urban)                          1.34
miles_to_clinic (per 1 SD = 19.8)                          1.30
has_ride = no (vs yes)                                     1.93
has_ride = (missing) (vs yes)                              1.96
insured = no (vs yes)                                      1.68
prior_missed (per 1 SD = 0.864)                            1.52

Tested on the most recent 600 records:
  outcome rate 26.3%, mean predicted 29.1%
  AUC 0.745
  Brier score 0.1671  (base rate alone: 0.1944; lower is better)
```

`score` adds three columns to the file: `risk`, `reason_1` and `reason_2`. The reasons are the recorded factors that raise that person's risk the most, for example `has_ride = no`.

The example records are synthetic. No real person is represented.

## Design choices

- **File order is time order.** The last 25% of rows are held out for testing (`--holdout`), which is closer to real use than a random split.
- **Missing values are kept.** A numeric gap gets the mean plus a "missing" flag; a category gap becomes its own level. In program data a missing record is often itself a warning sign, as `has_ride = (missing)` shows above.
- **Rare categories** (fewer than 10 records) are folded into the reference level.
- **A warning is printed** when the model is no better than the base rate on recent records.
- The saved model is a readable JSON file.

## Limits

- Odds ratios describe associations in one program's records. They are not causes.
- A model fitted on one program's data will not transfer to another program without re-testing there.
- The overall result can hide a group for which the score is wrong. Run `subgroupaudit` on the scored file before any use.
- The output is decision support for program staff. It must not be used to delay, deny or reduce care.
- It has been tested on synthetic data only.

## Tests

```
python -m unittest -v
```

## License

MIT. See `LICENSE`.
