# Sales, 12 weeks ahead

Forecasts weekly sales for each of 45 Walmart stores, and checks what really moves them.

![All 45 stores together, with the next 12 weeks](reports/forecast.png)

## Does it beat the obvious guess?

The obvious guess is "the same as this week last year". Every model had to forecast 12 unseen weeks from four different starting points.

| Model | Average miss | Worst of four |
|---|---|---|
| **Blend of the two below** | **4.0%** | 4.9% |
| LightGBM, one model for all stores | 4.1% | 4.9% |
| Last year × recent growth | 4.1% | 5.1% |
| Holt smoothing on the yearly difference | 4.2% | 4.9% |
| Same week last year | 5.5% | 6.5% |
| Last value repeated | 5.9% | 6.8% |

The miss is WAPE: total error divided by total sales. A one-line growth rule gets almost all of the gain. The machine learning adds about a tenth of a point.

## What moves sales

![Model scores, and correlation of outside drivers with sales inside each store](reports/models_and_drivers.png)

- **Thanksgiving week: up 41%.** The four flagged holidays together average only 8%, because Labor Day does nothing.
- **The data flags the wrong Christmas week.** It marks the week ending 31 December, which is 8% below normal. The week before runs 64% to 73% above.
- **Unemployment, fuel price, CPI and temperature explain little** inside a typical store. Stores 38 and 44 are exceptions: sales there fell as unemployment rose (correlation near −0.8).
- **Store 20 sells 8.1 times as much as store 33.** Pooling all stores mixes up big shops with strong drivers, so correlations are computed store by store.

## Run it

```
pip install -r requirements.txt
python src/forecast.py   # a few seconds; writes reports/forecast_12_weeks.csv
pytest                   # includes a check that no model can see the future
```

The 80% ranges in the CSV come from the errors in the four tests. With under three years of data, that is a small sample.

A certification capstone (Intellipaat with IIT Madras Pravartak), rebuilt in Python with a proper backtest. Data: the public `Walmart.csv`, 6,435 rows, February 2010 to October 2012.
