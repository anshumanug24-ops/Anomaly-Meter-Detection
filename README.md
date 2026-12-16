# Anomaly Meter Detection

I built this project as an unsupervised anomaly-detection prototype to help prioritize smart-meter inspections. It analyzes meter-day consumption patterns and highlights unusual records for review. A flag is an investigation lead, not proof of theft.

## Dashboard preview

![Anomaly Meter Detection dashboard](Screenshot%202026-08-07%20180539.png)

## How it works

1. **Feature engineering** combines daily consumption with 15-minute load readings and household metadata.
2. **Anomaly scoring** fits an Isolation Forest on four features: total daily kWh, near-zero-use hours, night-use ratio, and deviation from a meter's previous readings.
3. **Review dashboard** filters by region and household type, ranks meters by flagged days, and compares a selected meter's usage with an adjustable reference band.

The model uses `contamination=0.08`, so it flags about 8% of the records by design. That is a model setting, not an observed theft rate.

## Project files

```text
.
├── app/app.py                 # Streamlit dashboard
├── src/feature_engineering.py # Raw tables to daily features
├── src/train_model.py         # Isolation Forest training and scoring
├── data/                      # Local input data and generated results
├── models/                    # Saved model artifact
├── requirements.txt
└── README.md
```

CSV files and model artifacts are ignored by Git. Add the data files locally under `data/` before running the pipeline.

## Setup

Use Python 3.11 or newer. From the project root, create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the environment's executables directly, for example `.venv\Scripts\python.exe` and `.venv\Scripts\streamlit.exe`.

## Input data

Place these source files in `data/`:

| File | Required columns | Purpose |
|---|---|---|
| `Household-Deployment basic info.xlsx` | `deployment_id`, `household_id`, `Region`, `Household type`, `Deployment type` | Meter and household metadata |
| `eMAR daily consumption.csv` | `deployment_id`, `Date`, `Daily consumption (kWh)` | Daily energy totals |
| `eMARC load blocks.csv` | `deployment_id`, `block`, `date`, `Load (kW)` | Interval load readings; expected to have 96 15-minute blocks per day |

The feature script also accepts the generic names `household_metadata.csv`, `daily_consumption.csv`, and `block_load.csv`. Input data is not committed to the repository. Check that date formats, meter IDs, and interval units match the source files.

## Run the project

From the project root:

```powershell
python src/feature_engineering.py
python src/train_model.py
streamlit run app/app.py
```

The scripts write `data/daily_features.csv`, `data/flagged_meters.csv`, and `models/isolation_forest.pkl`. The dashboard reads the flagged-records CSV. Its baseline-history and tolerance sliders adjust the usage reference band; readings outside it are highlighted. The band is descriptive and configurable, not a validated theft threshold.

## Interpreting results and limitations

- An anomaly may be caused by an outage, a change in occupancy, an unusual day, or a data issue; it is not necessarily theft.
- The project has not been validated against confirmed theft outcomes, so treat its flags as leads for review.
- The baseline uses up to seven prior available observations, with a minimum of three; these are not necessarily seven consecutive calendar days.
- The dashboard's adjustable normal band is a visual reference around the prior-reading average, not a statistically validated confidence interval.
- The model does not currently generate a natural-language explanation for each flag.

## Author

**Anshuman Upadhyay**  
B.Tech, Electrical Engineering, National Institute of Technology Silchar
