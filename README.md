# F1 Qatar GP 2026 Predictor

Predicts the finishing order of any 2026 Grand Prix (built for Qatar, works for any race on the schedule) from 2022–2026 race and qualifying data ([Jolpica F1 API](https://github.com/jolpica/jolpica-f1)).

## How it works
1. **Features** (every one computed only from races *before* the race being predicted, so no leakage):
   driver/team rolling finish and qualifying averages (last 5 races), points per race this season,
   DNF rate (last 10), the driver's past results at the circuit, a 2026-regulations flag, and qualifying position (post-quali model only).
2. **Model**: ridge regression on finishing position, with 2026 races weighted 3×. It beat gradient boosting in the backtest.
3. **Simulation**: 20,000 Monte Carlo races add resampled 2026 prediction errors to each driver's predicted position, giving win, podium and points probabilities.

## Usage
```bash
.venv/bin/python fetch_data.py            # refresh data + schedule (current season always refetched)
.venv/bin/python predict.py               # next race without results (e.g. Abu Dhabi)
.venv/bin/python predict.py --race yas_marina   # pick a race: circuitId, round number or name ("abu dhabi")
.venv/bin/python predict.py --backtest    # pre-qualifying prediction + walk-forward evaluation
.venv/bin/python predict.py --quali       # Saturday qualifying: pole / front row / top-3 / Q3 probabilities
.venv/bin/python predict.py --grid grid.txt   # after qualifying: driverIds in qualifying order, one per line
```
`--race` works on every command; omit it to predict the next race. Outputs go to `prediction_<circuit>_<kind>.csv`.
Re-predicting a past race (e.g. `--race losail`) uses only data from before it.

### Race extras: pole time, podium, safety car, rain, DNFs
```bash
.venv/bin/python fetch_events.py   # SC/VSC/rain history per race from OpenF1 (resumable)
.venv/bin/python race_extras.py --race yas_marina
```
- **Pole time**: last year's pole at the circuit × median 2026/2025 pole-time ratio over the last 6 shared dry circuits (2026 cars gained pace through the season).
- **Safety car**: smoothed blend of 2026 rate (50%), track history (30%), 2023–25 base rate (20%).
- **Rain**: Open-Meteo forecast for the race window, plus the track's race history.
- **DNFs**: negative binomial fitted to 2026 DNFs per race (75%) blended with track history (25%).
- **Qualifying top 3**: top 3 from `predict.py --quali` (same features and ridge model, target = qualifying position).
- **Podium**: top 3 from `predict.py` (uses the post-qualifying file if present).

Use driverIds as they appear in `data/results.csv` (e.g. `antonelli`, `max_verstappen`, `russell`, `norris`).

## Backtest (walk-forward: train on all earlier races, predict the next one)
| Model | Season | Rank corr. | Winner correct | Podium overlap |
|---|---|---|---|---|
| Pre-qualifying | 2026 | 0.64 (baseline 0.64) | 29% (33%) | 46% (52%) |
| Qualifying (pole) | 2026 | 0.83 (baseline 0.80) | 19% (24%) | 41% (40%) |
| Post-qualifying | 2026 | 0.69 (baseline 0.64) | 52% (33%) | 62% (52%) |

Baseline = rank drivers by points per race this season. Before qualifying, the model only matches the baseline. After qualifying it clearly beats it.
