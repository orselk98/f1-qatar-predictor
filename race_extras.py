"""Predict pole time, podium, safety car, rain and DNF count for a Grand Prix.

Usage: python race_extras.py [--race yas_marina]
(run predict.py and predict.py --quali for the same race first; fetch_events.py for SC/rain history)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom, poisson

from races import resolve_race

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parent
RACE_HOURS = 2  # forecast window from lights out
RECENT_CIRCUITS = 6
FINISHED = r"^(Finished|Lapped|\+\d+ Laps?)$"
NOT_STARTED = r"^(Did not start|Withdrew|Disqualified|Did not qualify|Excluded)$"


def lap_seconds(t):
    if not isinstance(t, str) or ":" not in t:
        return np.nan
    m, s = t.split(":")
    return int(m) * 60 + float(s)


def fmt_lap(sec):
    return f"{int(sec // 60)}:{sec % 60:06.3f}"


def attach_circuits(events, res):
    """Give OpenF1 events Jolpica circuitIds by matching race dates (±1 day: time zones differ)."""
    races = res[["date", "circuit"]].drop_duplicates()
    races["date"] = pd.to_datetime(races.date)
    events = events.rename(columns={"circuit": "circuit_name"}).assign(date=pd.to_datetime(events.date))
    return pd.merge_asof(events.sort_values("date"), races.sort_values("date"), on="date",
                         direction="nearest", tolerance=pd.Timedelta(days=1))


def pole_time(res, quali, race):
    """Scale last year's pole here by the median this-year-vs-last-year pole ratio at shared circuits."""
    cur, prev = race.season, race.season - 1
    q = quali[quali.quali_pos == 1].copy()
    q["pole_s"] = q.q3.map(lap_seconds).fillna(q.q2.map(lap_seconds)).fillna(q.q1.map(lap_seconds))
    circuits = res[["season", "round", "circuit"]].drop_duplicates()
    q = q.merge(circuits, on=["season", "round"])
    wide = q.pivot_table(index="circuit", columns="season", values="pole_s", aggfunc="first")
    if race.circuit not in wide.index or pd.isna(wide.loc[race.circuit].get(prev)):
        return None
    rounds_cur = q[q.season == cur].set_index("circuit")["round"]
    shared = wide[[prev, cur]].dropna().join(rounds_cur).sort_values("round")
    ratio = shared[cur] / shared[prev]
    # Drop wet/disrupted sessions: ratios far from the median are not about car pace
    ratio = ratio[(ratio - ratio.median()).abs() < 0.04]
    # Cars gain pace through a season, so only the most recent circuits reflect this race
    recent = ratio.tail(RECENT_CIRCUITS)
    base = wide.loc[race.circuit, prev]
    lo, hi = recent.min(), recent.max()
    return {"base": base, "base_season": prev, "pred": base * recent.median(), "lo": base * lo, "hi": base * hi,
            "ratio": recent.median(), "ratio_all": ratio.median(), "n_circuits": len(recent),
            "circuits": ", ".join(recent.index)}


def safety_car(events, race):
    """Blend this season's rate, the track's history and the earlier-seasons base rate (Laplace-smoothed)."""
    events = events.assign(sc_any=events.sc > 0, neutral=(events.sc + events.vsc) > 0)
    out = {}
    for col in ["sc_any", "neutral"]:
        season = events[events.season == race.season][col]
        track = events[events.circuit == race.circuit][col]
        era = events[events.season < race.season][col]
        smooth = lambda s: (s.sum() + 1) / (len(s) + 2)
        out[col] = {"p": 0.5 * smooth(season) + 0.3 * smooth(track) + 0.2 * smooth(era),
                    "season": (season.sum(), len(season)), "track": (track.sum(), len(track))}
    return out


def rain(events, race):
    track = events[events.circuit == race.circuit]
    out = {"track_hist": (track.rain.sum(), len(track)), "forecast_p": None}
    day = race.start.strftime("%Y-%m-%d")
    end = (race.start + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
            "latitude": race.lat, "longitude": race.lon, "timezone": "GMT",
            "hourly": "precipitation_probability,precipitation,temperature_2m,wind_speed_10m",
            "start_date": day, "end_date": end})
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"  (no forecast available: {e})")
        return out
    h = pd.DataFrame(r.json()["hourly"])
    t = pd.to_datetime(h.time).dt.tz_localize("UTC")
    lights_out = race.start.floor("h")
    window = h[(t >= lights_out) & (t <= lights_out + pd.Timedelta(hours=RACE_HOURS))]
    out.update({"forecast_p": window.precipitation_probability.max() / 100,
                "forecast_mm": window.precipitation.sum(),
                "temp": (window.temperature_2m.min(), window.temperature_2m.max()),
                "wind": window.wind_speed_10m.max()})
    return out


def dnfs(res, race):
    started = res[~res.status.str.match(NOT_STARTED)]
    per_race = (started.assign(dnf=~started.status.str.match(FINISHED))
                .groupby(["season", "round", "circuit"]).dnf.sum().reset_index())
    season = per_race[per_race.season == race.season].dnf
    track = per_race[per_race.circuit == race.circuit].dnf
    mean = 0.75 * season.mean() + 0.25 * track.mean() if len(track) else season.mean()
    var = season.var()
    # DNF counts are overdispersed (crash-fests vs. clean races): use negative binomial if so
    if var > mean:
        n = mean ** 2 / (var - mean)
        dist = nbinom(n, n / (n + mean))
    else:
        dist = poisson(mean)
    pmf = {k: dist.pmf(k) for k in range(0, 13)}
    return {"mean": mean, "mode": max(pmf, key=pmf.get), "interval": (int(dist.ppf(0.1)), int(dist.ppf(0.9))),
            "pmf": pmf, "season_mean": season.mean(), "season_range": (season.min(), season.max()),
            "track": track.tolist()}


def quali_top3(race):
    path = ROOT / f"prediction_{race.circuit}_quali.csv"
    if not path.exists():
        raise SystemExit(f"Run predict.py --quali --race {race.circuit} first")
    return pd.read_csv(path, index_col=0).nsmallest(3, "exp_pos")


def podium(race):
    for kind in ["postquali", "prequali"]:
        path = ROOT / f"prediction_{race.circuit}_{kind}.csv"
        if path.exists():
            return pd.read_csv(path, index_col=0).nsmallest(3, "exp_pos"), path.name
    raise SystemExit(f"Run predict.py --race {race.circuit} first")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", help="circuitId (yas_marina), round number or race name; default: next race")
    race = resolve_race(ap.parse_args().race)

    res = pd.read_csv(DATA / "results.csv")
    quali = pd.read_csv(DATA / "qualifying.csv")
    # Only data from before the target race
    before = (res.season * 100 + res["round"]) < race.race_idx
    res = res[before]
    quali = quali[(quali.season * 100 + quali["round"]) < race.race_idx]
    events = attach_circuits(pd.read_csv(DATA / "race_events.csv"), res)
    events = events[events.date < race.start.tz_localize(None).normalize()]

    title = f"{race.season} {race.name.upper()} — RACE PREDICTIONS"
    print(f"\n{title}\n" + "=" * len(title))

    p = pole_time(res, quali, race)
    if p is None:
        print(f"\nPOLE TIME: no {race.season - 1} pole at {race.circuit} to scale from")
    else:
        print(f"\nPOLE TIME (Saturday): {fmt_lap(p['pred'])}   (likely range {fmt_lap(p['lo'])} – {fmt_lap(p['hi'])})")
        print(f"  {p['base_season']} pole {fmt_lap(p['base'])} × {race.season} pace factor {p['ratio']:.4f} "
              f"(median of last {p['n_circuits']} shared dry circuits: {p['circuits']}; "
              f"season-wide {p['ratio_all']:.4f})")

    print("\nQUALIFYING TOP 3 (Saturday)")
    for i, (_, r) in enumerate(quali_top3(race).iterrows(), 1):
        print(f"  P{i}  {r.driver_name:<24} {r.team_name:<10} pole {r.pole:.0%}, top-3 chance {r.top3:.0%}")

    top3, src = podium(race)
    print(f"\nPODIUM (Sunday)   [{src}]")
    for i, (_, r) in enumerate(top3.iterrows(), 1):
        print(f"  P{i}  {r.driver_name:<24} {r.team_name:<10} podium chance {r.podium:.0%}")

    sc = safety_car(events, race)
    s, n = sc["sc_any"]["season"]
    t, tn = sc["sc_any"]["track"]
    verdict = "YES" if sc["sc_any"]["p"] >= 0.5 else "NO"
    print(f"\nSAFETY CAR: {verdict}   (P = {sc['sc_any']['p']:.0%})")
    print(f"  {race.season}: {s}/{n} races had a full SC; {race.circuit} history: {t}/{tn}. "
          f"SC or VSC: P = {sc['neutral']['p']:.0%}")

    w = rain(events, race)
    hist = f"{race.circuit} races with rain: {w['track_hist'][0]}/{w['track_hist'][1]}"
    if w["forecast_p"] is None:
        print(f"\nRAIN: no forecast.  {hist}")
    else:
        rp = max(w["forecast_p"], 0.01)
        print(f"\nRAIN: {'YES' if rp >= 0.5 else 'NO'}   (P ≈ {rp:.0%})")
        print(f"  Forecast race window: {w['forecast_p']:.0%} chance, {w['forecast_mm']:.1f} mm, "
              f"{w['temp'][0]:.0f}–{w['temp'][1]:.0f}°C, wind ≤ {w['wind']:.0f} km/h. {hist}")

    d = dnfs(res, race)
    print(f"\nDNFs: {d['mode']} most likely   (expected {d['mean']:.1f}, 80% range {d['interval'][0]}–{d['interval'][1]})")
    print(f"  {race.season} average {d['season_mean']:.1f}/race (range {d['season_range'][0]}–{d['season_range'][1]}); "
          f"{race.circuit} history: {d['track']}")
    print("  " + "  ".join(f"{k}:{v:.0%}" for k, v in d["pmf"].items() if v >= 0.02))


if __name__ == "__main__":
    main()
