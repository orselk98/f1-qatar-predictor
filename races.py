"""Resolve which race to predict from the current-season schedule (data/schedule.csv)."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Race:
    season: int
    round: int
    circuit: str      # Jolpica circuitId, e.g. "yas_marina"
    name: str         # e.g. "Abu Dhabi Grand Prix"
    start: pd.Timestamp  # lights out, UTC
    lat: float
    lon: float

    @property
    def race_idx(self):
        return self.season * 100 + self.round


def load_schedule():
    path = DATA / "schedule.csv"
    if not path.exists():
        raise SystemExit("data/schedule.csv missing: run fetch_data.py first")
    s = pd.read_csv(path)
    s["start"] = pd.to_datetime(s.start_utc, utc=True)
    return s


def resolve_race(query=None):
    """Find a race by circuitId ("yas_marina"), round number or part of its name ("abu dhabi").

    With no query, pick the first race of the season that has no results yet.
    """
    s = load_schedule()
    if query is None:
        results = pd.read_csv(DATA / "results.csv")
        done = set(results[results.season == s.season.iloc[0]]["round"])
        pending = s[~s["round"].isin(done)]
        if pending.empty:
            raise SystemExit("Every race in the schedule already has results; pass --race")
        row = pending.iloc[0]
    else:
        q = str(query).strip().lower()
        hits = s[(s.circuit == q) | (s["round"].astype(str) == q)]
        if hits.empty:
            hits = s[s.race.str.lower().str.contains(q, regex=False) | s.circuit.str.contains(q, regex=False)]
        if len(hits) != 1:
            options = "\n".join(f"  {r['round']:>2}  {r.circuit:<14} {r.race}" for _, r in s.iterrows())
            what = "matches several races" if len(hits) else "matches no race"
            raise SystemExit(f"--race {query!r} {what}. Choose a circuitId or round:\n{options}")
        row = hits.iloc[0]
    return Race(int(row.season), int(row["round"]), row.circuit, row.race, row.start, float(row.lat), float(row.lon))
