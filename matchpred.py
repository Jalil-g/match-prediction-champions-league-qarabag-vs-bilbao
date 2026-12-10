"""Cleaning, features, models and evaluation for the Athletic Club vs Qarabag case study.

Run the whole evaluation with ``python -m matchpred``; it prints a report and
writes ``results/metrics.json``. The notebook ``data_clean_train.ipynb`` imports
the same functions.

Two approaches are implemented:

* ``original_approach``: the October 2025 method, kept for the record. It
  classifies a match from that match's own xG, xGA and possession, so it is not
  a forecast (the statistics only exist after the final whistle).
* the leak-free approach (``add_form_features``, ``evaluate_form_models``,
  ``predict_match``): every feature of a row is computed from matches played
  strictly before it, the split is chronological, and results are reported next
  to trivial baselines.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"

CLASSES = ["Draw", "Loss", "Win"]  # alphabetical, matches LabelEncoder / sklearn ordering
STATS = ["GF", "GA", "xG", "xGA", "Poss"]
WINDOW = 5  # previous matches averaged into a form feature
MIN_PERIODS = 3  # non-missing values needed in the window, otherwise NaN
TRAIN_END = pd.Timestamp("2024-12-31")  # train on matches up to here, test on later ones
SEED = 42

FIXTURE = {
    "home": "Athletic-Club-Bilbao",
    "away": "Qarabag-FK",
    "date": "2025-10-22",
    "competition": "UEFA Champions League, league phase, matchday 3",
    "venue": "San Mames, Bilbao",
}
ACTUAL_RESULT = {"home_goals": 3, "away_goals": 1, "outcome_for_home": "Win"}

# What the committed notebook at commit 470c4d1 (15 Oct 2025, a week before
# kick-off) predicted for Athletic Club. Copied from its saved cell outputs.
ORIGINAL_PREDICTIONS = [
    {"model": "XGBoost (basic)", "val_accuracy": 0.579, "call": "Win",
     "p_win": 0.625, "p_draw": 0.197, "p_loss": 0.178},
    {"model": "XGBoost (class-weighted)", "val_accuracy": 0.545, "call": "Win",
     "p_win": 0.354, "p_draw": 0.301, "p_loss": 0.345},
    {"model": "SVM (RBF)", "val_accuracy": 0.557, "call": "Loss",
     "p_win": 0.292, "p_draw": 0.304, "p_loss": 0.403},
]

# FBref opponent names (country prefix removed) -> Team value used in data/.
OPPONENT_TO_TEAM = {
    "Arsenal": "Arsenal",
    "Atalanta": "Atalanta",
    "Athletic Club": "Athletic-Club-Bilbao",
    "Atlético Madrid": "Atletico-Madrid",
    "Barcelona": "Barcelona",
    "Leverkusen": "Bayer-Leverkusen",
    "Bayern Munich": "Bayern-Munich",
    "Dortmund": "Borussia-Dortmund",
    "Celta Vigo": "Celta-Vigo",
    "Chelsea": "Chelsea",
    "Eint Frankfurt": "Eintracht-Frankfurt",
    "Getafe": "Getafe",
    "Inter": "Inter-Milan",
    "Juventus": "Juventus",
    "Liverpool": "Liverpool",
    "Manchester City": "Manchester-City",
    "Marseille": "Marseille",
    "Napoli": "Napoli",
    "Newcastle Utd": "Newcastle-United",
    "Nott'ham Forest": "Nottingham-Forest",
    "Osasuna": "Osasuna",
    "Paris S-G": "PSG",
    "Qarabağ": "Qarabag-FK",
    "Real Madrid": "Real-Madrid",
    "Sevilla": "Sevilla",
    "Tottenham": "Tottenham-Hotspur",
    "Villarreal": "Villarreal",
}

# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

_SCORE_RE = re.compile(r"^\s*(\d+)(?:\s*\(\d+\))?\s*$")


def parse_score(value) -> float:
    """Goals from an FBref score cell. Shootouts are written '1 (4)': return 1."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    m = _SCORE_RE.match(str(value))
    return float(m.group(1)) if m else np.nan


def clean_matchlog(df: pd.DataFrame, parse_shootouts: bool = True) -> pd.DataFrame:
    """Standardise one FBref match-log table.

    Outcome comes from FBref's own Result column (W/D/L), never from comparing
    goals. Rows without a parseable date or result are dropped. With
    ``parse_shootouts`` a score like '1 (4)' becomes 1 goal; without it such
    cells become NaN (the October 2025 behaviour).
    """
    useful = ["Date", "Comp", "Venue", "Result", "GF", "GA", "xG", "xGA",
              "Poss", "Opponent", "Team", "Season"]
    df = df[[c for c in useful if c in df.columns]].copy()
    for col in ["GF", "GA"]:
        df[col] = df[col].map(parse_score) if parse_shootouts else pd.to_numeric(df[col], errors="coerce")
    for col in ["xG", "xGA", "Poss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["GoalDiff"] = df["GF"] - df["GA"]
    df["xGDiff"] = df["xG"] - df["xGA"]
    df["Outcome"] = df["Result"].map({"W": "Win", "D": "Draw", "L": "Loss"})
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["Date", "Outcome"])
    return df.drop(columns=["Result"])


def opponent_team(name) -> str | None:
    """Map an FBref opponent name to a Team in data/, or None if it is not one of ours."""
    if pd.isna(name):
        return None
    name = re.sub(r"^[a-z]{2,3} ", "", str(name))  # European games prefix a country code: 'az Qarabağ'
    return OPPONENT_TO_TEAM.get(name)


def load_matches(data_dir: Path | str = DATA_DIR, parse_shootouts: bool = True) -> pd.DataFrame:
    """Read every data/*_matchlogs.csv in sorted order, clean and combine.

    One row per (team, match), from that team's point of view. Adds is_Home,
    is_Away (neutral venues are neither) and OppTeam.
    """
    files = sorted(Path(data_dir).glob("*_matchlogs.csv"))
    if not files:
        raise FileNotFoundError(f"no *_matchlogs.csv files in {data_dir}")
    df = pd.concat([clean_matchlog(pd.read_csv(f), parse_shootouts) for f in files], ignore_index=True)
    df["is_Home"] = (df["Venue"] == "Home").astype(int)
    df["is_Away"] = (df["Venue"] == "Away").astype(int)
    df["OppTeam"] = df["Opponent"].map(opponent_team)
    return df.sort_values(["Team", "Date"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Leak-free (pre-match) features
# ---------------------------------------------------------------------------

FORM_COLS = [f"form_{s}" for s in STATS]
OPP_FORM_COLS = [f"opp_form_{s}" for s in STATS]
TEAM_FEATURES = FORM_COLS + ["is_Home", "is_Away"]
MATCHUP_FEATURES = FORM_COLS + OPP_FORM_COLS + ["is_Home", "is_Away"]


def add_form_features(df: pd.DataFrame, window: int = WINDOW, min_periods: int = MIN_PERIODS) -> pd.DataFrame:
    """Add each team's average of STATS over its previous ``window`` matches.

    The current match is excluded (``shift(1)`` before rolling), so a row's
    form features only use matches played strictly earlier. Where the opponent
    is also in the data, its form going into the same match is added as
    opp_form_*.
    """
    df = df.sort_values(["Team", "Date"], kind="mergesort").reset_index(drop=True)
    grouped = df.groupby("Team", sort=False)
    for s in STATS:
        df[f"form_{s}"] = grouped[s].transform(
            lambda x: x.shift(1).rolling(window, min_periods=min_periods).mean())
    opp = df[["Team", "Date"] + FORM_COLS].rename(
        columns={"Team": "OppTeam", **{f"form_{s}": f"opp_form_{s}" for s in STATS}})
    return df.merge(opp, on=["OppTeam", "Date"], how="left", validate="many_to_one")


def form_as_of(df: pd.DataFrame, team: str, as_of, window: int = WINDOW,
               min_periods: int = MIN_PERIODS) -> dict:
    """A team's form going into a match on ``as_of``: same definition as add_form_features."""
    rows = df[(df["Team"] == team) & (df["Date"] < pd.Timestamp(as_of))].sort_values("Date", kind="mergesort")
    if rows.empty:
        raise ValueError(f"no matches for {team} before {as_of}")
    last = rows.tail(window)
    form = {}
    for s in STATS:
        vals = last[s].dropna()
        form[s] = float(vals.mean()) if len(vals) >= min_periods else np.nan
    form["last_match"] = last["Date"].max().date().isoformat()
    form["matches"] = last[["Date", "Comp", "Opponent", "GF", "GA", "xG", "xGA", "Poss"]].assign(
        Date=last["Date"].dt.date.astype(str)).to_dict("records")
    return form


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def encode(y: pd.Series) -> np.ndarray:
    """Outcome labels -> 0..2 in CLASSES order, so predict_proba columns follow CLASSES."""
    return y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


def baselines(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    """Always predict the most common training class; predict training class frequencies."""
    freq = np.bincount(y_train, minlength=len(CLASSES)) / len(y_train)
    majority = int(np.argmax(freq))
    probs = np.tile(freq, (len(y_test), 1))
    return {
        "always_majority": {"class": CLASSES[majority],
                            "accuracy": accuracy_score(y_test, np.full(len(y_test), majority))},
        "class_frequencies": {"accuracy": accuracy_score(y_test, np.full(len(y_test), majority)),
                              "log_loss": log_loss(y_test, probs, labels=range(len(CLASSES)))},
        "train_class_frequencies": dict(zip(CLASSES, np.round(freq, 4).tolist())),
    }


def bootstrap_logloss_diff(y: np.ndarray, p_model: np.ndarray, p_base: np.ndarray,
                           n: int = 2000, seed: int = SEED) -> dict:
    """Paired bootstrap of (model log loss - baseline log loss); negative = model better."""
    eps = 1e-15
    lm = -np.log(np.clip(p_model[np.arange(len(y)), y], eps, 1))
    lb = -np.log(np.clip(p_base[np.arange(len(y)), y], eps, 1))
    d = lm - lb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    means = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "ci95_low": float(np.quantile(means, 0.025)),
            "ci95_high": float(np.quantile(means, 0.975))}


def form_model() -> object:
    """The one leak-free model: standardised features + multinomial logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def evaluate_form_models(df: pd.DataFrame, train_end=TRAIN_END) -> dict:
    """Chronological evaluation of the leak-free logistic regression.

    Two feature sets:
      team_form: the team's own form + venue (all rows with enough history)
      matchup_form: team form + opponent form + venue (only rows whose opponent
        is also in the data)
    """
    feats = add_form_features(df)
    out = {}
    for name, cols in [("team_form", TEAM_FEATURES), ("matchup_form", MATCHUP_FEATURES)]:
        rows = feats.dropna(subset=cols)
        train = rows[rows["Date"] <= train_end]
        test = rows[rows["Date"] > train_end]
        y_tr, y_te = encode(train["Outcome"]), encode(test["Outcome"])
        model = form_model().fit(train[cols], y_tr)
        p = model.predict_proba(test[cols])
        base = baselines(y_tr, y_te)
        freq = np.array([base["train_class_frequencies"][c] for c in CLASSES])
        out[name] = {
            "features": cols,
            "n_train": len(train), "n_test": len(test),
            "train_dates": [train["Date"].min().date().isoformat(), train["Date"].max().date().isoformat()],
            "test_dates": [test["Date"].min().date().isoformat(), test["Date"].max().date().isoformat()],
            "logistic_regression": {"accuracy": accuracy_score(y_te, p.argmax(axis=1)),
                                    "log_loss": log_loss(y_te, p, labels=range(len(CLASSES)))},
            "baselines": base,
            "logloss_minus_baseline": bootstrap_logloss_diff(y_te, p, np.tile(freq, (len(y_te), 1))),
        }
    return out


def predict_match(df: pd.DataFrame, home: str, away: str, as_of, neutral: bool = False) -> dict:
    """Leak-free prediction for any two clubs in data/, using only matches before ``as_of``.

    Fits the matchup model on every row before ``as_of`` and scores one row
    from the home side's point of view (is_Home = 1 unless ``neutral``).
    """
    as_of = pd.Timestamp(as_of)
    feats = add_form_features(df[df["Date"] < as_of])
    rows = feats.dropna(subset=MATCHUP_FEATURES)
    model = form_model().fit(rows[MATCHUP_FEATURES], encode(rows["Outcome"]))
    fh, fa = form_as_of(df, home, as_of), form_as_of(df, away, as_of)
    x = {**{f"form_{s}": fh[s] for s in STATS}, **{f"opp_form_{s}": fa[s] for s in STATS},
         "is_Home": 0 if neutral else 1, "is_Away": 0}
    X = pd.DataFrame([x])[MATCHUP_FEATURES]
    if X.isna().any(axis=None):
        raise ValueError(f"not enough recent data to build features: {x}")
    p = model.predict_proba(X)[0]
    return {
        "home": home, "away": away, "as_of": as_of.date().isoformat(),
        "n_train": len(rows),
        "feature_row": {k: round(float(v), 3) for k, v in x.items()},
        "home_form_last_match": fh["last_match"], "away_form_last_match": fa["last_match"],
        "home_form_matches": fh["matches"], "away_form_matches": fa["matches"],
        "call_for_home": CLASSES[int(p.argmax())],
        "p_win": float(p[CLASSES.index("Win")]), "p_draw": float(p[CLASSES.index("Draw")]),
        "p_loss": float(p[CLASSES.index("Loss")]),
    }


# ---------------------------------------------------------------------------
# The October 2025 approach, rerun deterministically (for the record)
# ---------------------------------------------------------------------------

ORIGINAL_FEATURES = ["xG", "xGA", "xGDiff", "Poss", "is_Home"]


def original_models() -> dict:
    """The three models from the October 2025 notebook, same hyperparameters.

    SVC(probability=True) is deprecated in scikit-learn 1.9; the equivalent
    CalibratedClassifierCV(SVC(), ensemble=False) is used instead.
    """
    return {
        "XGBoost (basic)": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                                         colsample_bytree=0.8, random_state=SEED, n_jobs=1),
        "XGBoost (class-weighted)": XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5,
                                                  subsample=0.8, colsample_bytree=0.8, gamma=0.2,
                                                  reg_lambda=1.2, objective="multi:softprob",
                                                  random_state=SEED, n_jobs=1),
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=SEED),
            ensemble=False)),
    }


def original_fixture_row(df: pd.DataFrame) -> pd.DataFrame:
    """The fixture row exactly as the October 2025 notebook built it, bugs included.

    is_Home is 0 although Athletic were at home, and the 'xGA' slot holds what
    Qarabag concede rather than what Athletic concede.
    """
    q = df[df["Team"] == FIXTURE["away"]][["xG", "xGA", "xGDiff", "Poss"]].mean()
    b = df[df["Team"] == FIXTURE["home"]][["xG", "xGA", "xGDiff", "Poss"]].mean()
    return pd.DataFrame([{"xG": b["xG"], "xGA": q["xGA"], "xGDiff": b["xG"] - q["xGA"],
                          "Poss": (q["Poss"] + b["Poss"]) / 2, "is_Home": 0}])


def original_approach(df: pd.DataFrame) -> dict:
    """Rerun the October 2025 method on a deterministic random split, with baselines.

    Features are the match's own statistics (target leakage), so these numbers
    measure how well a match can be labelled after it was played, not
    predictive skill.
    """
    ml = df.dropna(subset=["GF", "GA", "xG", "xGA", "Poss"])
    X, y = ml[ORIGINAL_FEATURES], encode(ml["Outcome"])
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
    weights = len(y_tr) / (len(CLASSES) * np.bincount(y_tr))
    fixture = original_fixture_row(df)
    out = {"n_rows": len(ml), "n_train": len(y_tr), "n_val": len(y_va), "models": {}}
    for name, model in original_models().items():
        if name == "XGBoost (class-weighted)":
            model.fit(X_tr, y_tr, sample_weight=weights[y_tr].astype(np.float32))
        else:
            model.fit(X_tr, y_tr)
        p = model.predict_proba(X_va)
        pf = model.predict_proba(fixture)[0]
        out["models"][name] = {
            "train_accuracy": accuracy_score(y_tr, model.predict(X_tr)),
            "val_accuracy": accuracy_score(y_va, p.argmax(axis=1)),
            "val_log_loss": log_loss(y_va, p, labels=range(len(CLASSES))),
            "fixture_call": CLASSES[int(pf.argmax())],
            "fixture_p_win": float(pf[2]), "fixture_p_draw": float(pf[0]), "fixture_p_loss": float(pf[1]),
        }
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    p_lr = lr.predict_proba(X_va)
    rule = np.where(X_va["xGDiff"] > 0, CLASSES.index("Win"), CLASSES.index("Loss"))
    out["baselines"] = baselines(y_tr, y_va)
    out["baselines"]["rule_xGDiff>0_Win_else_Loss"] = {"accuracy": accuracy_score(y_va, rule)}
    out["baselines"]["logistic_regression_same_features"] = {
        "accuracy": accuracy_score(y_va, p_lr.argmax(axis=1)),
        "log_loss": log_loss(y_va, p_lr, labels=range(len(CLASSES)))}
    out["fixture_row"] = {k: round(float(v), 3) for k, v in fixture.iloc[0].items()}
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _round(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


def run_all(data_dir: Path | str = DATA_DIR) -> dict:
    df = load_matches(data_dir)
    return _round({
        "data": {"team_match_rows": len(df),
                 "rows_with_all_stats": int(df.dropna(subset=["GF", "GA", "xG", "xGA", "Poss"]).shape[0]),
                 "teams": int(df["Team"].nunique()),
                 "first_date": df["Date"].min().date().isoformat(),
                 "last_date": df["Date"].max().date().isoformat()},
        "fixture": FIXTURE,
        "actual_result": ACTUAL_RESULT,
        "original_predictions_committed_oct_2025": ORIGINAL_PREDICTIONS,
        "original_approach_rerun": original_approach(df),
        "leak_free_evaluation": evaluate_form_models(df),
        "leak_free_fixture_prediction": predict_match(df, FIXTURE["home"], FIXTURE["away"], FIXTURE["date"]),
    })


def _fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def print_report(r: dict) -> None:
    d = r["data"]
    print(f"Data: {d['team_match_rows']} team-match rows, {d['teams']} teams, "
          f"{d['first_date']} to {d['last_date']} ({d['rows_with_all_stats']} with GF/GA/xG/xGA/Poss)\n")
    print("Leak-free models (features from earlier matches only; train <= 2024-12-31, test after)")
    for name, e in r["leak_free_evaluation"].items():
        b = e["baselines"]
        lr = e["logistic_regression"]
        boot = e["logloss_minus_baseline"]
        print(f"  {name}: n_train={e['n_train']} n_test={e['n_test']}")
        print(f"    logistic regression   acc {_fmt(lr['accuracy'])}  log loss {_fmt(lr['log_loss'])}")
        print(f"    always-{b['always_majority']['class']} baseline   acc {_fmt(b['always_majority']['accuracy'])}")
        print(f"    class-freq baseline   acc {_fmt(b['class_frequencies']['accuracy'])}  "
              f"log loss {_fmt(b['class_frequencies']['log_loss'])}")
        print(f"    log loss model - baseline: {_fmt(boot['mean'])} "
              f"(95% bootstrap CI {_fmt(boot['ci95_low'])} to {_fmt(boot['ci95_high'])})")
    o = r["original_approach_rerun"]
    print(f"\nOriginal approach rerun (same-match stats, random 75/25 split, n_val={o['n_val']}; NOT a forecast)")
    for name, m in o["models"].items():
        print(f"  {name:26s} train acc {_fmt(m['train_accuracy'])}  val acc {_fmt(m['val_accuracy'])}  "
              f"val log loss {_fmt(m['val_log_loss'])}  fixture call {m['fixture_call']}")
    for name, b in o["baselines"].items():
        if name != "train_class_frequencies":
            print(f"  {name:26s} " + "  ".join(f"{k} {_fmt(v)}" for k, v in b.items()))
    p = r["leak_free_fixture_prediction"]
    print(f"\nLeak-free prediction, {p['home']} (home) vs {p['away']}, as of {p['as_of']}:")
    print(f"  call {p['call_for_home']}  P(win) {_fmt(p['p_win'])}  P(draw) {_fmt(p['p_draw'])}  "
          f"P(loss) {_fmt(p['p_loss'])}")
    print(f"  form windows end {p['home_form_last_match']} ({p['home']}) and "
          f"{p['away_form_last_match']} ({p['away']})")
    a = r["actual_result"]
    print(f"Actual result: {p['home']} {a['home_goals']}-{a['away_goals']} {p['away']} ({a['outcome_for_home']})")


def main() -> None:
    results = run_all()
    print_report(results)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "metrics.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {path.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()
