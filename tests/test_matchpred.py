import numpy as np
import pandas as pd
import pytest

import matchpred as m


def raw(rows):
    cols = ["Date", "Comp", "Venue", "Result", "GF", "GA", "xG", "xGA", "Poss", "Opponent", "Team", "Season"]
    return pd.DataFrame(rows, columns=cols)


def test_result_maps_to_outcome():
    df = m.clean_matchlog(raw([
        ["2024-01-01", "La Liga", "Home", "W", "2", "0", 1.5, 0.5, 55, "Getafe", "A", "s"],
        ["2024-01-08", "La Liga", "Away", "D", "1", "1", 1.0, 1.0, 50, "Getafe", "A", "s"],
        ["2024-01-15", "La Liga", "Home", "L", "0", "3", 0.2, 2.5, 40, "Getafe", "A", "s"],
    ]))
    assert df["Outcome"].tolist() == ["Win", "Draw", "Loss"]


def test_shootout_draw_is_not_a_loss():
    df = m.clean_matchlog(raw([
        ["2024-04-17", "Champions Lg", "Away", "D", "1 (4)", "1 (3)", 1.2, 2.0, 40, "eng Manchester City", "A", "s"],
    ]))
    assert df["Outcome"].tolist() == ["Draw"]
    assert df[["GF", "GA"]].iloc[0].tolist() == [1.0, 1.0]
    old = m.clean_matchlog(raw([
        ["2024-04-17", "Champions Lg", "Away", "D", "1 (4)", "1 (3)", 1.2, 2.0, 40, "x", "A", "s"],
    ]), parse_shootouts=False)
    assert old["Outcome"].tolist() == ["Draw"] and old["GF"].isna().all()


@pytest.mark.parametrize("value,expected", [("3", 3.0), (2, 2.0), ("0 (5)", 0.0), ("", np.nan), (None, np.nan)])
def test_parse_score(value, expected):
    got = m.parse_score(value)
    assert (np.isnan(got) and np.isnan(expected)) or got == expected


def test_unparseable_dates_and_missing_results_are_dropped():
    df = m.clean_matchlog(raw([
        ["not a date", "La Liga", "Home", "W", "2", "0", 1.5, 0.5, 55, "x", "A", "s"],
        ["2024-01-08", "La Liga", "Away", None, None, None, None, None, None, "x", "A", "s"],
        ["2024-01-15", "La Liga", "Home", "L", "0", "3", 0.2, 2.5, 40, "x", "A", "s"],
    ]))
    assert len(df) == 1 and df["Date"].iloc[0] == pd.Timestamp("2024-01-15")


def test_opponent_mapping_strips_country_prefix():
    assert m.opponent_team("az Qarabağ") == "Qarabag-FK"
    assert m.opponent_team("Athletic Club") == "Athletic-Club-Bilbao"
    assert m.opponent_team("es Real Sociedad") is None  # not in the data set
    assert m.opponent_team(np.nan) is None


def _team(values, team="A", start="2024-01-01"):
    dates = pd.date_range(start, periods=len(values), freq="7D")
    df = pd.DataFrame({"Date": dates, "Team": team, "Opponent": "x", "OppTeam": None, "Comp": "L",
                       "Outcome": "Win", "is_Home": 1, "is_Away": 0})
    for s in m.STATS:
        df[s] = np.asarray(values, dtype=float)
    return df


def test_form_features_never_include_the_current_match():
    vals = [10, 20, 30, 40, 50, 60, 70]
    out = m.add_form_features(_team(vals), window=5, min_periods=3)
    f = out["form_xG"].tolist()
    # first three rows do not have three earlier matches yet
    assert all(np.isnan(f[:3]))
    assert f[3] == pytest.approx(np.mean([10, 20, 30]))
    assert f[5] == pytest.approx(np.mean([10, 20, 30, 40, 50]))
    assert f[6] == pytest.approx(np.mean([20, 30, 40, 50, 60]))
    # changing a match's own stats must not change its own features
    vals2 = vals[:-1] + [999]
    out2 = m.add_form_features(_team(vals2), window=5, min_periods=3)
    assert out2["form_xG"].iloc[-1] == pytest.approx(f[6])


def test_opponent_form_is_the_opponents_pre_match_form():
    a = _team([1, 2, 3, 4], team="A")
    b = _team([10, 20, 30, 40], team="B")
    a["OppTeam"] = "B"
    b["OppTeam"] = "A"
    out = m.add_form_features(pd.concat([a, b]), window=5, min_periods=3).set_index(["Team", "Date"])
    last = a["Date"].iloc[-1]
    assert out.loc[("A", last), "opp_form_xG"] == pytest.approx(20.0)
    assert out.loc[("B", last), "opp_form_xG"] == pytest.approx(2.0)


def test_form_as_of_matches_rolling_definition():
    df = _team([10, 20, 30, 40, 50, 60, 70])
    nxt = df["Date"].iloc[-1] + pd.Timedelta(days=7)
    assert m.form_as_of(df, "A", nxt)["xG"] == pytest.approx(np.mean([30, 40, 50, 60, 70]))
    # as_of the date of the 7th match: that match is excluded
    assert m.form_as_of(df, "A", df["Date"].iloc[-1])["xG"] == pytest.approx(np.mean([20, 30, 40, 50, 60]))


# --- checks on the local data snapshot (not distributed with the repo; skipped when absent) ---

HAVE_DATA = any(m.DATA_DIR.glob("*_matchlogs.csv"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="FBref snapshot not present in data/ (see README)")


@pytest.fixture(scope="module")
def matches():
    return m.load_matches()


@needs_data
def test_snapshot_row_counts(matches):
    assert len(matches) == 2639
    assert matches["Team"].nunique() == 27
    legacy = m.load_matches(parse_shootouts=False)
    assert len(legacy.dropna(subset=["GF", "GA", "xG", "xGA", "Poss"])) == 2336


@needs_data
def test_team_files_hold_the_club_they_are_named_after():
    for f in sorted(m.DATA_DIR.glob("*_matchlogs.csv")):
        df = pd.read_csv(f)
        assert df["Team"].nunique() == 1
        assert df["Team"].iloc[0].lower() == f.name.removesuffix("_matchlogs.csv")
    forest = pd.read_csv(m.DATA_DIR / "nottingham-forest_matchlogs.csv")
    celta = pd.read_csv(m.DATA_DIR / "celta-vigo_matchlogs.csv")
    assert forest["Comp"].mode()[0] == "Premier League"
    assert celta["Comp"].mode()[0] == "La Liga"
    assert "Iago Aspas" in set(celta["Captain"])


@needs_data
def test_chronological_split_and_baselines(matches):
    res = m.evaluate_form_models(matches)
    for e in res.values():
        assert e["train_dates"][1] <= "2024-12-31" < e["test_dates"][0]
        assert {"always_majority", "class_frequencies"} <= set(e["baselines"])


@needs_data
def test_fixture_row_is_pre_match_with_athletic_at_home(matches):
    p = m.predict_match(matches, m.FIXTURE["home"], m.FIXTURE["away"], m.FIXTURE["date"])
    assert p["feature_row"]["is_Home"] == 1
    assert p["home_form_last_match"] < m.FIXTURE["date"]
    assert p["away_form_last_match"] < m.FIXTURE["date"]
    assert p["p_win"] + p["p_draw"] + p["p_loss"] == pytest.approx(1.0)
