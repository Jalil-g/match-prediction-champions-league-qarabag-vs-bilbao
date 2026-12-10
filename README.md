# Match prediction: Athletic Club vs Qarabag FK (Champions League, 22 Oct 2025)

A small data-science project from October 2025. I scraped two seasons of FBref match logs for 27 clubs,
trained classifiers to label a match Win / Draw / Loss, and used them a week before kick-off to predict the
UEFA Champions League league-phase match **Athletic Club vs Qarabag FK** (San Mames, Bilbao, 22 October 2025).
This revision (December 2026) records what actually happened, explains what was wrong with the original method,
and adds a leak-free model evaluated honestly against simple baselines.

## Result at a glance

**Actual result: Athletic Club 3-1 Qarabag FK.**

| Model | When | Call for Athletic | P(win) | P(draw) | P(loss) | Right? |
|---|---|---|---|---|---|---|
| XGBoost (basic) | Oct 2025, pre-match | Win | 0.625 | 0.197 | 0.178 | yes |
| XGBoost (class-weighted) | Oct 2025, pre-match | Win | 0.354 | 0.301 | 0.345 | yes |
| SVM (RBF) | Oct 2025, pre-match | Loss | 0.292 | 0.304 | 0.403 | no |
| Leak-free logistic regression | Dec 2026, data up to the match only | Win | 0.572 | 0.101 | 0.327 | yes |

The October 2025 rows are copied from the saved outputs of the notebook as committed on 15 October 2025,
a week before the match: [`470c4d1`](https://github.com/Jalil-g/match-prediction-champions-league-qarabag-vs-bilbao/blob/470c4d1/data_clean_train.ipynb).

How to read this: three of four calls were right, but one match proves nothing about a model. The more
important finding is that **none of these models shows real predictive skill on held-out matches**:

| Leak-free model, chronological test (Jan-May 2025) | Test rows | Accuracy | Log loss |
|---|---|---|---|
| Logistic regression, team form + venue | 691 | 0.507 | 1.001 |
| Baseline: always "Win" | 691 | 0.527 | n/a |
| Baseline: class frequencies | 691 | 0.527 | 1.019 |
| Logistic regression, team + opponent form + venue | 216 | 0.472 | 1.028 |
| Baseline: always "Loss" (majority in that subset) | 216 | 0.412 | n/a |
| Baseline: class frequencies | 216 | 0.412 | 1.054 |

The log-loss gains over the class-frequency baseline (-0.017 and -0.026) have 95% bootstrap intervals that
include zero (-0.038 to +0.003 and -0.078 to +0.030). A simple form model on this data does not beat the
baseline in any way that can be told apart from noise. Nothing was tuned to change that.

## What was wrong with the original method

- **Target leakage.** The October models used `xG`, `xGA`, `xGDiff`, `Poss` and `is_Home` **of the match being
  classified**. Those exist only after the final whistle, so the models learned "given how a match went, who won?",
  not "who will win?". Even so, rerun deterministically they score 0.525-0.610 validation accuracy, against 0.530
  for always saying "Win" and 0.613 for the one-line rule "Win if xGDiff > 0". The basic XGBoost has 0.92 training
  accuracy and a worse log loss (1.038) than predicting class frequencies (1.017).
- **Leaky split.** A random 75/25 split, with matches between two clubs in the data appearing twice (once from
  each side), so many validation matches had their mirror image in training.
- **A broken fixture row.** Athletic were marked as the away side (`is_Home = 0`), and the "goals conceded" input
  held what Qarabag concede, so the row described Athletic as conceding more than they create.
- **No current-season data.** The file `qarabag_bilbao_2025_2026.csv` contained no 2025-26 matches: a caching bug in
  the scraper re-saved the 2023-25 rows under that name. Qarabag's latest data point was January 2025, and their file
  holds only European matches.
- **Not reproducible.** Files were read in OS-dependent order, so the random split, the accuracies and even one
  model's call (class-weighted XGBoost: Win on Windows, Loss on macOS) changed between machines.

All of this is fixed in this revision; the numbers above come from the fixed pipeline.

## How it works now

1. `matchpred.load_matches()` reads `data/*_matchlogs.csv` in sorted order, keeps date, competition, venue,
   goals, xG, xGA, possession and opponent, and takes the outcome from FBref's own W/D/L column
   (shootout scores like `1 (4)` are parsed as 1 goal).
2. `add_form_features()` gives each row the club's average goals for/against, xG, xGA and possession over its
   **previous** 5 matches (at least 3 needed), plus the same for the opponent when the opponent is one of the 27 clubs.
3. `evaluate_form_models()` trains a standardised multinomial logistic regression on matches up to 31 Dec 2024
   and tests on Jan-May 2025, next to the two baselines.
4. `predict_match(home, away, as_of)` refits on everything before `as_of` and scores one row from the home side.
   It works for any two of the 27 clubs, within the 2023-25 snapshot.
5. `original_approach()` reruns the October 2025 models for comparison, clearly labelled as not a forecast.

The notebook `data_clean_train.ipynb` walks through all of this with tables and a few plots.
`python -m matchpred` prints the same numbers and writes `results/metrics.json`.

## Data

- **Source:** [FBref](https://fbref.com) (Sports Reference LLC), "Scores & Fixtures, All Competitions" tables;
  expected-goals figures originate from Opta.
- **Snapshot:** scraped 14-15 October 2025. Seasons 2023-24 and 2024-25 (11 Jul 2023 to 31 May 2025).
- **Coverage:** 27 clubs, 2,639 team-match rows, 2,346 with goals, xG, xGA and possession. Mostly elite clubs from
  the big five leagues, so "Win" is 53% of rows.
- **Known limits:** Qarabag's file holds only their 32 European matches (18 with xG), none from the Azerbaijani
  league. Two files were saved under the wrong club and have been relabelled: the IDs listed as Real Sociedad and
  Real Betis were in fact Nottingham Forest and Celta Vigo. Real Sociedad and Real Betis are therefore not in the data.
- **Frozen.** The scraper (`scripts/fbref_data_downloader.py`) no longer works: on 10 Dec 2026 FBref answered it with
  HTTP 403 and a Cloudflare challenge. FBref has also reportedly stopped publishing xG (January 2026; secondary
  reports, not confirmed here). The data cannot be refreshed with this code, and the script is kept for reference only.

**The data is not included in this repository.** The match logs were collected from FBref (Sports Reference LLC)
on 14-15 October 2025, and expected-goals figures originate from Opta; they remain subject to their owners' terms, so
the CSV files are not redistributed here. Earlier commits did include them. The committed notebook outputs and
`results/metrics.json` contain only aggregate numbers produced from that snapshot.

To rerun the analysis you need your own copy of the match logs: one `data/<club>_matchlogs.csv` per club with the
FBref "Scores & Fixtures" columns plus a `Team` column (`matchpred.load_matches()` shows exactly which columns are
read). `data/` is git-ignored.

## Setup and usage

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                             # run the tests (data-dependent ones are skipped without data/)

# these two need the match logs in data/ (see "Data" above)
python -m matchpred                # print the evaluation, write results/metrics.json
jupyter nbconvert --to notebook --execute --inplace data_clean_train.ipynb   # rerun the notebook
```

The notebook is committed with its outputs, so it can be read without the data. With the data in place, results
are deterministic: two runs give identical numbers.

## Repository layout

```
data/                         (git-ignored) your local copy of the match logs; not distributed
data_clean_train.ipynb        the case study notebook
matchpred.py                  cleaning, features, models, evaluation (python -m matchpred)
results/metrics.json          numbers produced by python -m matchpred
tests/                        pytest tests (cleaning, leak guard, data snapshot)
scripts/fbref_data_downloader.py   historical scraper (blocked by FBref, kept for reference)
requirements.txt              pinned dependencies
```

## Limitations and possible next steps

- Five-match form from two seasons of 27 mostly elite clubs is too little signal; the test sets are small
  (691 rows, or 108 matches for the opponent-aware model).
- No opponent-strength rating (for example Elo) and no domestic-league data for Qarabag.
- A genuine forecaster would need current-season data from a new, properly licensed or openly published source.
  That would be a separate project.

## License

No license has been chosen yet for the code. The match data is not distributed with this repository; see the
notice above.
