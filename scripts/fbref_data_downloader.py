"""
HISTORICAL SCRIPT - kept for reference, not expected to work any more.

This is the scraper that produced the raw files in data/*_matchlogs.csv on
14-15 October 2025 (FBref "Scores & Fixtures, All Competitions" tables for the
2023-24 and 2024-25 seasons).

Status (checked 10 December 2026):
  * FBref answers this client with HTTP 403 and a Cloudflare challenge page.
  * FBref reportedly stopped publishing expected goals (xG) and other
    Opta-derived stats in January 2026 (secondary reports, not confirmed here).
So data/ is a frozen snapshot and cannot be refreshed with this script. Do not
try to work around the block; FBref / Sports Reference terms restrict
automated scraping.

Requires `requests` and `lxml`: pip install -r scripts/requirements-scraper.txt

Usage (historical):  python scripts/fbref_data_downloader.py
Downloads each team's match logs into data/<team>_matchlogs.csv, skipping
seasons already present in an existing file.
"""

from pathlib import Path
import random
import time

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAX_RETRIES = 3
TIMEOUT_SECONDS = 30


class FBRefDownloader:
    def __init__(self, delay_range=(2, 6)):
        self.headers = {"User-Agent": "match-prediction research script (historical, low volume)"}
        self.delay_range = delay_range
        DATA_DIR.mkdir(exist_ok=True)

    def safe_get(self, url):
        """GET with a timeout, a polite delay and a bounded number of retries on HTTP 429."""
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(url, headers=self.headers, timeout=TIMEOUT_SECONDS)
            except requests.RequestException as e:
                print(f"Request failed: {e}")
                return None
            if response.status_code == 429:
                print(f"Rate limited (429), attempt {attempt}/{MAX_RETRIES}. Waiting 60 seconds...")
                time.sleep(60)
                continue
            if response.status_code != 200:
                print(f"Error {response.status_code} fetching {url}")
                return None
            time.sleep(random.uniform(*self.delay_range))
            return response
        print(f"Giving up on {url} after {MAX_RETRIES} rate-limited attempts")
        return None

    def download_matchlogs(self, team_name, team_id, seasons):
        """Download match logs for each season not already in the team's cached file."""
        file_path = DATA_DIR / f"{team_name.lower().replace(' ', '-')}_matchlogs.csv"
        cached = pd.read_csv(file_path) if file_path.exists() else None
        have = set(cached["Season"].astype(str)) if cached is not None and "Season" in cached else set()
        missing = [s for s in seasons if s not in have]
        if not missing:
            print(f"Cached file for {team_name} already covers {seasons}, skipping download.")
            return cached

        print(f"Fetching {team_name} match logs for {missing} ...")
        all_logs = [cached] if cached is not None else []
        for season in missing:
            url = (f"https://fbref.com/en/squads/{team_id}/{season}/matchlogs/all_comps/"
                   f"schedule/{team_name}-Scores-and-Fixtures-All-Competitions")
            resp = self.safe_get(url)
            if not resp:
                continue
            try:
                tables = pd.read_html(resp.content)
            except ValueError as e:
                print(f"No table found for {team_name} {season}: {e}")
                continue
            # The first table on the page has been the fixtures table; check before trusting it.
            df = tables[0]
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ["_".join(col).strip() for col in df.columns]
            if not {"Date", "Result", "Opponent"}.issubset(df.columns):
                print(f"Unexpected table layout for {team_name} {season}, skipping")
                continue
            df["Season"] = season
            df["Team"] = team_name
            all_logs.append(df)
            print(f"{team_name} {season}: {len(df)} matches")

        if not all_logs:
            print(f"No data for {team_name}")
            return None
        combined = pd.concat(all_logs, ignore_index=True)
        combined.to_csv(file_path, index=False)
        print(f"Saved {file_path}")
        return combined


# ----------------------------------------------------------------

if __name__ == "__main__":
    downloader = FBRefDownloader(delay_range=(2, 6))

    teams = {
    # 🇪🇸 Spain – La Liga
    'Real-Madrid': '53a2f082',
    'Barcelona': '206d90db',
    'Atletico-Madrid': 'db3b9613',
    'Athletic-Club-Bilbao': '2b390eca',
    # e4a775cb is Nottingham Forest, not Real Sociedad (the original label was wrong)
    'Nottingham-Forest': 'e4a775cb',
    'Villarreal': '2a8183b3',
    # f25da7fb is Celta Vigo, not Real Betis (the original label was wrong)
    'Celta-Vigo': 'f25da7fb',
    'Sevilla': 'ad2be733',
    'Osasuna': '03c57e2b',
    'Getafe': '7848bd64',
    'Las-Palmas': '0049d422',

    # 🇩🇪 Germany – Bundesliga
    'Bayern-Munich': '054efa67',
    'Borussia-Dortmund': 'add600ae',
    'Bayer-Leverkusen': 'c7a9f859',
    'Eintracht-Frankfurt': 'f0ac8ee6',

    # 🇮🇹 Italy – Serie A
    'Inter-Milan': 'd609edc0',
    'Juventus': 'e0652b02',
    'Atalanta': '922493f3',
    'Napoli': 'd48ad4ff',

    # 🏴 England – Premier League
    'Arsenal': '18bb7c10',
    'Manchester-City': 'b8fd03ef',
    'Tottenham-Hotspur': '361ca564',
    'Chelsea': 'cff3d9bb',
    'Liverpool': '822bd0ba',
    'Newcastle-United': 'b2b47a98',

    # 🇫🇷 France – Ligue 1
    'PSG': 'e2d8892c',
    'Marseille': '5725cc7b',
    'Monaco': 'fd6114db',

    # 🇵🇹 Portugal
    'Benfica': '264d7848',
    'Sporting-CP': '2a609ed9',

    # 🇳🇱 Netherlands
    'Ajax': '19c3f8c4',
    'PSV': 'e334d850',

    # 🇧🇪 Belgium
    'Club-Brugge': 'f1e6c5f1',
    'Union-Saint-Gilloise': 'e14f61a5',

    # 🇬🇷 Greece
    'Olympiacos': '2fdb4aef',

    # 🇩🇰 / 🇨🇭 / 🇨🇿 / 🇨🇾
    'Copenhagen': '18050b20',
    'Slavia-Praha': '111cbfb1',
    'Pafos': 'cb42669e',

    # 🇦🇿 Azerbaijan
    'Qarabag-FK': '44b65410',

    # 🇹🇷 Turkey
    'Galatasaray': 'ecd11ca2',
    'Fenerbahce': 'ae1e2d7d',
    'Besiktas': '0f9294bd',

    # 🇰🇿 Kazakhstan
    'Kairat': '768fb565',

    # 🇭🇺 Hungary
    'Ferencvaros': '6611f992',

    # 🇧🇬 Bulgaria: Ludogorets was listed without a real FBref ID and has been removed

    # 🇸🇰 Slovakia
    'Slovan-Bratislava': 'ae7f2f70',

    # 🇲🇩 Moldova
    'Sheriff-Tiraspol': '50995c1e'
}


    seasons = ['2023-2024', '2024-2025']
    for team, tid in teams.items():
        downloader.download_matchlogs(team, tid, seasons)
