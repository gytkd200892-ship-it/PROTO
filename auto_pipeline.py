"""
NBA 프로토 매일 자동화 파이프라인 (수집 -> 복기 자동 정산 -> 가중치 재학습 -> 결과 저장)
---------------------------------------------------------------------------------
GitHub Actions에서 매일 자동으로 실행되어 기존 nba_proto_model.py,
nba_data_collector.py, 그리고 모바일 웹 앱(nba_proto_app.html)의 복기 로그를
하나로 연결합니다.

실행:
  1) 실제 NBA API 기준 자동 실행:
     python3 auto_pipeline.py --season 2026-27

  2) 데모 모드(로컬 검증용):
     python3 auto_pipeline.py --demo
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from nba_data_collector import build_matchups_dataframe, fetch_raw_game_log
from nba_proto_model import NBAProtoModel, make_demo_data, norm_cdf, SPREAD_STD, TOTAL_STD

DATA_DIR = Path("data")
GAMES_CSV = DATA_DIR / "nba_2026_games.csv"
JOURNAL_CSV = DATA_DIR / "journal.csv"
RATINGS_JSON = DATA_DIR / "team_ratings.json"
BEST_PARAMS_JSON = DATA_DIR / "best_params.json"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def auto_settle_journal(games_df: pd.DataFrame, journal_path: Path) -> Tuple[int, pd.DataFrame]:
    """journal.csv 안의 PENDING 기록을 종료된 경기 점수와 대조해 자동 정산합니다."""
    if not journal_path.exists():
        return 0, pd.DataFrame()

    journal = pd.read_csv(journal_path, encoding="utf-8-sig")
    if journal.empty or "status" not in journal.columns:
        return 0, journal

    g = games_df.copy()
    g["date"] = pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d")
    lookup: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    for _, row in g.iterrows():
        key = (str(row["date"]), str(row["home_team"]), str(row["away_team"]))
        lookup[key] = (float(row["home_pts"]), float(row["away_pts"]))

    settled_now = 0
    for idx, row in journal.iterrows():
        if str(row.get("status", "")).upper() != "PENDING":
            continue
        date_str = str(row.get("date", ""))[:10]
        h_code = str(row.get("homeCode", row.get("home_team", ""))).strip()
        a_code = str(row.get("awayCode", row.get("away_team", ""))).strip()
        key = (date_str, h_code, a_code)
        if key not in lookup:
            continue

        hp, ap = lookup[key]
        diff = hp - ap
        total = hp + ap
        market = str(row.get("market", ""))
        odds = float(row.get("odds", 1.0) or 1.0)
        stake = float(row.get("stake", 10000) or 10000)
        spread_line = row.get("spreadLine", np.nan)
        total_line = row.get("totalLine", np.nan)

        status = None
        if "홈 승" in market or "ML_HOME" in market:
            status = "WIN" if hp > ap else "LOSE"
        elif "원정 승" in market or "ML_AWAY" in market:
            status = "WIN" if ap > hp else "LOSE"
        elif "홈 핸디" in market and pd.notna(spread_line):
            margin = diff + float(spread_line)
            status = "PUSH" if margin == 0 else ("WIN" if margin > 0 else "LOSE")
        elif "원정 핸디" in market and pd.notna(spread_line):
            margin = diff + float(spread_line)
            status = "PUSH" if margin == 0 else ("WIN" if margin < 0 else "LOSE")
        elif "오버" in market and pd.notna(total_line):
            status = "PUSH" if total == float(total_line) else ("WIN" if total > float(total_line) else "LOSE")
        elif "언더" in market and pd.notna(total_line):
            status = "PUSH" if total == float(total_line) else ("WIN" if total < float(total_line) else "LOSE")

        if status is not None:
            journal.at[idx, "status"] = status
            journal.at[idx, "actual_score"] = f"{int(hp)}-{int(ap)}"
            journal.at[idx, "pnl"] = (
                round(stake * (odds - 1.0), 0) if status == "WIN"
                else (-round(stake, 0) if status == "LOSE" else 0.0)
            )
            settled_now += 1

    journal.to_csv(journal_path, index=False, encoding="utf-8-sig")
    return settled_now, journal


def evaluate_params(games_df: pd.DataFrame, elo_k: float, home_adv: float, b2b_penalty: float) -> Tuple[float, float]:
    """시간순 Walk-Forward 방식으로 (Brier Score, 승패 적중률)을 평가합니다."""
    df = games_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    warmup = min(80, max(10, len(df) // 4))

    model = NBAProtoModel(elo_k=elo_k, home_adv=home_adv, b2b_penalty=b2b_penalty)
    briers: List[float] = []
    correct = 0

    for idx, row in df.iterrows():
        h, a = str(row["home_team"]), str(row["away_team"])
        hp, ap = float(row["home_pts"]), float(row["away_pts"])
        gdate = row["date"]
        h_rest = row.get("home_rest_days", None)
        a_rest = row.get("away_rest_days", None)

        pred = model.predict(h, a, gdate, h_rest, a_rest)
        actual = 1.0 if hp > ap else 0.0
        if idx >= warmup:
            p = pred["home_win_prob"]
            briers.append((p - actual) ** 2)
            if (p >= 0.5 and actual == 1.0) or (p < 0.5 and actual == 0.0):
                correct += 1

        model.update(h, a, hp, ap, gdate, h_rest, a_rest)

    if not briers:
        return 0.25, 0.5
    return float(np.mean(briers)), float(correct / len(briers))




ESPN_NBA_ABBR_MAP = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
}


def normalize_nba_code(raw: str) -> str:
    code = str(raw or "").strip().upper()
    return ESPN_NBA_ABBR_MAP.get(code, code)


def compute_team_recent_dates(games_df: pd.DataFrame) -> Dict[str, List[datetime.date]]:
    """팀별 최근 경기 날짜 리스트(오름차순)를 반환합니다."""
    recent: Dict[str, List] = {}
    if games_df is None or games_df.empty:
        return recent
    g = games_df.copy()
    g["date_obj"] = pd.to_datetime(g["date"]).dt.date
    for _, row in g.iterrows():
        d = row["date_obj"]
        for col in ("home_team", "away_team"):
            code = normalize_nba_code(row[col])
            recent.setdefault(code, []).append(d)
    for code in recent:
        recent[code] = sorted(set(recent[code]))
    return recent


def compute_team_splits(games_df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    """경기 로그에서 팀별 실제 전적(W-L), L10, 홈/원정 스플릿, 시즌 평균 득실점을 계산합니다."""
    stats: Dict[str, Dict[str, object]] = {}
    if games_df is None or games_df.empty:
        return stats

    df = games_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    def ensure_team(code: str) -> Dict[str, object]:
        if code not in stats:
            stats[code] = {
                "w": 0, "l": 0,
                "hw": 0, "hl": 0,
                "aw": 0, "al": 0,
                "scored": 0.0, "allowed": 0.0,
                "results": [],  # 1=승, 0=패 (시간순)
            }
        return stats[code]

    for _, row in df.iterrows():
        h = normalize_nba_code(row["home_team"])
        a = normalize_nba_code(row["away_team"])
        hp = float(row["home_pts"])
        ap = float(row["away_pts"])

        hs = ensure_team(h)
        as_ = ensure_team(a)

        hs["scored"] += hp
        hs["allowed"] += ap
        as_["scored"] += ap
        as_["allowed"] += hp

        if hp > ap:
            hs["w"] += 1
            hs["hw"] += 1
            hs["results"].append(1)
            as_["l"] += 1
            as_["al"] += 1
            as_["results"].append(0)
        else:
            hs["l"] += 1
            hs["hl"] += 1
            hs["results"].append(0)
            as_["w"] += 1
            as_["aw"] += 1
            as_["results"].append(1)

    out: Dict[str, Dict[str, object]] = {}
    for code, s in stats.items():
        gp = int(s["w"]) + int(s["l"])
        l10 = s["results"][-10:]
        l10w = int(sum(l10))
        l10l = int(len(l10) - l10w)
        out[code] = {
            "games_played": gp,
            "w": int(s["w"]),
            "l": int(s["l"]),
            "hw": int(s["hw"]),
            "hl": int(s["hl"]),
            "aw": int(s["aw"]),
            "al": int(s["al"]),
            "l10w": l10w,
            "l10l": l10l,
            "ppg": round(float(s["scored"]) / gp, 1) if gp > 0 else 112.0,
            "oppg": round(float(s["allowed"]) / gp, 1) if gp > 0 else 112.0,
        }
    return out


def calc_rest_flags(team_dates: List, game_date) -> Dict[str, object]:
    """특정 경기일 기준으로 휴식일/B2B/3in4 여부를 계산합니다."""
    prev = [d for d in team_dates if d < game_date]
    if not prev:
        return {"rest_days": None, "b2b": False, "is_3in4": False}
    last_d = prev[-1]
    rest_days = (game_date - last_d).days
    games_last_3d = sum(1 for d in prev if (game_date - d).days <= 3)
    return {
        "rest_days": int(rest_days),
        "b2b": rest_days == 1,
        "is_3in4": games_last_3d >= 2,
    }


def _build_upcoming_entry(
    home_code: str,
    away_code: str,
    dt_utc: datetime | None,
    gdate_et,
    team_dates: Dict[str, List],
    extra_note: str = "",
) -> Dict[str, object]:
    kst = timezone(timedelta(hours=9))
    time_kst = dt_utc.astimezone(kst).strftime("%m/%d %H:%M") if dt_utc else ""
    hf = calc_rest_flags(team_dates.get(home_code, []), gdate_et)
    af = calc_rest_flags(team_dates.get(away_code, []), gdate_et)
    note_parts = []
    if hf["b2b"]:
        note_parts.append(f"{home_code} B2B")
    if af["b2b"]:
        note_parts.append(f"{away_code} B2B")
    if not note_parts and (hf["is_3in4"] or af["is_3in4"]):
        note_parts.append("3in4 일정")
    if extra_note:
        note_parts.append(extra_note)
    return {
        "time_kst": time_kst,
        "home_code": home_code,
        "away_code": away_code,
        "home_rest_days": hf["rest_days"],
        "away_rest_days": af["rest_days"],
        "home_b2b": hf["b2b"],
        "away_b2b": af["b2b"],
        "home_3in4": hf["is_3in4"],
        "away_3in4": af["is_3in4"],
        "note": " · ".join(note_parts),
        "_sort_ts": dt_utc.timestamp() if dt_utc else 0.0,
        "_gdate_et": str(gdate_et),
    }


def _fetch_espn_nba_day(date_yyyymmdd: str, team_dates: Dict[str, List], timeout: int = 12) -> List[Dict[str, object]]:
    """ESPN NBA 단일 날짜(YYYYMMDD) 스코어보드에서 예정/진행 중 경기를 조회합니다."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_yyyymmdd}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    events = data.get("events", []) or []
    entries: List[Dict[str, object]] = []
    for ev in events:
        status_type = ev.get("status", {}).get("type", {}) or {}
        if status_type.get("completed") or status_type.get("name") == "STATUS_FINAL":
            continue
        comps = ev.get("competitions", []) or []
        if not comps:
            continue
        competitors = comps[0].get("competitors", []) or []
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            continue
        home_code = normalize_nba_code(home_c.get("team", {}).get("abbreviation", ""))
        away_code = normalize_nba_code(away_c.get("team", {}).get("abbreviation", ""))
        if not home_code or not away_code:
            continue

        dt_utc = None
        gdate_et = datetime.strptime(date_yyyymmdd, "%Y%m%d").date()
        ev_date = ev.get("date", "")
        if ev_date:
            try:
                dt_utc = datetime.fromisoformat(ev_date.replace("Z", "+00:00"))
                gdate_et = (dt_utc - timedelta(hours=5)).date()
            except Exception:
                pass

        extra_note = ""
        odds_list = comps[0].get("odds", []) or []
        if odds_list and isinstance(odds_list[0], dict):
            details = str(odds_list[0].get("details", "") or "").strip()
            if details:
                extra_note = details

        entries.append(_build_upcoming_entry(home_code, away_code, dt_utc, gdate_et, team_dates, extra_note))
    return entries


def _fetch_nba_cdn_today(team_dates: Dict[str, List], timeout: int = 12) -> List[Dict[str, object]]:
    """NBA 공식 라이브 스코어보드 JSON에서 미종료/예정 경기를 조회합니다."""
    url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    scoreboard = data.get("scoreboard", {}) or {}
    game_date_str = scoreboard.get("gameDate", "")
    raw_games = scoreboard.get("games", []) or []
    entries: List[Dict[str, object]] = []
    for g in raw_games:
        # gameStatus: 1=예정, 2=진행중, 3=종료
        if g.get("gameStatus") == 3:
            continue
        home_code = normalize_nba_code(g.get("homeTeam", {}).get("teamTricode", ""))
        away_code = normalize_nba_code(g.get("awayTeam", {}).get("teamTricode", ""))
        if not home_code or not away_code:
            continue
        gt_utc = g.get("gameTimeUTC", "")
        dt_utc = None
        gdate_et = None
        if gt_utc:
            try:
                dt_utc = datetime.fromisoformat(gt_utc.replace("Z", "+00:00"))
                gdate_et = (dt_utc - timedelta(hours=5)).date()
            except Exception:
                pass
        if gdate_et is None and game_date_str:
            try:
                gdate_et = datetime.strptime(game_date_str, "%Y-%m-%d").date()
            except Exception:
                gdate_et = (datetime.now(timezone.utc) - timedelta(hours=5)).date()
        if gdate_et is None:
            gdate_et = (datetime.now(timezone.utc) - timedelta(hours=5)).date()

        entries.append(_build_upcoming_entry(home_code, away_code, dt_utc, gdate_et, team_dates))
    return entries


def fetch_upcoming_games(games_df: pd.DataFrame, timeout: int = 12) -> List[Dict[str, object]]:
    """NBA CDN과 ESPN 단일 날짜(오늘/내일 ET) 스코어보드를 결합해 다가오는 경기를 안정적으로 가져옵니다."""
    team_dates = compute_team_recent_dates(games_df)
    now_et = (datetime.now(timezone.utc) - timedelta(hours=5)).date()
    dedup: Dict[Tuple[str, str, str], Dict[str, object]] = {}

    # 1) NBA CDN 시도
    try:
        for item in _fetch_nba_cdn_today(team_dates, timeout=timeout):
            key = (item["_gdate_et"], item["home_code"], item["away_code"])
            dedup[key] = item
    except Exception as exc:
        print(f"      -> NBA CDN 일정 조회 생략: {exc}")

    # 2) ESPN 단일 날짜(오늘/내일/모레 ET) 보강 (HTTP 400 방지를 위해 range 금지)
    for offset in (0, 1, 2):
        d_str = (now_et + timedelta(days=offset)).strftime("%Y%m%d")
        try:
            for item in _fetch_espn_nba_day(d_str, team_dates, timeout=timeout):
                key = (item["_gdate_et"], item["home_code"], item["away_code"])
                # ESPN은 배당 details(note)가 있을 수 있으므로 기존 항목보다 우선하거나 보강
                if key not in dedup or (not dedup[key].get("note") and item.get("note")):
                    dedup[key] = item
        except Exception as exc:
            print(f"      -> ESPN 일정 조회 생략({d_str}): {exc}")
        # 오늘/내일 기준 충분한 예정 경기가 확보되면 모레는 생략
        if offset == 1 and len(dedup) >= 3:
            break

    items = sorted(dedup.values(), key=lambda x: (x["_sort_ts"], x["home_code"]))
    cleaned: List[Dict[str, object]] = []
    for it in items[:16]:
        cleaned.append({k: v for k, v in it.items() if not k.startswith("_")})
    return cleaned


def tune_and_export_ratings(games_df: pd.DataFrame, fetch_schedule: bool = True) -> Dict[str, object]:
    """최근 성적을 바탕으로 최적 하이퍼파라미터를 자동 탐색하고 최신 팀 레이팅/전적 스플릿을 저장합니다."""
    grid_k = [16.0, 20.0, 24.0]
    grid_home = [50.0, 65.0, 80.0]
    grid_b2b = [20.0, 35.0, 50.0]

    best = (999.0, 0.0, 20.0, 65.0, 35.0)  # brier, acc, k, home, b2b
    for k in grid_k:
        for ha in grid_home:
            for b2b in grid_b2b:
                brier, acc = evaluate_params(games_df, k, ha, b2b)
                if brier < best[0]:
                    best = (brier, acc, k, ha, b2b)

    best_brier, best_acc, best_k, best_home, best_b2b = best

    # 최적 파라미터로 전체 경기 다시 학습해 최신 Elo 산출
    df = games_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    model = NBAProtoModel(elo_k=best_k, home_adv=best_home, b2b_penalty=best_b2b)
    for _, row in df.iterrows():
        model.update(
            str(row["home_team"]),
            str(row["away_team"]),
            float(row["home_pts"]),
            float(row["away_pts"]),
            row["date"],
            row.get("home_rest_days", None),
            row.get("away_rest_days", None),
        )

    splits = compute_team_splits(df)
    teams_out = []
    for code, st in sorted(model.teams.items(), key=lambda x: x[1].elo, reverse=True):
        sp = splits.get(normalize_nba_code(code), {})
        teams_out.append({
            "code": normalize_nba_code(code),
            "elo": round(st.elo, 1),
            "srs": round((st.elo - 1500.0) / 28.0, 2),
            "avg_scored_l10": round(st.avg_scored(10), 1),
            "avg_allowed_l10": round(st.avg_allowed(10), 1),
            "games_played": sp.get("games_played", 0),
            "w": sp.get("w", 0),
            "l": sp.get("l", 0),
            "hw": sp.get("hw", 0),
            "hl": sp.get("hl", 0),
            "aw": sp.get("aw", 0),
            "al": sp.get("al", 0),
            "l10w": sp.get("l10w", 0),
            "l10l": sp.get("l10l", 0),
            "ppg": sp.get("ppg", round(st.avg_scored(10), 1)),
            "oppg": sp.get("oppg", round(st.avg_allowed(10), 1)),
        })

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games_count": int(len(df)),
        "best_params": {
            "elo_k": best_k,
            "home_adv": best_home,
            "b2b_penalty": best_b2b,
        },
        "validation": {
            "brier_score": round(best_brier, 4),
            "ml_accuracy": round(best_acc, 4),
        },
        "teams": teams_out,
        "upcoming_games": fetch_upcoming_games(games_df) if fetch_schedule else [],
    }

    RATINGS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    BEST_PARAMS_JSON.write_text(json.dumps(payload["best_params"], ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA 프로토 매일 자동화 파이프라인")
    parser.add_argument("--season", type=str, default="2026-27")
    parser.add_argument("--demo", action="store_true", help="외부 API 대신 데모 데이터로 테스트")
    args = parser.parse_args()

    ensure_data_dir()

    if args.demo:
        print("[1/4] 데모 NBA 경기 데이터 생성 중...")
        games_df = make_demo_data(n_games=300)
        games_df.to_csv(GAMES_CSV, index=False, encoding="utf-8-sig")
    else:
        print(f"[1/4] {args.season} NBA 최신 경기 기록 수집 중...")
        raw_log = fetch_raw_game_log(season=args.season, season_type="Regular Season", timeout=30)
        games_df = build_matchups_dataframe(raw_log)
        games_df.to_csv(GAMES_CSV, index=False, encoding="utf-8-sig")
        print(f"      -> {len(games_df)}경기 저장 완료 ({GAMES_CSV})")

    print("[2/4] 복기 로그(journal.csv) PENDING 항목 자동 정산 중...")
    settled_count, _ = auto_settle_journal(games_df, JOURNAL_CSV)
    print(f"      -> 신규 자동 정산: {settled_count}건")

    print("[3/4] 오차(Brier) 최소화 하이퍼파라미터 자동 재학습 중...")
    payload = tune_and_export_ratings(games_df, fetch_schedule=not args.demo)
    print(
        f"      -> 최적 파라미터: K={payload['best_params']['elo_k']}, "
        f"HOME={payload['best_params']['home_adv']}, B2B={payload['best_params']['b2b_penalty']} | "
        f"Brier={payload['validation']['brier_score']:.4f}, 적중률={payload['validation']['ml_accuracy']*100:.2f}%"
    )

    print(f"[4/4] 완료! 최신 팀 레이팅 저장 -> {RATINGS_JSON}")


if __name__ == "__main__":
    main()
