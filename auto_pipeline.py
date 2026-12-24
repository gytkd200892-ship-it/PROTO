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
            code = str(row[col]).strip()
            recent.setdefault(code, []).append(d)
    for code in recent:
        recent[code] = sorted(set(recent[code]))
    return recent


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


def fetch_upcoming_games(games_df: pd.DataFrame, timeout: int = 12) -> List[Dict[str, object]]:
    """NBA 공식 라이브 스코어보드 JSON에서 오늘/다가오는 경기와 B2B 여부를 가져옵니다."""
    url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
    team_dates = compute_team_recent_dates(games_df)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        scoreboard = data.get("scoreboard", {})
        game_date_str = scoreboard.get("gameDate", "")
        raw_games = scoreboard.get("games", []) or []
        out: List[Dict[str, object]] = []
        kst = timezone(timedelta(hours=9))
        for g in raw_games:
            home_code = str(g.get("homeTeam", {}).get("teamTricode", "")).strip()
            away_code = str(g.get("awayTeam", {}).get("teamTricode", "")).strip()
            if not home_code or not away_code:
                continue
            gt_utc = g.get("gameTimeUTC", "")
            time_kst = ""
            gdate_et = None
            if gt_utc:
                try:
                    dt_utc = datetime.fromisoformat(gt_utc.replace("Z", "+00:00"))
                    dt_kst = dt_utc.astimezone(kst)
                    time_kst = dt_kst.strftime("%m/%d %H:%M")
                    gdate_et = (dt_utc - timedelta(hours=5)).date()
                except Exception:
                    pass
            if gdate_et is None and game_date_str:
                try:
                    gdate_et = datetime.strptime(game_date_str, "%Y-%m-%d").date()
                except Exception:
                    gdate_et = datetime.now(timezone.utc).date()
            if gdate_et is None:
                gdate_et = datetime.now(timezone.utc).date()

            hf = calc_rest_flags(team_dates.get(home_code, []), gdate_et)
            af = calc_rest_flags(team_dates.get(away_code, []), gdate_et)
            note_parts = []
            if hf["b2b"]:
                note_parts.append(f"{home_code} B2B")
            if af["b2b"]:
                note_parts.append(f"{away_code} B2B")
            if not note_parts and (hf["is_3in4"] or af["is_3in4"]):
                note_parts.append("3in4 일정")

            out.append({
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
            })
        return out
    except Exception as exc:
        print(f"      -> 오늘 일정 조회 생략(비치명적): {exc}")
        return []


def tune_and_export_ratings(games_df: pd.DataFrame, fetch_schedule: bool = True) -> Dict[str, object]:
    """최근 성적을 바탕으로 최적 하이퍼파라미터를 자동 탐색하고 최신 팀 레이팅을 저장합니다."""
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

    teams_out = []
    for code, st in sorted(model.teams.items(), key=lambda x: x[1].elo, reverse=True):
        teams_out.append({
            "code": code,
            "elo": round(st.elo, 1),
            "avg_scored_l10": round(st.avg_scored(10), 1),
            "avg_allowed_l10": round(st.avg_allowed(10), 1),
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
