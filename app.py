"""
app.py — IPL Predictor Dashboard (FINAL CLEAN VERSION)
"""

import sys, os, base64
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory
from src.preprocessing import build_inference_row

app = Flask(__name__)

# ─── Load data ────────────────────────────────────────────────────
matches = pd.read_csv("data/matches.csv")
deliveries = pd.read_csv("data/deliveries.csv")

# ---------------- TEAM CLEANING ----------------
TEAM_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}

for col in ["team1", "team2", "toss_winner", "winner"]:
    if col in matches.columns:
        matches[col] = matches[col].replace(TEAM_MAP)

# ---------------- VENUE CLEANING (ADD THIS 🔥) ----------------

# Remove text after comma (very powerful fix)
matches["venue"] = matches["venue"].astype(str).str.replace(r",.*", "", regex=True)

# Remove extra spaces
matches["venue"] = matches["venue"].str.strip()

# Optional: normalize case
matches["venue"] = matches["venue"].str.title()

# ---------------- NOW CREATE UNIQUE VALUES ----------------

teams = sorted(set(matches["team1"].unique()) | set(matches["team2"].unique()))
venues = sorted(matches["venue"].dropna().unique())
players = sorted(deliveries["batter"].dropna().unique())

# ─── Load models ──────────────────────────────────────────────────
# Winner
winner_model   = joblib.load("outputs/winner_model.pkl")
winner_columns = joblib.load("outputs/winner_columns.pkl")
winner_scaler  = joblib.load("outputs/winner_scaler.pkl")
winner_scores  = joblib.load("outputs/winner_scores.pkl")

# Shared Stats
team_stats     = joblib.load("outputs/team_stats.pkl")
h2h_stats      = joblib.load("outputs/h2h_stats.pkl")
venue_stats    = joblib.load("outputs/venue_stats.pkl")
season_stats   = joblib.load("outputs/season_stats.pkl")

# Toss
toss_model     = joblib.load("outputs/toss_model.pkl")
toss_columns   = joblib.load("outputs/toss_columns.pkl")
toss_scaler    = joblib.load("outputs/toss_scaler.pkl")
toss_team_stats= joblib.load("outputs/toss_team_stats.pkl")
toss_h2h_stats = joblib.load("outputs/toss_h2h_stats.pkl")
toss_venue_stats= joblib.load("outputs/toss_venue_stats.pkl")
toss_season_stats= joblib.load("outputs/toss_season_stats.pkl")
toss_scores    = joblib.load("outputs/toss_scores.pkl")

# Score
score_model    = joblib.load("outputs/score_model.pkl")
score_scaler   = joblib.load("outputs/score_scaler.pkl")
score_scores   = joblib.load("outputs/score_scores.pkl")
score_columns  = joblib.load("outputs/score_columns.pkl")
score_le_bat   = joblib.load("outputs/score_le_bat.pkl")
score_le_bowl  = joblib.load("outputs/score_le_bowl.pkl")
score_le_venue = joblib.load("outputs/score_le_venue.pkl")
venue_bat_avg_stats  = joblib.load("outputs/venue_bat_avg.pkl")

# Player
player_model   = joblib.load("outputs/player_model.pkl")
player_cols    = joblib.load("outputs/player_columns.pkl")
player_scaler  = joblib.load("outputs/player_scaler.pkl")
player_scores  = joblib.load("outputs/player_scores.pkl")


# ─── Helper Functions ─────────────────────────────────────────────

def safe_le(le, val):
    if val in le.classes_:
        return le.transform([val])[0]
    return 0


def get_best_model(model_dict):
    best_model = None
    best_score = -1

    for model, score in model_dict.items():
        if score > best_score:
            best_score = score
            best_model = model

    return {
        "model": best_model,
        "score": round(best_score, 2)
    }


def get_best_score_model(score_dict):

    # If single value
    if isinstance(score_dict, (int, float)):
        return {
            "model": "Score Model",
            "r2": round(score_dict * 100, 2),
            "rmse": 0
        }

    # If dictionary
    if isinstance(score_dict, dict):

        best_model = None
        best_r2 = -1
        best_rmse = 0

        for model, metrics in score_dict.items():
            if not isinstance(metrics, dict):
                continue

            r2 = metrics.get("r2", 0)

            if r2 > best_r2:
                best_r2 = r2
                best_model = model
                best_rmse = metrics.get("rmse", 0)

        return {
            "model": best_model or "N/A",
            "r2": round(best_r2 * 100, 2),
            "rmse": round(best_rmse, 2)
        }

    return {
        "model": "N/A",
        "r2": 0,
        "rmse": 0
    }


# ─── Page Routes ──────────────────────────────────────────────────

@app.route("/")
def dashboard():
    return render_template("dashboard.html", teams=teams, venues=venues)

@app.route("/winner")
def winner_page():
    return render_template("winner.html", teams=teams, venues=venues)

@app.route("/toss")
def toss_page():
    return render_template("toss.html", teams=teams)

@app.route("/plots")
def plots_page():
    return render_template("plots.html")

@app.route("/score")
def score_page():
    return render_template("score.html", teams=teams, venues=venues)

@app.route("/h2h")
def h2h_page():
    return render_template("h2h.html", teams=teams)

@app.route("/player")
def player_page():
    return render_template("player.html", teams=teams, players=players)

# ─── Prediction APIs ──────────────────────────────────────────────

@app.route("/predict_winner", methods=["POST"])
def predict_winner():
    d = request.json

    t1 = d["team1"]; t2 = d["team2"]
    tw = d.get("toss_winner"); td = d.get("toss_decision")
    venue = d.get("venue", "")
    season = d.get("season", "2024")

    X = build_inference_row(t1, t2, tw, td, venue, season,
                             team_stats, venue_stats, h2h_stats, season_stats, winner_columns)
    X_scaled = winner_scaler.transform(X)

    pred = winner_model.predict(X_scaled)[0]
    winner = t1 if pred == 1 else t2

    return jsonify({"winner": winner})


@app.route("/predict_toss", methods=["POST"])
def predict_toss():
    d = request.json
    t1 = d["team1"]; t2 = d["team2"]
    venue = d.get("venue", "")
    season = d.get("season", "2024")

    X = build_inference_row(t1, t2, "", "", venue, season,
                             toss_team_stats, toss_venue_stats, toss_h2h_stats, toss_season_stats, toss_columns)
    X_scaled = toss_scaler.transform(X)

    pred = toss_model.predict(X_scaled)[0]
    toss_winner = t1 if pred == 1 else t2

    return jsonify({"toss_winner": toss_winner})


@app.route("/predict_score", methods=["POST"])
def predict_score():
    d = request.json

    over_raw = d.get("over", "").strip() if isinstance(d.get("over"), str) else d.get("over", "")
    if not over_raw:
        return jsonify({"error": "Please enter current over."}), 400
    over = float(over_raw)
    if over <= 0:
        return jsonify({"error": "Over must be greater than 0."}), 400
    runs = float(d.get("cum_runs") or over * 8)
    wickets = float(d.get("cum_wickets") or 0)
    bat = d.get("batting_team", "")
    bowl = d.get("bowling_team", "")

    # ✅ REQUIRED FEATURES (FIX)
    crr = runs / over if over > 0 else 0

    venue = d.get("venue", "")
    venue_bat_avg = venue_bat_avg_stats.get((bat, venue), 165.0)

    # ✅ CREATE INPUT
    X = pd.DataFrame([{
        "over": over,
        "cum_runs": runs,
        "cum_wickets": wickets,
        "runs_last5": runs,
        "crr": crr,                   # ✅ FIX
        "venue_bat_avg": venue_bat_avg,  # ✅ FIX
        "bat_enc": safe_le(score_le_bat, bat),
        "bowl_enc": safe_le(score_le_bowl, bowl),
        "venue_enc": safe_le(score_le_venue, venue),
    }])

    # ✅ FIX ORDER + MISSING COLS (CRITICAL)
    X = X.reindex(columns=score_columns, fill_value=0)

    X = score_scaler.transform(X)
    pred = score_model.predict(X)[0]

    return jsonify({
        "score": int(pred),
        "low": int(pred - 10),
        "high": int(pred + 10)
    })


# ─── Dashboard API ────────────────────────────────────────────────

@app.route("/api/stats")
def api_stats():

    wins = matches["winner"].value_counts().head(10).to_dict()

    toss_impact = matches.dropna(subset=["winner", "toss_winner"])
    toss_win_pct = round(
        (toss_impact["toss_winner"] == toss_impact["winner"]).mean() * 100, 1
    )

    toss_dec = matches["toss_decision"].value_counts().to_dict()
    # season_counts = matches["season"].value_counts().sort_index().to_dict()
    venue_counts = matches["venue"].value_counts().head(8).to_dict()

    # Convert season to string first
    matches["season"] = matches["season"].astype(str)

    # Extract numeric year for sorting
    matches["season_num"] = matches["season"].str.extract(r'(\d{4})').astype(int)

    # Count matches
    season_counts_df = matches.groupby("season_num").size().reset_index(name="matches")

    # Sort properly
    season_counts_df = season_counts_df.sort_values("season_num")

    # Convert to dict
    season_counts = {
        str(row["season_num"]): int(row["matches"])
        for _, row in season_counts_df.iterrows()
    }

    best_winner = get_best_model(winner_scores)
    best_toss = get_best_model(toss_scores)
    best_score = get_best_score_model(score_scores)
    best_player = get_best_model(player_scores)

    # ── Model score details ───────────────────────────────────────
    winner_detail = {k: round(v, 2) for k, v in joblib.load("outputs/winner_scores.pkl").items()}
    toss_detail   = {k: round(v, 2) for k, v in joblib.load("outputs/toss_scores.pkl").items()}
    score_detail  = joblib.load("outputs/score_scores.pkl")
    player_detail = {k: round(v, 2) for k, v in joblib.load("outputs/player_scores.pkl").items()}

    return jsonify({
        "total_matches": int(len(matches)),
        "total_seasons": int(matches["season"].nunique()),
        "total_teams": int(len(teams)),
        "toss_win_pct": toss_win_pct,

        "top_teams": wins,
        "toss_decisions": toss_dec,
        "season_matches": {str(k): v for k, v in season_counts.items()},
        "top_venues": venue_counts,

        "best_models": {
            "winner": best_winner,
            "toss": best_toss,
            "score": best_score,
            "player": best_player
        },
        "model_details": {
            "winner": winner_detail,
            "toss": toss_detail,
            "score": {k: round(v.get("r2", 0) * 100, 2) if isinstance(v, dict) else 0 for k, v in score_detail.items()},
            "player": player_detail
        }
    })


@app.route("/api/head2head")
def head2head():
    t1 = request.args.get("t1", "")
    t2 = request.args.get("t2", "")

    if not t1 or not t2:
        return jsonify({})

    m = matches[((matches["team1"] == t1) & (matches["team2"] == t2)) |
                ((matches["team1"] == t2) & (matches["team2"] == t1))]

    return jsonify({
        "total": len(m),
        "t1_wins": int((m["winner"] == t1).sum()),
        "t2_wins": int((m["winner"] == t2).sum()),
    })

@app.route("/predict_player", methods=["POST"])
def predict_player():
    data = request.get_json()

    import pandas as pd

    input_data = pd.DataFrame([{
        "batting_team": data.get("batting_team"),
        "bowling_team": data.get("bowling_team"),
        "player_avg": float(data.get("player_avg", 0)),
        "last5_avg": float(data.get("last5_avg", 0)),
        "strike_rate": 120
    }])

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=player_cols, fill_value=0)
    input_scaled = player_scaler.transform(input_data)

    pred = player_model.predict(input_scaled)[0]

    return jsonify({"prediction": round(pred, 2)})


@app.route("/api/plots")
def api_plots():
    """Return list of EDA plot filenames."""
    plots_dir = os.path.join(os.path.dirname(__file__), "outputs", "plots")
    files = sorted([f for f in os.listdir(plots_dir) if f.endswith(".png")])
    return jsonify({"plots": files})


@app.route("/outputs/plots/<filename>")
def serve_plot(filename):
    plots_dir = os.path.join(os.path.dirname(__file__), "outputs", "plots")
    return send_from_directory(plots_dir, filename)


# ─── Run ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🏑 IPL Dashboard running → http://localhost:5001")
    app.run(debug=True, port=5001)