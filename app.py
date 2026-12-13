from pathlib import Path
from datetime import datetime
import json
import os
import random
import sqlite3
import time

import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import check_password_hash, generate_password_hash

from train_model import FEATURES, CLASS_NAMES, make_dataset, train

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "securesense.db"
MODEL_DIR = BASE_DIR / "models"
METRICS_PATH = MODEL_DIR / "metrics.json"

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "change-this-secret-key-before-deployment")
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "SecureSense@123")
ADMIN_PASSWORD_HASH = generate_password_hash(ADMIN_PASSWORD)

# Train models on first launch if artifacts are absent.
if not (MODEL_DIR / "proposed_mlp.joblib").exists() or not METRICS_PATH.exists():
    train()

proposed_model = joblib.load(MODEL_DIR / "proposed_mlp.joblib")
rf_model = joblib.load(MODEL_DIR / "random_forest.joblib")
metrics = json.loads(METRICS_PATH.read_text())


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, temperature REAL, humidity REAL, light REAL,
            motion REAL, enclosure TEXT, predicted_class TEXT,
            confidence REAL, trust_overall REAL, risk TEXT
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, category TEXT, message TEXT, severity TEXT,
            acknowledged INTEGER DEFAULT 0
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS controls (
            id INTEGER PRIMARY KEY CHECK(id=1),
            system_mode TEXT, buzzer INTEGER
        )""")
        con.execute("INSERT OR IGNORE INTO controls(id, system_mode, buzzer) VALUES(1, 'ARMED', 0)")


init_db()


def sensor_sample(kind="NORMAL"):
    """Create one software sensor sample. Replace this with ESP32/Firebase input later."""
    rng = np.random.default_rng()
    temp = float(rng.normal(28, 2.5))
    humidity = float(np.clip(rng.normal(60, 8), 20, 95))
    light = float(np.clip(rng.normal(480, 130), 10, 1000))
    ax, ay, az = float(rng.normal(0, .15)), float(rng.normal(0, .15)), float(rng.normal(9.81, .18))
    gx, gy, gz = float(rng.normal(0, 1.5)), float(rng.normal(0, 1.5)), float(rng.normal(0, 1.5))
    td, hd, ld = float(rng.normal(0, .2)), float(rng.normal(0, .8)), float(rng.normal(0, 10))
    enclosure = 0
    flatline = float(rng.uniform(0, .05))

    if kind == "TAMPERING":
        ax, ay, az = float(rng.normal(1.1, .3)), float(rng.normal(-.9, .3)), float(rng.normal(8.7, .6))
        gx, gy, gz = float(rng.normal(25, 8)), float(rng.normal(20, 8)), float(rng.normal(12, 5))
        enclosure = 1 if random.random() < .85 else 0
    elif kind == "SPOOFING":
        temp = float(rng.choice([65, 72, 18]))
        td = float(rng.normal(20, 4))
        hd = float(rng.normal(12, 3))
        ld = float(rng.normal(110, 25))
        flatline = float(rng.uniform(.8, 1.0))
        # Keep physical context relatively still to model electronic/data injection.
    elif kind == "SUSPICIOUS":
        td = float(rng.normal(7, 2))
        flatline = .65

    motion = float(np.sqrt(ax**2 + ay**2 + az**2))
    sample = {
        "temperature": temp, "humidity": humidity, "light": light,
        "accel_x": ax, "accel_y": ay, "accel_z": az,
        "gyro_x": gx, "gyro_y": gy, "gyro_z": gz,
        "temperature_delta": td, "humidity_delta": hd, "light_delta": ld,
        "motion_magnitude": motion, "enclosure_open": float(enclosure),
        "flatline_score": flatline
    }
    return sample


def trust_scores(s):
    # Transparent demo trust heuristic. Calibrate thresholds with real device data.
    motion_penalty = min(45, max(0, (s["motion_magnitude"] - 10.0) * 7.5))
    temp_penalty = min(55, abs(s["temperature_delta"]) * 2.2)
    humidity_penalty = min(35, abs(s["humidity_delta"]) * 1.8)
    light_penalty = min(35, abs(s["light_delta"]) * .16)
    flat_penalty = s["flatline_score"] * 70
    enclosure_penalty = 65 if s["enclosure_open"] else 0

    scores = {
        "temperature": round(max(0, 100 - temp_penalty - flat_penalty * .35), 1),
        "humidity": round(max(0, 100 - humidity_penalty - flat_penalty * .25), 1),
        "light": round(max(0, 100 - light_penalty - flat_penalty * .25), 1),
        "motion": round(max(0, 100 - motion_penalty), 1),
        "enclosure": round(35 if enclosure_penalty else 100, 1)
    }
    scores["overall"] = round(sum(scores.values()) / len(scores), 1)
    return scores


def classify(s):
    x = np.array([[s[f] for f in FEATURES]], dtype=float)
    probabilities = proposed_model.predict_proba(x)[0]
    idx = int(np.argmax(probabilities))
    confidence = float(probabilities[idx])
    label = CLASS_NAMES[idx]
    trust = trust_scores(s)

    # Transparent conservative safety overlay: a physical enclosure opening is
    # an explicit tamper event, not a claim made by the ML classifier alone.
    if s["enclosure_open"] >= 0.5:
        label = "TAMPERING"
        confidence = max(confidence, 0.90)
    elif s["flatline_score"] > 0.75 and abs(s["temperature_delta"]) > 8:
        label = "SPOOFING"
        confidence = max(confidence, 0.85)

    if confidence < 0.55:
        label = "SUSPICIOUS"
    risk = "LOW" if label == "NORMAL" else ("MEDIUM" if label == "SUSPICIOUS" else "HIGH")
    return label, confidence, trust, risk, probabilities.tolist()


def save_result(s, label, confidence, trust, risk):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with db() as con:
        con.execute("""INSERT INTO readings
            (timestamp, temperature, humidity, light, motion, enclosure,
             predicted_class, confidence, trust_overall, risk)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (now, s["temperature"], s["humidity"], s["light"],
             s["motion_magnitude"], "OPEN" if s["enclosure_open"] else "CLOSED",
             label, confidence, trust["overall"], risk))
        if label != "NORMAL":
            con.execute("""INSERT INTO alerts(timestamp, category, message, severity)
                VALUES (?, ?, ?, ?)""",
                (now, label, f"{label} behaviour detected by software simulation.", risk))


def latest_reading():
    with db() as con:
        row = con.execute("SELECT * FROM readings ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def get_controls():
    with db() as con:
        row = con.execute("SELECT * FROM controls WHERE id=1").fetchone()
    return dict(row)


def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


PAGE_INFO = {
    "dashboard": ("Dashboard", "Live security overview and device status."),
    "sensors": ("Live Sensor Monitoring", "Current and recent sensor measurements."),
    "detection": ("TinyML Detection", "Three-class sensor behaviour classification."),
    "trust": ("Adaptive Sensor Trust", "Sensor-wise reliability and trust history."),
    "simulation": ("Attack Simulation", "Generate controlled software attack scenarios."),
    "alerts": ("Security Alerts", "Review and acknowledge security events."),
    "control": ("Manual Control", "Authorized security mode and buzzer controls."),
    "history": ("Historical Analysis", "Review sensor, trust and classification history."),
    "performance": ("Model Performance", "Training metrics and confusion matrices."),
    "comparison": ("Algorithm Comparison", "Proposed MLP candidate versus Random Forest baseline.")
}


@app.route("/")
def index():
    return redirect(url_for("dashboard") if session.get("logged_in") else url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == ADMIN_USERNAME and check_password_hash(ADMIN_PASSWORD_HASH, password):
            session.clear()
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    latest = latest_reading()
    with db() as con:
        total_alerts = con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        recent = [dict(r) for r in con.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 5")]
        total_readings = con.execute("SELECT COUNT(*) FROM readings").fetchone()[0]
    return render_template("page.html", page="dashboard", info=PAGE_INFO["dashboard"],
                           latest=latest, controls=get_controls(), alerts=recent,
                           total_alerts=total_alerts, total_readings=total_readings,
                           metrics=metrics)


@app.route("/sensors")
@login_required
def sensors():
    return render_template("page.html", page="sensors", info=PAGE_INFO["sensors"], latest=latest_reading())


@app.route("/detection")
@login_required
def detection():
    return render_template("page.html", page="detection", info=PAGE_INFO["detection"], latest=latest_reading())


@app.route("/trust")
@login_required
def trust():
    latest = latest_reading()
    s = sensor_sample()
    return render_template("page.html", page="trust", info=PAGE_INFO["trust"],
                           trust=trust_scores(s), latest=latest)


@app.route("/simulation", methods=["GET", "POST"])
@login_required
def simulation():
    result = None
    if request.method == "POST":
        kind = request.form.get("attack_type", "NORMAL")
        if kind not in ["NORMAL", "TAMPERING", "SPOOFING", "SUSPICIOUS"]:
            kind = "NORMAL"
        sample = sensor_sample(kind)
        label, confidence, trust, risk, probs = classify(sample)
        save_result(sample, label, confidence, trust, risk)
        result = {"sample": sample, "label": label, "confidence": confidence,
                  "trust": trust, "risk": risk, "probabilities": probs}
        flash(f"Simulation completed: {label}", "success")
    return render_template("page.html", page="simulation", info=PAGE_INFO["simulation"], result=result)


@app.route("/alerts")
@login_required
def alerts():
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 100")]
    return render_template("page.html", page="alerts", info=PAGE_INFO["alerts"], alerts=rows)


@app.route("/alerts/ack/<int:alert_id>", methods=["POST"])
@login_required
def ack_alert(alert_id):
    with db() as con:
        con.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))
    return redirect(url_for("alerts"))


@app.route("/control", methods=["GET", "POST"])
@login_required
def control():
    if request.method == "POST":
        mode = request.form.get("system_mode", "ARMED")
        buzzer = 1 if request.form.get("buzzer") == "on" else 0
        if mode not in ["ARMED", "DISARMED"]:
            mode = "ARMED"
        with db() as con:
            con.execute("UPDATE controls SET system_mode=?, buzzer=? WHERE id=1", (mode, buzzer))
        flash("Control settings updated.", "success")
    return render_template("page.html", page="control", info=PAGE_INFO["control"], controls=get_controls())


@app.route("/history")
@login_required
def history():
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM readings ORDER BY id DESC LIMIT 100")]
    return render_template("page.html", page="history", info=PAGE_INFO["history"], rows=rows)


@app.route("/performance")
@login_required
def performance():
    return render_template("page.html", page="performance", info=PAGE_INFO["performance"], metrics=metrics)


@app.route("/comparison")
@login_required
def comparison():
    return render_template("page.html", page="comparison", info=PAGE_INFO["comparison"], metrics=metrics)


@app.route("/api/live")
@login_required
def api_live():
    sample = sensor_sample("NORMAL")
    label, confidence, trust, risk, probs = classify(sample)
    save_result(sample, label, confidence, trust, risk)
    return jsonify({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "sample": sample, "label": label, "confidence": confidence,
        "trust": trust, "risk": risk, "probabilities": probs
    })


@app.route("/api/history")
@login_required
def api_history():
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM readings ORDER BY id DESC LIMIT 25")]
    rows.reverse()
    return jsonify(rows)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
