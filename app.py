from flask import Flask, render_template, Response, jsonify
import cv2, time
from detector import FocusDetector
from database import init_db, insert_session, get_all_sessions
from datetime import datetime
import pandas as pd

app = Flask(__name__)
init_db()

detector = FocusDetector()
cap = cv2.VideoCapture(0)

running = False
start_time = None

focus_sec = drowsy_sec = away_sec = lying_sec = 0

def gen_frames():
    global focus_sec, drowsy_sec, away_sec

    while True:
        success, frame = cap.read()
        if not success:
            break

        status, _, _, _ = detector.analyze(frame)

        if running:
            if status == "focus":
                focus_sec += 1
            elif status == "drowsy":
                drowsy_sec += 1
            elif status == "away":
                away_sec += 1

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/session/start')
def start():
    global running, start_time
    running = True
    start_time = datetime.now()
    return jsonify({"msg": "started"})

@app.route('/session/end')
def end():
    global running, focus_sec, drowsy_sec, away_sec

    running = False
    end_time = datetime.now()

    total = focus_sec + drowsy_sec + away_sec

    score_raw = (focus_sec*1.0) + (drowsy_sec*-0.5) + (away_sec*-1.0)
    score = max(0, round((score_raw/total)*100,1)) if total>0 else 0

    insert_session((
        start_time, end_time, total,
        score, focus_sec, drowsy_sec, away_sec
    ))

    focus_sec = drowsy_sec = away_sec = 0

    return jsonify({"score": score})

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/api/data')
def data():
    return jsonify(get_all_sessions())

@app.route('/api/pattern')
def pattern():
    rows = get_all_sessions()
    if not rows:
        return jsonify({})

    df = pd.DataFrame(rows, columns=[
        "id","start_time","end_time","duration_sec",
        "focus_score","focus_sec","drowsy_sec","away_sec"
    ])

    df["start_time"] = pd.to_datetime(df["start_time"])
    df["hour"] = df["start_time"].dt.hour

    hourly = df.groupby("hour")["focus_score"].mean().round(1).to_dict()

    best = max(hourly, key=hourly.get)
    worst = min(hourly, key=hourly.get)

    return jsonify({
        "hourly": hourly,
        "feedback": f"{best}시에 집중 최고 / {worst}시에 집중 낮음"
    })

if __name__ == '__main__':
    app.run(debug=True)