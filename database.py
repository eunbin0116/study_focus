import sqlite3

def get_db():
    return sqlite3.connect("focus.db", check_same_thread=False)

def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        start_time TEXT,
        end_time TEXT,
        duration_sec INTEGER,
        focus_score REAL,
        focus_sec INTEGER,
        drowsy_sec INTEGER,
        away_sec INTEGER
    )
    """)

    conn.commit()
    conn.close()

def insert_session(data):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO sessions (
        start_time, end_time, duration_sec,
        focus_score, focus_sec, drowsy_sec, away_sec
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """, data)

    conn.commit()
    conn.close()

def get_all_sessions():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("SELECT * FROM sessions ORDER BY id DESC")
    rows = cur.fetchall()

    conn.close()
    return rows