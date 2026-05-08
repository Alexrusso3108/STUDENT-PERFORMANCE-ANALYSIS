import sqlite3
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os

app = Flask(__name__, static_folder='.')
CORS(app)

DB_PATH = "predictions.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            student_id TEXT,
            student_name TEXT,
            study_hours REAL,
            attendance REAL,
            prev_marks REAL,
            assignment_score REAL,
            internal_marks REAL,
            ses TEXT,
            gender TEXT,
            model_used TEXT,
            predicted_score REAL,
            predicted_grade TEXT,
            predicted_result TEXT,
            confidence REAL,
            at_risk BOOLEAN
        )
    ''')
    conn.commit()
    conn.close()

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('.', path)

@app.route('/save_prediction', methods=['POST'])
def save_prediction():
    data = request.json
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (
                student_id, student_name, study_hours, attendance, prev_marks,
                assignment_score, internal_marks, ses, gender, model_used,
                predicted_score, predicted_grade, predicted_result, confidence, at_risk
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data.get('student_id', ''),
            data.get('student_name', ''),
            data.get('study_hours', 0),
            data.get('attendance', 0),
            data.get('prev_marks', 0),
            data.get('assignment_score', 0),
            data.get('internal_marks', 0),
            data.get('ses', ''),
            data.get('gender', ''),
            data.get('model_used', ''),
            data.get('predicted_score', 0),
            data.get('predicted_grade', ''),
            data.get('predicted_result', ''),
            data.get('confidence', 0),
            bool(data.get('at_risk', False))
        ))
        conn.commit()
        conn.close()
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM predictions')
    total = c.fetchone()[0]
    conn.close()
    return jsonify({"total_predictions": total})

@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 50')
        rows = c.fetchall()
        conn.close()
        
        predictions = []
        for row in rows:
            predictions.append(dict(row))
        return jsonify(predictions)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    init_db()
    print("Starting GlowLogics Flask Backend with SQLite on port 8090...")
    app.run(host='127.0.0.1', port=8090, debug=True, use_reloader=False)
