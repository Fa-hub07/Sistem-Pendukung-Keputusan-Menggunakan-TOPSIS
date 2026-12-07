from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from datetime import datetime


def connect(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path):
    conn = connect(db_path)
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS criteria (
        code TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        attribute TEXT NOT NULL CHECK (lower(attribute) IN ('benefit','cost')),
        description TEXT DEFAULT '',
        active INTEGER NOT NULL DEFAULT 1
    );
    CREATE TABLE IF NOT EXISTS alternatives (
        code TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1
    );
    CREATE TABLE IF NOT EXISTS alternative_values (
        alternative_code TEXT NOT NULL REFERENCES alternatives(code) ON DELETE CASCADE,
        criterion_code TEXT NOT NULL REFERENCES criteria(code) ON DELETE CASCADE,
        value REAL NOT NULL,
        PRIMARY KEY (alternative_code, criterion_code)
    );
    CREATE TABLE IF NOT EXISTS manual_weights (
        criterion_code TEXT PRIMARY KEY REFERENCES criteria(code) ON DELETE CASCADE,
        weight REAL NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS calculation_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        created_by TEXT NOT NULL,
        weighting_method TEXT NOT NULL,
        weights_json TEXT NOT NULL,
        snapshot_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        username TEXT NOT NULL,
        action TEXT NOT NULL,
        module TEXT NOT NULL,
        detail TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_audit_created_at ON audit_logs(created_at);
    CREATE INDEX IF NOT EXISTS idx_calculation_created_at ON calculation_snapshots(created_at);
    """)
    conn.execute("INSERT OR IGNORE INTO settings(key,value) VALUES('weighting_method','MANUAL')")
    legacy_exists = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='weights'").fetchone()
    if legacy_exists:
        try:
            legacy_rows = conn.execute("SELECT criterion_code, weight FROM weights").fetchall()
            for legacy in legacy_rows:
                conn.execute("INSERT OR IGNORE INTO manual_weights(criterion_code,weight) VALUES(?,?)",
                             (legacy["criterion_code"], float(legacy["weight"])))
        except sqlite3.Error:
            pass
    defaults = {"C1": 0.25, "C2": 0.15, "C3": 0.25, "C4": 0.20, "C5": 0.15}
    for code, weight in defaults.items():
        conn.execute("INSERT OR IGNORE INTO manual_weights(criterion_code,weight) "
                     "SELECT ?, ? WHERE EXISTS(SELECT 1 FROM criteria WHERE code=?)",
                     (code, weight, code))
    conn.commit()
    conn.close()


def get_counts(db_path):
    conn = connect(db_path)
    result = {
        "alternatives": conn.execute("SELECT COUNT(*) FROM alternatives WHERE active=1").fetchone()[0],
        "all_alternatives": conn.execute("SELECT COUNT(*) FROM alternatives").fetchone()[0],
        "criteria": conn.execute("SELECT COUNT(*) FROM criteria WHERE active=1").fetchone()[0],
    }
    conn.close()
    return result


def import_initial_dataset(db_path, criteria, alternatives, default_weights):
    conn = connect(db_path)
    try:
        conn.execute("BEGIN")
        for c in criteria:
            conn.execute("INSERT OR IGNORE INTO criteria(code,name,attribute,description,active) VALUES(?,?,?,?,1)",
                         (c["code"], c["name"], c["attribute"], c.get("description", "")))
            conn.execute("INSERT OR IGNORE INTO manual_weights(criterion_code,weight) VALUES(?,?)",
                         (c["code"], float(default_weights.get(c["code"], 0.0))))
        for a in alternatives:
            conn.execute("INSERT OR IGNORE INTO alternatives(code,name,active) VALUES(?,?,1)",
                         (a["code"], a["name"]))
            for code, value in a["values"].items():
                conn.execute("INSERT OR REPLACE INTO alternative_values(alternative_code,criterion_code,value) VALUES(?,?,?)",
                             (a["code"], code, float(value)))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_criteria(db_path, active_only=True):
    conn = connect(db_path)
    where = "WHERE active=1" if active_only else ""
    rows = conn.execute(f"SELECT * FROM criteria {where} ORDER BY code").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_criterion(db_path, code, name, attribute, description=""):
    conn = connect(db_path)
    try:
        conn.execute("INSERT INTO criteria(code,name,attribute,description,active) VALUES(?,?,?,?,1)",
                     (code, name, attribute, description))
        conn.execute("INSERT OR IGNORE INTO manual_weights(criterion_code,weight) VALUES(?,0)", (code,))
        conn.commit()
    finally:
        conn.close()


def update_criterion(db_path, code, name, attribute, description=""):
    conn = connect(db_path)
    conn.execute("UPDATE criteria SET name=?,attribute=?,description=?,active=1 WHERE code=?",
                 (name, attribute, description, code))
    conn.commit()
    conn.close()


def delete_criterion(db_path, code):
    conn = connect(db_path)
    conn.execute("DELETE FROM criteria WHERE code=?", (code,))
    conn.commit()
    conn.close()


def get_alternatives(db_path, active_only=True):
    conn = connect(db_path)
    where = "WHERE a.active=1" if active_only else ""
    rows = conn.execute(f"""
        SELECT a.code, a.name, a.active, v.criterion_code, v.value
        FROM alternatives a
        LEFT JOIN alternative_values v ON v.alternative_code=a.code
        {where}
        ORDER BY a.code
    """).fetchall()
    conn.close()
    result = {}
    for row in rows:
        item = result.setdefault(row["code"], {"code": row["code"], "name": row["name"], "active": row["active"]})
        if row["criterion_code"] is not None:
            item[row["criterion_code"]] = float(row["value"])
    return list(result.values())


def upsert_alternative(db_path, code, name, values):
    conn = connect(db_path)
    try:
        conn.execute("INSERT INTO alternatives(code,name,active) VALUES(?,?,1) "
                     "ON CONFLICT(code) DO UPDATE SET name=excluded.name", (code, name))
        for criterion_code, value in values.items():
            conn.execute("INSERT INTO alternative_values(alternative_code,criterion_code,value) VALUES(?,?,?) "
                         "ON CONFLICT(alternative_code,criterion_code) DO UPDATE SET value=excluded.value",
                         (code, criterion_code, float(value)))
        conn.commit()
    finally:
        conn.close()


def delete_alternative(db_path, code):
    conn = connect(db_path)
    conn.execute("DELETE FROM alternatives WHERE code=?", (code,))
    conn.commit()
    conn.close()


def set_alternative_active(db_path, code, active):
    conn = connect(db_path)
    conn.execute("UPDATE alternatives SET active=? WHERE code=?", (int(active), code))
    conn.commit()
    conn.close()


def get_manual_weights(db_path):
    conn = connect(db_path)
    rows = conn.execute("SELECT criterion_code,weight FROM manual_weights").fetchall()
    conn.close()
    return {r["criterion_code"]: float(r["weight"]) for r in rows}


def save_manual_weights(db_path, weights):
    conn = connect(db_path)
    try:
        for code, weight in weights.items():
            conn.execute("INSERT INTO manual_weights(criterion_code,weight) VALUES(?,?) "
                         "ON CONFLICT(criterion_code) DO UPDATE SET weight=excluded.weight",
                         (code, float(weight)))
        conn.commit()
    finally:
        conn.close()


def get_setting(db_path, key, default=None):
    conn = connect(db_path)
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(db_path, key, value):
    conn = connect(db_path)
    conn.execute("INSERT INTO settings(key,value) VALUES(?,?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))
    conn.commit()
    conn.close()


def log_action(db_path, username, action, module, detail):
    conn = connect(db_path)
    conn.execute("INSERT INTO audit_logs(created_at,username,action,module,detail) VALUES(?,?,?,?,?)",
                 (datetime.now().astimezone().isoformat(timespec="seconds"), username, action, module, detail))
    conn.commit()
    conn.close()


def get_audit_logs(db_path, limit=2000):
    conn = connect(db_path)
    rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_calculation(db_path, username, weighting_method, weights, snapshot):
    conn = connect(db_path)
    cur = conn.execute("INSERT INTO calculation_snapshots(created_at,created_by,weighting_method,weights_json,snapshot_json) "
                        "VALUES(?,?,?,?,?)",
                        (datetime.now().astimezone().isoformat(timespec="seconds"), username,
                         weighting_method, json.dumps(weights, ensure_ascii=False),
                         json.dumps(snapshot, ensure_ascii=False)))
    calc_id = cur.lastrowid
    conn.commit()
    conn.close()
    return calc_id


def get_calculations(db_path, limit=100):
    conn = connect(db_path)
    rows = conn.execute("SELECT id,created_at,created_by,weighting_method FROM calculation_snapshots ORDER BY id DESC LIMIT ?",
                        (int(limit),)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_calculation(db_path, calc_id):
    conn = connect(db_path)
    row = conn.execute("SELECT * FROM calculation_snapshots WHERE id=?", (int(calc_id),)).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row["id"], "created_at": row["created_at"], "created_by": row["created_by"],
        "weighting_method": row["weighting_method"],
        "weights": json.loads(row["weights_json"]),
        "snapshot": json.loads(row["snapshot_json"]),
    }


def get_latest_calculation(db_path):
    rows = get_calculations(db_path, limit=1)
    return rows[0] if rows else None
