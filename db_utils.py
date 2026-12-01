import sqlite3
import json
import os

DB_PATH = os.environ.get("RAG_INTENT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "clarified_intents.db"))

def init_intent_db():
    """Create table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            original_query TEXT NOT NULL,
            intent_type TEXT NOT NULL,
            mandatory_fields TEXT,
            secondary_fields TEXT,
            tertiary_fields TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    print("✅ Intent database ready")

def save_intent(session_id, original_query, intent_type, mandatory, secondary, tertiary):
    """Store clarified intent as JSON strings."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO user_intents (session_id, original_query, intent_type, mandatory_fields, secondary_fields, tertiary_fields)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, original_query, intent_type,
          json.dumps(mandatory), json.dumps(secondary), json.dumps(tertiary)))
    conn.commit()
    conn.close()

def get_recent_intents(session_id, limit=5):
    """Retrieve recent intents for context (optional)."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT original_query, intent_type, mandatory_fields, timestamp
        FROM user_intents
        WHERE session_id = ?
        ORDER BY timestamp DESC
        LIMIT ?
    """, (session_id, limit))
    rows = cursor.fetchall()
    conn.close()
    return rows