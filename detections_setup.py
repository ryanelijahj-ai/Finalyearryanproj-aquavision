import sqlite3
import os

DB_PATH = "detections.db"

def init_db():
    """Initialize the detections database."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT,
            class TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox TEXT,
            image_path TEXT
        )
    """)
    conn.commit()
    conn.close()
    print(f"✅ Database '{DB_PATH}' initialized in {os.path.abspath(DB_PATH)}")

if __name__ == "__main__":
    init_db()
    print("Run complete. Use in app_enhanced.py/iot_dashboard.py")

