
import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "shurinet.db")


def connect_db():
    return sqlite3.connect(DB_NAME)


def initialize_database():
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            src TEXT NOT NULL,
            dst TEXT NOT NULL,
            text TEXT NOT NULL,
            priority TEXT NOT NULL,
            priority_rank INTEGER NOT NULL,
            status TEXT NOT NULL,
            path_json TEXT,
            retries INTEGER DEFAULT 0,
            created_at REAL NOT NULL,
            ack_at REAL
        )
    """)

    conn.commit()
    conn.close()


def save_message(message):
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO messages (
            id, src, dst, text, priority,
            priority_rank, status, path_json,
            retries, created_at, ack_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        message["id"], message["src"], message["dst"],
        message["text"], message["priority"],
        message["priority_rank"], message["status"],
        message.get("path_json"), message.get("retries", 0),
        message["created_at"], message.get("ack_at")
    ))

    conn.commit()
    conn.close()


def get_queued_messages():
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM messages
        WHERE status = 'QUEUED'
        ORDER BY priority_rank ASC, created_at ASC
    """)

    messages = cursor.fetchall()
    conn.close()
    return messages


def update_message_status(
    message_id, status, ack_at=None,
    path_json=None, retries=None
):
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE messages
        SET status = ?,
            ack_at = CASE
                WHEN ? = 'DELIVERED' THEN ?
                WHEN ? = 'QUEUED' THEN NULL
                ELSE ack_at
            END,
            path_json = COALESCE(?, path_json),
            retries = COALESCE(?, retries)
        WHERE id = ?
    """, (
        status, status, ack_at, status,
        path_json, retries, message_id
    ))

    conn.commit()
    conn.close()


def get_all_messages():
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, src, dst, priority, status,
               path_json, retries, created_at, ack_at
        FROM messages
        ORDER BY created_at ASC
    """)

    messages = cursor.fetchall()
    conn.close()
    return messages
