
import sqlite3
import json
import uuid

DB_NAME = "chat_history.db"


# 1. Database connection
def get_connection():

    return sqlite3.connect(DB_NAME)


# 2. Initialize database
def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            sources TEXT,
            feedback TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


# 3. Create new conversation
def create_session():

    session_id = str(uuid.uuid4())

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO sessions (session_id, title) VALUES (?, ?)",
        (session_id, "New conversation")
    )

    conn.commit()
    conn.close()

    return session_id


# 4. Save user and assistant messages
def save_message(session_id, role, content, sources=None):

    conn = get_connection()
    cursor = conn.cursor()

    source_data = json.dumps(sources or [])

    cursor.execute("""
        INSERT INTO messages
        (session_id, role, content, sources)
        VALUES (?, ?, ?, ?)
    """, (session_id, role, content, source_data))

    message_id = cursor.lastrowid

    if role == "user":

        cursor.execute("""
            UPDATE sessions
            SET title = ?
            WHERE session_id = ?
            AND title = 'New conversation'
        """, (content[:45], session_id))

    conn.commit()
    conn.close()

    return message_id


# 5. Retrieve messages
def get_messages(session_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, role, content, sources, feedback
        FROM messages
        WHERE session_id = ?
        ORDER BY id
    """, (session_id,))

    rows = cursor.fetchall()

    conn.close()

    messages = []

    for row in rows:

        messages.append({
            "id": row[0],
            "role": row[1],
            "content": row[2],
            "sources": json.loads(row[3] or "[]"),
            "feedback": row[4]
        })

    return messages


# 6. Retrieve all conversations
def get_sessions():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT session_id, title
        FROM sessions
        ORDER BY created_at DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows


# 7. Save user feedback
def save_feedback(message_id, feedback):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE messages
        SET feedback = ?
        WHERE id = ?
    """, (feedback, message_id))

    conn.commit()
    conn.close()


# 8. Delete conversations older than 30 days
def delete_old_chats():

    conn = get_connection()
    cursor = conn.cursor()

    # Delete messages belonging to old conversations
    cursor.execute("""
        DELETE FROM messages
        WHERE session_id IN (
            SELECT session_id
            FROM sessions
            WHERE created_at < datetime('now', '-2 minutes')
        )
    """)

    # Delete old conversations
    cursor.execute("""
        DELETE FROM sessions
        WHERE created_at < datetime('now', '-2 minutes')
    """)

    conn.commit()
    conn.close()
