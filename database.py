import sqlite3
import json
from datetime import datetime


def get_connection():
    return sqlite3.connect('career_guidance.db')


def init_db():
    """Initialize the database with required tables"""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY,
        password TEXT NOT NULL,
        email TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS quiz_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        category_scores TEXT,
        career_matches TEXT,
        profile_summary TEXT,
        ai_summary TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (username) REFERENCES users(username)
    )
    ''')

    # Migrate older DBs that lack ai_summary
    cursor.execute("PRAGMA table_info(quiz_results)")
    columns = {row[1] for row in cursor.fetchall()}
    if 'ai_summary' not in columns:
        cursor.execute('ALTER TABLE quiz_results ADD COLUMN ai_summary TEXT')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS learning_paths (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        career_title TEXT,
        path_content TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (username) REFERENCES users(username)
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS career_briefs (
        slug TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        brief_json TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    conn.commit()
    conn.close()


def save_user(username, password, email):
    """Save a new user to the database"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
            (username, password, email)
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False
    except Exception as e:
        print(f"Error saving user: {e}")
        return False


def verify_user(username, password):
    """Verify user credentials"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT password FROM users WHERE username = ?', (username,))
        result = cursor.fetchone()
        conn.close()
        return bool(result and result[0] == password)
    except Exception as e:
        print(f"Error verifying user: {e}")
        return False


def get_user_details(username):
    """Get user details"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT username, email FROM users WHERE username = ?', (username,))
        result = cursor.fetchone()
        conn.close()

        if result:
            return {'username': result[0], 'email': result[1]}
        return {'username': username, 'email': 'Not available'}
    except Exception as e:
        print(f"Error getting user details: {e}")
        return {'username': username, 'email': 'Not available'}


def check_quiz_results(username):
    """Check if quiz results exist for a user"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT id FROM quiz_results WHERE username = ?', (username,))
        result = cursor.fetchone()
        conn.close()
        return result is not None
    except Exception as e:
        print(f"Error checking quiz results: {e}")
        return False


def save_quiz_results(username, category_scores, career_matches, profile_summary, ai_summary=None):
    """Save quiz results for a user"""
    try:
        conn = get_connection()
        cursor = conn.cursor()

        category_scores_json = json.dumps(category_scores)
        career_matches_json = json.dumps(career_matches)
        profile_summary_json = json.dumps(profile_summary)
        ai_summary_json = json.dumps(ai_summary) if ai_summary is not None else None

        cursor.execute('SELECT id FROM quiz_results WHERE username = ?', (username,))
        existing = cursor.fetchone()

        if existing:
            cursor.execute('''
            UPDATE quiz_results
            SET category_scores = ?, career_matches = ?, profile_summary = ?,
                ai_summary = ?, created_at = CURRENT_TIMESTAMP
            WHERE username = ?
            ''', (category_scores_json, career_matches_json, profile_summary_json,
                  ai_summary_json, username))
        else:
            cursor.execute('''
            INSERT INTO quiz_results
                (username, category_scores, career_matches, profile_summary, ai_summary)
            VALUES (?, ?, ?, ?, ?)
            ''', (username, category_scores_json, career_matches_json,
                  profile_summary_json, ai_summary_json))

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error saving quiz results: {e}")
        return False


def load_quiz_results(username):
    """Load quiz results for a user. Returns scores, matches, summary, ai_summary."""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
        SELECT category_scores, career_matches, profile_summary, ai_summary
        FROM quiz_results
        WHERE username = ?
        ''', (username,))
        result = cursor.fetchone()
        conn.close()

        if result:
            ai_summary = json.loads(result[3]) if result[3] else None
            return (
                json.loads(result[0]),
                json.loads(result[1]),
                json.loads(result[2]),
                ai_summary
            )
        return None, None, None, None
    except Exception as e:
        print(f"Error loading quiz results: {e}")
        return None, None, None, None


def save_learning_path(username, career_title, path_content):
    """Save or update the latest learning path for a user"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        path_json = json.dumps(path_content)
        cursor.execute('''
        INSERT INTO learning_paths (username, career_title, path_content, created_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(username) DO UPDATE SET
            career_title = excluded.career_title,
            path_content = excluded.path_content,
            created_at = CURRENT_TIMESTAMP
        ''', (username, career_title, path_json))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error saving learning path: {e}")
        return False


def load_learning_path(username):
    """Load the latest learning path for a user"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
        SELECT career_title, path_content, created_at
        FROM learning_paths
        WHERE username = ?
        ''', (username,))
        result = cursor.fetchone()
        conn.close()
        if result:
            return {
                'career_title': result[0],
                'path_content': json.loads(result[1]),
                'created_at': result[2]
            }
        return None
    except Exception as e:
        print(f"Error loading learning path: {e}")
        return None


def get_career_brief(slug):
    """Get a cached AI career brief by slug"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            'SELECT title, brief_json FROM career_briefs WHERE slug = ?',
            (slug,)
        )
        result = cursor.fetchone()
        conn.close()
        if result:
            return {'title': result[0], 'brief': json.loads(result[1])}
        return None
    except Exception as e:
        print(f"Error loading career brief: {e}")
        return None


def save_career_brief(slug, title, brief):
    """Cache an AI-generated career brief"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
        INSERT INTO career_briefs (slug, title, brief_json, created_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(slug) DO UPDATE SET
            title = excluded.title,
            brief_json = excluded.brief_json,
            created_at = CURRENT_TIMESTAMP
        ''', (slug, title, json.dumps(brief)))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error saving career brief: {e}")
        return False
