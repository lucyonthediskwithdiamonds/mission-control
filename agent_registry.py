"""
Agent Registry - Tracks spawned OpenClaw sub-agents and their tasks
"""

import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path.home() / "mission-control" / "data.db"

def init_agent_tables():
    """Create agent tracking tables"""
    conn = sqlite3.connect(DB_PATH)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id TEXT UNIQUE,
            name TEXT,
            created_at REAL DEFAULT (strftime('%s', 'now')),
            status TEXT DEFAULT 'running',
            model TEXT,
            description TEXT
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agent_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id TEXT,
            task_id INTEGER,
            task_name TEXT,
            status TEXT DEFAULT 'pending',
            created_at REAL DEFAULT (strftime('%s', 'now')),
            started_at REAL,
            completed_at REAL,
            result TEXT,
            FOREIGN KEY(agent_id) REFERENCES agents(agent_id)
        )
    """)
    
    conn.commit()
    conn.close()

def register_agent(agent_id: str, name: str, model: str, description: str = ""):
    """Register a spawned sub-agent"""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("""
            INSERT OR REPLACE INTO agents (agent_id, name, model, description)
            VALUES (?, ?, ?, ?)
        """, (agent_id, name, model, description))
        conn.commit()
        return True
    except Exception as e:
        print(f"Error registering agent: {e}")
        return False
    finally:
        conn.close()

def assign_task_to_agent(agent_id: str, task_name: str) -> int:
    """Assign a task to an agent, returns task_id"""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO agent_tasks (agent_id, task_name)
            VALUES (?, ?)
        """, (agent_id, task_name))
        conn.commit()
        return cursor.lastrowid
    except Exception as e:
        print(f"Error assigning task: {e}")
        return None
    finally:
        conn.close()

def update_agent_task(agent_task_id: int, status: str, result: str = ""):
    """Update agent task status"""
    conn = sqlite3.connect(DB_PATH)
    try:
        completed_at = None
        if status == 'completed':
            completed_at = datetime.now().timestamp()
        
        conn.execute("""
            UPDATE agent_tasks
            SET status = ?, result = ?, completed_at = ?
            WHERE id = ?
        """, (status, result, completed_at, agent_task_id))
        conn.commit()
        return True
    except Exception as e:
        print(f"Error updating task: {e}")
        return False
    finally:
        conn.close()

def get_agents() -> list:
    """Get all agents"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM agents ORDER BY created_at DESC")
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()

def get_agent_tasks(agent_id: str) -> list:
    """Get tasks for a specific agent"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM agent_tasks
            WHERE agent_id = ?
            ORDER BY created_at DESC
        """, (agent_id,))
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()

def get_agent_status(agent_id: str) -> dict:
    """Get status for an agent"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,))
        agent = cursor.fetchone()
        if not agent:
            return None
        
        cursor.execute("""
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                   SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running
            FROM agent_tasks
            WHERE agent_id = ?
        """, (agent_id,))
        stats = cursor.fetchone()
        
        return {
            **dict(agent),
            'total_tasks': stats['total'] or 0,
            'completed_tasks': stats['completed'] or 0,
            'running_tasks': stats['running'] or 0
        }
    finally:
        conn.close()

# Initialize on import
init_agent_tables()
