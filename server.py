import os
import sqlite3
import json
import subprocess
import re
from datetime import datetime, timedelta
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from agent_registry import get_agents, get_agent_tasks, get_agent_status, register_agent, assign_task_to_agent, update_agent_task
from pydantic import BaseModel
import uvicorn

app = FastAPI()

DATABASE_PATH = Path.home() / "mission-control" / "data.db"
ORCHESTRATOR_LOG = Path.home() / "agents" / "logs" / "orchestrator.log"
GPU_STATUS_SCRIPT = Path.home() / "agents" / "tools" / "gpu_status.sh"
AVATAR_STATE_FILE = Path.home() / ".clawface" / "avatar_state.json"

# Pricing (per 1M tokens)
HAIKU_PRICE_PER_1M = 5.0
SONNET_PRICE_PER_1M = 15.0

# ══════════════════════════════════════════════════════════════════════════════
# DATABASE SETUP
# ══════════════════════════════════════════════════════════════════════════════

def init_db():
    """Initialize SQLite database with WAL mode"""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT,
            status TEXT NOT NULL,
            priority TEXT NOT NULL,
            created_at REAL DEFAULT (strftime('%s', 'now')),
            updated_at REAL DEFAULT (strftime('%s', 'now')),
            tier TEXT,
            cost_usd REAL DEFAULT 0
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tier TEXT,
            model TEXT,
            tokens_in INTEGER,
            tokens_out INTEGER,
            elapsed REAL,
            worker_id TEXT,
            cost_usd REAL,
            task_summary TEXT,
            timestamp REAL DEFAULT (strftime('%s', 'now'))
        )
    """)
    
    conn.commit()
    conn.close()

init_db()

# ══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ══════════════════════════════════════════════════════════════════════════════

class TaskCreate(BaseModel):
    title: str
    description: str = ""
    priority: str = "Medium"

class TaskUpdate(BaseModel):
    status: str
    priority: str = None

class ActivityEntry(BaseModel):
    tier: str
    model: str
    tokens_in: int
    tokens_out: int
    elapsed: float
    cost_usd: float
    task_summary: str

class DispatchRequest(BaseModel):
    task: str

# ══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR DISPATCH
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/dispatch")
async def dispatch_to_orchestrator(req: DispatchRequest):
    """Route a task through the multi-tier orchestrator and return the result."""
    import sys
    orch_path = str(Path.home() / "agents" / "orchestrator")
    if orch_path not in sys.path:
        sys.path.insert(0, orch_path)
    from main import dispatch as orch_dispatch  # lazy import — avoids module-level side effects
    result = await orch_dispatch(req.task)
    return result

# ══════════════════════════════════════════════════════════════════════════════
# STATIC FILES
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def serve_dashboard():
    """Serve the dashboard HTML"""
    html_file = Path.home() / "mission-control" / "index.html"
    if html_file.exists():
        return FileResponse(html_file, media_type="text/html")
    else:
        return {"error": "Dashboard HTML not found"}

# ══════════════════════════════════════════════════════════════════════════════
# TASK API ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/tasks")
async def create_task(task: TaskCreate):
    """Create a new task"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO tasks (title, description, status, priority)
            VALUES (?, ?, ?, ?)
            """,
            (task.title, task.description, "Pending", task.priority)
        )
        conn.commit()
        task_id = cursor.lastrowid
        conn.close()
        return {"id": task_id, "status": "created"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/tasks")
async def get_tasks():
    """Get all tasks"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM tasks ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.patch("/api/tasks/{task_id}")
async def update_task(task_id: int, update: TaskUpdate):
    """Update task status"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE tasks SET status = ?, updated_at = strftime('%s', 'now')
            WHERE id = ?
            """,
            (update.status, task_id)
        )
        if update.priority:
            cursor.execute(
                "UPDATE tasks SET priority = ? WHERE id = ?",
                (update.priority, task_id)
            )
        conn.commit()
        conn.close()
        return {"id": task_id, "status": "updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ══════════════════════════════════════════════════════════════════════════════
# ACTIVITY FEED
# ══════════════════════════════════════════════════════════════════════════════

def parse_orchestrator_log():
    """Parse orchestrator.log for recent activity"""
    activities = []
    if not ORCHESTRATOR_LOG.exists():
        return activities
    
    try:
        with open(ORCHESTRATOR_LOG, 'r') as f:
            lines = f.readlines()
        
        # Look for worker lines that contain token info
        for line in reversed(lines[-200:]):  # Check last 200 lines
            if "Worker" in line and "tokens_in" in line:
                # Example: "2026-02-28 10:37:27,927 INFO Worker 0 | model=claude-haiku-4-5 | tokens_in=14 tokens_out=247 | elapsed=3.0s"
                try:
                    # Extract values using regex
                    worker_match = re.search(r'Worker (\d+)', line)
                    model_match = re.search(r'model=(\S+)', line)
                    tokens_in_match = re.search(r'tokens_in=(\d+)', line)
                    tokens_out_match = re.search(r'tokens_out=(\d+)', line)
                    elapsed_match = re.search(r'elapsed=([\d.]+)s', line)
                    
                    if all([worker_match, model_match, tokens_in_match, tokens_out_match, elapsed_match]):
                        tokens_in = int(tokens_in_match.group(1))
                        tokens_out = int(tokens_out_match.group(1))
                        model = model_match.group(1)
                        elapsed = float(elapsed_match.group(1))
                        
                        # Determine tier and calculate cost
                        if "haiku" in model.lower():
                            tier = "haiku"
                            cost = ((tokens_in + tokens_out) / 1_000_000) * HAIKU_PRICE_PER_1M
                        elif "sonnet" in model.lower():
                            tier = "sonnet"
                            cost = ((tokens_in + tokens_out) / 1_000_000) * SONNET_PRICE_PER_1M
                        elif "qwen" in model.lower() or "local" in model.lower():
                            tier = "local"
                            cost = 0
                        else:
                            tier = "unknown"
                            cost = 0
                        
                        activities.append({
                            "tier": tier,
                            "model": model,
                            "tokens_in": tokens_in,
                            "tokens_out": tokens_out,
                            "elapsed": elapsed,
                            "cost_usd": round(cost, 6),
                            "task_summary": "Task from log",
                            "timestamp": datetime.now().timestamp()
                        })
                except Exception as e:
                    continue
        
        # Sort by timestamp desc (newest first)
        activities.sort(key=lambda x: x['timestamp'], reverse=True)
        return activities[:50]  # Return last 50
    
    except Exception as e:
        return []

@app.post("/api/activity")
async def post_activity(entry: ActivityEntry):
    """POST activity from orchestrator"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO activity (tier, model, tokens_in, tokens_out, elapsed, cost_usd, task_summary)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (entry.tier, entry.model, entry.tokens_in, entry.tokens_out, entry.elapsed, entry.cost_usd, entry.task_summary)
        )
        conn.commit()
        conn.close()
        return {"status": "logged"}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

@app.get("/api/activity")
async def get_activity():
    """Get recent activity feed"""
    activities = parse_orchestrator_log()
    return activities

# ══════════════════════════════════════════════════════════════════════════════
# GPU MONITORING
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/gpu")
async def get_gpu_status():
    """Get current GPU status"""
    try:
        result = subprocess.run(
            [str(GPU_STATUS_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
        else:
            return {"error": "Failed to get GPU status"}
    except Exception as e:
        return {"error": str(e)}

# ══════════════════════════════════════════════════════════════════════════════
# COST TRACKING
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/costs")
async def get_costs():
    """Get cost tracking data"""
    try:
        activities = parse_orchestrator_log()
        
        now = datetime.now()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        
        today_cost = 0
        month_cost = 0
        tokens_in_today = 0
        tokens_out_today = 0
        by_tier = {}
        
        for activity in activities:
            activity_time = datetime.fromtimestamp(activity.get('timestamp', now.timestamp()))
            
            # Today's totals
            if activity_time >= today_start:
                today_cost += activity.get('cost_usd', 0)
                tokens_in_today += activity.get('tokens_in', 0)
                tokens_out_today += activity.get('tokens_out', 0)
            
            # Month's totals
            if activity_time >= month_start:
                month_cost += activity.get('cost_usd', 0)
            
            # By tier
            tier = activity.get('tier', 'unknown')
            if tier not in by_tier:
                by_tier[tier] = 0
            by_tier[tier] += activity.get('cost_usd', 0)
        
        return {
            "today_usd": round(today_cost, 6),
            "month_usd": round(month_cost, 6),
            "by_tier": {k: round(v, 6) for k, v in by_tier.items()},
            "tokens_in_today": tokens_in_today,
            "tokens_out_today": tokens_out_today
        }
    except Exception as e:
        return {"error": str(e)}

# ══════════════════════════════════════════════════════════════════════════════
# AVATAR PANEL
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/avatar")
async def get_avatar_state():
    """Get current avatar state"""
    if not AVATAR_STATE_FILE.exists():
        return {
            "status": "offline",
            "emotion": "neutral",
            "action": "idle",
            "effect": "none",
            "message": "Avatar offline"
        }
    
    try:
        with open(AVATAR_STATE_FILE, 'r') as f:
            state = json.load(f)
        return {
            "status": "online",
            "emotion": state.get("emotion", "neutral"),
            "action": state.get("action", "idle"),
            "effect": state.get("effect", "none"),
            "message": state.get("message", "")
        }
    except Exception as e:
        return {
            "status": "error",
            "emotion": "confused",
            "action": "idle",
            "effect": "none",
            "message": f"Error reading avatar state"
        }

# ══════════════════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "database": DATABASE_PATH.exists()
    }

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# AGENT TRACKING (Per-Agent Task Boards)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/agents")
async def get_all_agents():
    """Get all spawned sub-agents"""
    return get_agents()

@app.get("/api/agents/{agent_id}/tasks")
async def get_agent_tasks_endpoint(agent_id: str):
    """Get tasks for a specific agent"""
    return get_agent_tasks(agent_id)

@app.get("/api/agents/{agent_id}/status")
async def get_agent_status_endpoint(agent_id: str):
    """Get status summary for an agent"""
    status = get_agent_status(agent_id)
    if not status:
        raise HTTPException(status_code=404, detail="Agent not found")
    return status

@app.post("/api/agents")
async def register_new_agent(agent_data: dict):
    """Register a new spawned sub-agent"""
    agent_id = agent_data.get('agent_id')
    name = agent_data.get('name', 'Unknown Agent')
    model = agent_data.get('model', 'unknown')
    description = agent_data.get('description', '')
    
    if register_agent(agent_id, name, model, description):
        return {"status": "registered", "agent_id": agent_id}
    else:
        raise HTTPException(status_code=500, detail="Failed to register agent")

# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🎛️  Mission Control starting on http://127.0.0.1:8889")
    uvicorn.run(app, host="127.0.0.1", port=8889, log_level="info")
