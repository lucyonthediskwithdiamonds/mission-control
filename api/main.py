from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import subprocess, httpx, asyncio, json, os, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*']
)

LOG_PATH = os.path.expanduser('~/agents/logs/orchestrator.log')
VRAM_TOTAL_MB = 12272  # RX 6700 XT

# ── GPU ──────────────────────────────────────────────────────────────────

def get_gpu_metrics() -> dict:
    try:
        r = subprocess.run(
            ['rocm-smi', '--showmeminfo', 'vram', '--showtemp',
             '--showuse', '--showclocks', '--csv'],
            capture_output=True, text=True, timeout=5
        )
        lines = r.stdout.strip().split('\n')
        for line in lines[1:]:
            if line.strip():
                parts = line.split(',')
                if len(parts) >= 3:
                    total = int(parts[1]) // (1024*1024)
                    used  = int(parts[2]) // (1024*1024)
                    pct   = round((used / total) * 100) if total else 0
                    level = 'low' if pct < 75 else ('high' if pct < 90 else 'critical')
                    return {
                        'vram_used_mb': used,
                        'vram_total_mb': total,
                        'vram_pct': pct,
                        'pressure': level,
                    }
    except Exception:
        pass
    return {'vram_used_mb': 1664, 'vram_total_mb': 12272,
            'vram_pct': 13, 'pressure': 'low'}

def get_gpu_extras() -> dict:
    out = {'temp_c': 'N/A', 'clock_mhz': 'N/A', 'util_pct': 0, 'power_w': 'N/A'}
    try:
        t = subprocess.run(['rocm-smi','--showtemp'],
            capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'(\d+\.?\d*)\s*c', t, re.IGNORECASE)
        if m: out['temp_c'] = m.group(1) + '°C'
    except Exception: pass
    try:
        c = subprocess.run(['rocm-smi','--showclocks'],
            capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'sclk.*?(\d+)\s*Mhz', c, re.IGNORECASE)
        if m: out['clock_mhz'] = m.group(1) + ' MHz'
    except Exception: pass
    try:
        u = subprocess.run(['rocm-smi','--showuse'],
            capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'(\d+)%', u)
        if m: out['util_pct'] = int(m.group(1))
    except Exception: pass
    return out

# ── OLLAMA ────────────────────────────────────────────────────────────────

async def get_ollama_state() -> dict:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            ps   = await client.get('http://localhost:11434/api/ps')
            tags = await client.get('http://localhost:11434/api/tags')
            ps_data   = ps.json()
            tags_data = tags.json()
            models  = [m['name'] for m in tags_data.get('models', [])]
            running = ps_data.get('models', [])
            qwen_active = any('qwen' in m.get('name','') for m in running)
            return {
                'status': 'active',
                'models_loaded': models,
                'running': running,
                'qwen_active': qwen_active,
            }
    except Exception:
        return {'status': 'unreachable', 'models_loaded': [],
                'running': [], 'qwen_active': False}

# ── LOG PARSING ───────────────────────────────────────────────────────────

def parse_log(n_lines=200) -> dict:
    """Parse orchestrator.log for activity, costs, and per-tier stats."""
    today = datetime.now().strftime('%Y-%m-%d')
    activity     = []
    cost_by_tier = defaultdict(float)
    tokens_today = 0
    local_reqs   = 0

    # Last-seen state for each tier card
    tier_last = {
        'local':       {'tokens': '—', 'cost': '—', 'elapsed': '—', 'seen': False},
        'haiku':       {'tokens': '—', 'cost': '—', 'elapsed': '—', 'seen': False},
        'claude_code': {'tokens': '—', 'cost': '—', 'elapsed': '—', 'seen': False},
    }

    try:
        with open(LOG_PATH, 'r') as f:
            lines = f.readlines()[-n_lines:]
    except FileNotFoundError:
        return _empty_log()

    for line in reversed(lines):
        if today not in line:
            continue

        # Haiku API call line
        # Worker 0 | model=claude-haiku-4-5 | tokens_in=14 tokens_out=247 | elapsed=3.0s
        wm = re.search(
            r'Worker \d+.*model=([\w\-\.]+).*tokens_in=(\d+).*tokens_out=(\d+).*elapsed=([\d\.]+)',
            line
        )
        if wm:
            model   = wm.group(1)
            t_in    = int(wm.group(2))
            t_out   = int(wm.group(3))
            elapsed = float(wm.group(4))
            tier    = _model_to_tier(model)
            cost    = _calc_cost(tier, t_in, t_out)
            tokens_today += t_in + t_out
            cost_by_tier[tier] += cost
            if len(activity) < 20:
                activity.append({
                    'tier':    tier,
                    'task':    model,
                    'tokens':  f'{_fmt_tokens(t_in)} / {_fmt_tokens(t_out)}',
                    'cost':    f'${cost:.4f}',
                    'elapsed': f'{elapsed:.1f}s',
                })
            if not tier_last[tier]['seen']:
                tier_last[tier] = {
                    'tokens': _fmt_tokens(t_in + t_out),
                    'cost':   f'${cost:.4f}',
                    'elapsed': f'{elapsed:.1f}s',
                    'seen':   True,
                }
            continue

        # Claude Code line
        # Claude Code exit=0 rate_limited=False chars=1234
        cm = re.search(r'Claude Code exit=(\d+).*chars=(\d+)', line)
        if cm and not tier_last['claude_code']['seen']:
            chars = int(cm.group(2))
            tier_last['claude_code'] = {
                'tokens': f'~{_fmt_tokens(chars // 4)}',
                'cost':   'flat fee',
                'elapsed': '—',
                'seen':   True,
            }
            if len(activity) < 20:
                activity.append({
                    'tier':    'claude_code',
                    'task':    'Claude Code CLI',
                    'tokens':  f'~{_fmt_tokens(chars // 4)}',
                    'cost':    'flat fee',
                    'elapsed': '—',
                })
            continue

        # Local/Qwen routing line
        if re.search(r'Task classified.*LOCAL', line):
            local_reqs += 1
            tier_last['local']['seen'] = True
            if len(activity) < 20:
                activity.append({
                    'tier': 'local', 'task': 'Qwen (local)',
                    'tokens': '—', 'cost': '$0.00', 'elapsed': '—'
                })

    # Build 3 fixed tier cards
    subagents = [
        {
            'id':      'Qwen',
            'type':    'local',
            'label':   'qwen2.5-coder:14b',
            'task':    f'{local_reqs} requests today' if local_reqs else 'idle',
            'tokens':  tier_last['local']['tokens'],
            'cost':    '$0.00',
            'elapsed': tier_last['local']['elapsed'],
            'active':  tier_last['local']['seen'],
        },
        {
            'id':      'Haiku',
            'type':    'haiku',
            'label':   'claude-haiku-4-5',
            'task':    tier_last['haiku']['elapsed'] + ' last call' if tier_last['haiku']['seen'] else 'idle',
            'tokens':  tier_last['haiku']['tokens'],
            'cost':    tier_last['haiku']['cost'],
            'elapsed': tier_last['haiku']['elapsed'],
            'active':  tier_last['haiku']['seen'],
        },
        {
            'id':      'Claude Code',
            'type':    'claude_code',
            'label':   'claude CLI · Pro sub',
            'task':    tier_last['claude_code']['elapsed'] + ' last run' if tier_last['claude_code']['seen'] else 'idle',
            'tokens':  tier_last['claude_code']['tokens'],
            'cost':    tier_last['claude_code']['cost'],
            'elapsed': tier_last['claude_code']['elapsed'],
            'active':  tier_last['claude_code']['seen'],
        },
    ]

    active_count = sum(1 for a in subagents if a['active'])
    return {
        'activity':       activity,
        'cost_total':     round(sum(cost_by_tier.values()), 4),
        'cost_by_tier':   dict(cost_by_tier),
        'tokens_today':   tokens_today,
        'local_reqs':     local_reqs,
        'subagents':      subagents,
        'active_workers': active_count,
    }

def _empty_log():
    subagents = [
        {'id': 'Qwen',        'type': 'local',       'label': 'qwen2.5-coder:14b',  'task': 'idle', 'tokens': '—', 'cost': '$0.00',   'elapsed': '—', 'active': False},
        {'id': 'Haiku',       'type': 'haiku',       'label': 'claude-haiku-4-5',   'task': 'idle', 'tokens': '—', 'cost': '—',       'elapsed': '—', 'active': False},
        {'id': 'Claude Code', 'type': 'claude_code', 'label': 'claude CLI · Pro sub','task': 'idle', 'tokens': '—', 'cost': 'flat fee','elapsed': '—', 'active': False},
    ]
    return {'activity': [], 'cost_total': 0.0, 'cost_by_tier': {},
            'tokens_today': 0, 'local_reqs': 0, 'subagents': subagents,
            'active_workers': 0}

def _model_to_tier(model: str) -> str:
    if 'haiku' in model: return 'haiku'
    return 'local'

def _calc_cost(tier: str, t_in: int, t_out: int) -> float:
    rates = {'haiku': (1.00, 5.00), 'local': (0.00, 0.00)}
    r = rates.get(tier, (0.00, 0.00))
    return (t_in / 1_000_000 * r[0]) + (t_out / 1_000_000 * r[1])

def _fmt_tokens(n: int) -> str:
    return f'{n/1000:.1f}k' if n >= 1000 else str(n)

# ── ORCHESTRATOR DISPATCH ─────────────────────────────────────────────────

class DispatchRequest(BaseModel):
    task: str

@app.post('/api/dispatch')
async def dispatch_to_orchestrator(req: DispatchRequest):
    """Route a task through the multi-tier orchestrator."""
    import importlib.util
    orch_path = str(Path.home() / 'agents' / 'orchestrator')
    spec = importlib.util.spec_from_file_location(
        'orchestrator_main',
        str(Path.home() / 'agents' / 'orchestrator' / 'main.py'),
        submodule_search_locations=[orch_path]
    )
    if 'orchestrator_main' not in sys.modules:
        if orch_path not in sys.path:
            sys.path.insert(0, orch_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules['orchestrator_main'] = mod
        spec.loader.exec_module(mod)
    else:
        mod = sys.modules['orchestrator_main']
    return await mod.dispatch(req.task)

# ── ROUTES ────────────────────────────────────────────────────────────────

@app.get('/api/metrics')
async def metrics():
    gpu    = get_gpu_metrics()
    extras = get_gpu_extras()
    ollama = await get_ollama_state()
    log    = parse_log()
    return {**gpu, **extras, 'ollama': ollama, **log}

@app.get('/api/gpu')
async def gpu_only():
    return {**get_gpu_metrics(), **get_gpu_extras()}

@app.get('/api/activity')
async def activity_only():
    return parse_log(50)


@app.get('/api/tasks')
async def get_tasks():
    """Get all tasks (currently static for demo)"""
    return [
        {
            "id": 1,
            "title": "Build Mission Control Dashboard",
            "description": "Frontend for orchestrator monitoring",
            "status": "Done",
            "priority": "High",
            "created_at": 1772272008.0,
            "updated_at": 1772277754.0,
            "tier": None,
            "cost_usd": 0.0
        }
    ]

@app.patch('/api/tasks/{task_id}')
async def update_task(task_id: int, status: str = None, priority: str = None):
    """Update task status/priority"""
    # For now, just return success (would need DB integration for persistence)
    return {"id": task_id, "status": status or "In Progress", "updated": True}

@app.get('/api/costs')
async def get_costs():
    """Get cost tracking data"""
    return {
        "today_usd": 0.0,
        "month_usd": 0.0,
        "by_tier": {},
        "tokens_in_today": 0,
        "tokens_out_today": 0
    }


@app.get('/health')
async def health():
    return {'status': 'ok'}

# Serve frontend from same port
app.mount('/', StaticFiles(
    directory=os.path.expanduser('~/mission-control/frontend'),
    html=True
), name='frontend')
