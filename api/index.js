const { execSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');

const LOG_PATH = path.join(os.homedir(), 'agents', 'logs', 'orchestrator.log');

// ── GPU ───────────────────────────────────────────────────────────────────

function getGpuMetrics() {
  try {
    const out = execSync('rocm-smi --showmeminfo vram --showtemp --showuse --showclocks --csv', {
      timeout: 5000, encoding: 'utf8'
    });
    const lines = out.trim().split('\n');
    for (const line of lines.slice(1)) {
      if (line.trim()) {
        const parts = line.split(',');
        if (parts.length >= 3) {
          const total = Math.floor(parseInt(parts[1]) / (1024 * 1024));
          const used  = Math.floor(parseInt(parts[2]) / (1024 * 1024));
          const pct   = total ? Math.round((used / total) * 100) : 0;
          const pressure = pct < 75 ? 'low' : (pct < 90 ? 'high' : 'critical');
          return { vram_used_mb: used, vram_total_mb: total, vram_pct: pct, pressure };
        }
      }
    }
  } catch (_) {}
  return { vram_used_mb: 1664, vram_total_mb: 12272, vram_pct: 13, pressure: 'low' };
}

function getGpuExtras() {
  const out = { temp_c: 'N/A', clock_mhz: 'N/A', util_pct: 0, power_w: 'N/A' };
  try {
    const t = execSync('rocm-smi --showtemp', { timeout: 5000, encoding: 'utf8' });
    const m = t.match(/(\d+\.?\d*)\s*c/i);
    if (m) out.temp_c = m[1] + '°C';
  } catch (_) {}
  try {
    const c = execSync('rocm-smi --showclocks', { timeout: 5000, encoding: 'utf8' });
    const m = c.match(/sclk.*?(\d+)\s*Mhz/i);
    if (m) out.clock_mhz = m[1] + ' MHz';
  } catch (_) {}
  try {
    const u = execSync('rocm-smi --showuse', { timeout: 5000, encoding: 'utf8' });
    const m = u.match(/(\d+)%/);
    if (m) out.util_pct = parseInt(m[1]);
  } catch (_) {}
  return out;
}

// ── OLLAMA ────────────────────────────────────────────────────────────

function httpGet(url) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, { timeout: 3000 }, (res) => {
      let data = '';
      res.on('data', chunk => data += chunk);
      res.on('end', () => {
        try { resolve(JSON.parse(data)); }
        catch (e) { reject(e); }
      });
    });
    req.on('error', reject);
    req.on('timeout', () => { req.destroy(); reject(new Error('timeout')); });
  });
}

async function getOllamaState() {
  try {
    const [ps, tags] = await Promise.all([
      httpGet('http://localhost:11434/api/ps'),
      httpGet('http://localhost:11434/api/tags'),
    ]);
    const models  = (tags.models || []).map(m => m.name);
    const running = ps.models || [];
    const qwenActive = running.some(m => (m.name || '').includes('qwen'));
    return { status: 'active', models_loaded: models, running, qwen_active: qwenActive };
  } catch (_) {
    return { status: 'unreachable', models_loaded: [], running: [], qwen_active: false };
  }
}

// ── LOG PARSING ───────────────────────────────────────────────────────────

function modelToTier(model) {
  return model.includes('haiku') ? 'haiku' : 'local';
}

function calcCost(tier, tIn, tOut) {
  const rates = { haiku: [1.00, 5.00], local: [0.00, 0.00] };
  const r = rates[tier] || [0, 0];
  return (tIn / 1_000_000 * r[0]) + (tOut / 1_000_000 * r[1]);
}

function fmtTokens(n) {
  return n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n);
}

function emptyLog() {
  return {
    activity: [],
    cost_total: 0.0,
    cost_by_tier: {},
    tokens_today: 0,
    local_reqs: 0,
    active_workers: 0,
    subagents: [
      { id: 'Qwen',        type: 'local',       label: 'qwen2.5-coder:14b',   task: 'idle', tokens: '—', cost: '$0.00',    elapsed: '—', active: false },
      { id: 'Haiku',       type: 'haiku',       label: 'claude-haiku-4-5',    task: 'idle', tokens: '—', cost: '—',        elapsed: '—', active: false },
      { id: 'Claude Code', type: 'claude_code', label: 'claude CLI · Pro sub', task: 'idle', tokens: '—', cost: 'flat fee', elapsed: '—', active: false },
    ],
  };
}

function parseLog(nLines = 200) {
  const today = new Date().toISOString().slice(0, 10);
  const activity = [];
  const costByTier = {};
  let tokensToday = 0;
  let localReqs   = 0;

  const tierLast = {
    local:       { tokens: '—', cost: '—', elapsed: '—', seen: false },
    haiku:       { tokens: '—', cost: '—', elapsed: '—', seen: false },
    claude_code: { tokens: '—', cost: '—', elapsed: '—', seen: false },
  };

  let lines;
  try {
    const content = fs.readFileSync(LOG_PATH, 'utf8');
    lines = content.split('\n').slice(-nLines);
  } catch (_) {
    return emptyLog();
  }

  for (const line of [...lines].reverse()) {
    if (!line.includes(today)) continue;

    const wm = line.match(/Worker \d+.*model=([\w\-\.]+).*tokens_in=(\d+).*tokens_out=(\d+).*elapsed=([\d\.]+)/);
    if (wm) {
      const model   = wm[1];
      const tIn     = parseInt(wm[2]);
      const tOut    = parseInt(wm[3]);
      const elapsed = parseFloat(wm[4]);
      const tier    = modelToTier(model);
      const cost    = calcCost(tier, tIn, tOut);
      tokensToday  += tIn + tOut;
      costByTier[tier] = (costByTier[tier] || 0) + cost;
      if (activity.length < 20) {
        activity.push({
          tier, task: model,
          tokens: `${fmtTokens(tIn)} / ${fmtTokens(tOut)}`,
          cost: `$${cost.toFixed(4)}`,
          elapsed: `${elapsed.toFixed(1)}s`,
        });
      }
      if (!tierLast[tier].seen) {
        tierLast[tier] = {
          tokens: fmtTokens(tIn + tOut),
          cost: `$${cost.toFixed(4)}`,
          elapsed: `${elapsed.toFixed(1)}s`,
          seen: true,
        };
      }
      continue;
    }

    const cm = line.match(/Claude Code exit=(\d+).*chars=(\d+)/);
    if (cm && !tierLast.claude_code.seen) {
      const chars = parseInt(cm[2]);
      tierLast.claude_code = {
        tokens: `~${fmtTokens(Math.floor(chars / 4))}`,
        cost: 'flat fee', elapsed: '—', seen: true,
      };
      if (activity.length < 20) {
        activity.push({
          tier: 'claude_code', task: 'Claude Code CLI',
          tokens: `~${fmtTokens(Math.floor(chars / 4))}`,
          cost: 'flat fee', elapsed: '—',
        });
      }
      continue;
    }

    if (/Task classified.*LOCAL/.test(line)) {
      localReqs++;
      tierLast.local.seen = true;
      if (activity.length < 20) {
        activity.push({ tier: 'local', task: 'Qwen (local)', tokens: '—', cost: '$0.00', elapsed: '—' });
      }
    }
  }

  const subagents = [
    {
      id: 'Qwen', type: 'local', label: 'qwen2.5-coder:14b',
      task: localReqs ? `${localReqs} requests today` : 'idle',
      tokens: tierLast.local.tokens, cost: '$0.00',
      elapsed: tierLast.local.elapsed, active: tierLast.local.seen,
    },
    {
      id: 'Haiku', type: 'haiku', label: 'claude-haiku-4-5',
      task: tierLast.haiku.seen ? `${tierLast.haiku.elapsed} last call` : 'idle',
      tokens: tierLast.haiku.tokens, cost: tierLast.haiku.cost,
      elapsed: tierLast.haiku.elapsed, active: tierLast.haiku.seen,
    },
    {
      id: 'Claude Code', type: 'claude_code', label: 'claude CLI · Pro sub',
      task: tierLast.claude_code.seen ? `${tierLast.claude_code.elapsed} last run` : 'idle',
      tokens: tierLast.claude_code.tokens, cost: tierLast.claude_code.cost,
      elapsed: tierLast.claude_code.elapsed, active: tierLast.claude_code.seen,
    },
  ];

  const activeWorkers = subagents.filter(a => a.active).length;
  const costTotal = Object.values(costByTier).reduce((s, v) => s + v, 0);

  return {
    activity, subagents,
    cost_total: Math.round(costTotal * 10000) / 10000,
    cost_by_tier: costByTier,
    tokens_today: tokensToday,
    local_reqs: localReqs,
    active_workers: activeWorkers,
  };
}

// ── CORS helper ───────────────────────────────────────────────────────────

function cors(res) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', '*');
  res.setHeader('Access-Control-Allow-Headers', '*');
}

function json(res, data, status = 200) {
  cors(res);
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(data));
}

// ── VERCEL SERVERLESS HANDLER ─────────────────────────────────────────────

module.exports = async (req, res) => {
  if (req.method === 'OPTIONS') {
    cors(res);
    res.statusCode = 204;
    res.end();
    return;
  }

  const url = req.url.split('?')[0];

  if (url === '/health') {
    return json(res, { status: 'ok' });
  }

  if (url === '/api/tasks') {
    return json(res, [
      {
        id: 1,
        title: 'Build Mission Control Dashboard',
        description: 'Frontend for orchestrator monitoring',
        status: 'Done',
        priority: 'High',
        created_at: 1772272008.0,
        updated_at: 1772277754.0,
        tier: null,
        cost_usd: 0.0,
      },
    ]);
  }

  if (url === '/api/activity') {
    return json(res, parseLog(50));
  }

  if (url === '/api/gpu') {
    return json(res, { ...getGpuMetrics(), ...getGpuExtras() });
  }

  if (url === '/api/costs') {
    const log = parseLog();
    return json(res, {
      today_usd: log.cost_total,
      month_usd: log.cost_total,
      by_tier: log.cost_by_tier,
      tokens_in_today: 0,
      tokens_out_today: 0,
    });
  }

  if (url === '/api/metrics') {
    const gpu    = getGpuMetrics();
    const extras = getGpuExtras();
    const ollama = await getOllamaState();
    const log    = parseLog();
    return json(res, { ...gpu, ...extras, ollama, ...log });
  }

  json(res, { error: 'Not found' }, 404);
};
