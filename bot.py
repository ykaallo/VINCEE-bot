import os, re, json, time, base64, hashlib, asyncio, threading, requests
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, HTTPServer
from requests.adapters import HTTPAdapter

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.set_default_executor(ThreadPoolExecutor(max_workers=32))

from telethon import TelegramClient, events, functions
from telethon.sessions import StringSession
from telethon.tl.types import ChannelParticipantsAdmins
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
SESSION = os.environ["SESSION_STRING"].strip().strip('"').strip("'")
print("SESSION length:", len(SESSION), "starts:", SESSION[:1], flush=True)
SESSION_2 = os.environ.get("SESSION_STRING_2", "").strip().strip('"').strip("'")
GEMINI_KEY = os.environ["GEMINI_API_KEY"].strip()
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
MODEL2 = os.environ.get("GEMINI_MODEL_2", "gemini-3.1-flash-lite").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
SYSTEM = os.environ.get("SYSTEM_PROMPT", "Answer briefly. If unsure, give your best guess.")
TZ = ZoneInfo(os.environ.get("TIMEZONE", "Africa/Addis_Ababa"))
EXN_KEY = os.environ.get("EXN_API_KEY", "").strip()
EXN_PRIV = os.environ.get("EXN_PRIVATE_KEY", "").strip()
EXN_ACC = os.environ.get("EXN_ACCOUNT_ID", "").strip()
EXN_HOST = os.environ.get("EXN_HOST", "https://api.exness.com").strip()
HEDGE = float(os.environ.get("HEDGE_SECONDS", "0"))
GEM_TIMEOUT = float(os.environ.get("GEMINI_TIMEOUT", "15"))
SEARCH_USERBOT = os.environ.get("SEARCH_USERBOT", "0").strip() == "1"
PLAN_AI = os.environ.get("PLAN_AI", "0").strip() == "1"
WHY_WAIT = float(os.environ.get("WHY_WAIT", "2.5"))
TABLE_EVERY = int(os.environ.get("TABLE_EVERY", "30"))
TABLE_MAX_AGE = int(os.environ.get("TABLE_MAX_AGE", "180"))
CACHE_TTL = 45
LAST_ERR = {"gemini": "", "groq": ""}
THINK_BAD = set()
EXTRACT = ("Extract any trading, price, or math question from this image. "
           "Output ONLY the exact question text. If there is no question, output exactly: NO_QUESTION.")

S = requests.Session()
S.mount("https://", HTTPAdapter(pool_connections=20, pool_maxsize=32))
POOL = ThreadPoolExecutor(max_workers=16)

PLAN_SYSTEM = (
    "You convert a trading question into JSON. Today is {date} ({weekday}), Ethiopia time. "
    "Weeks run Monday to Friday. On Saturday or Sunday, 'this week' means the Monday-Friday that "
    "just ended, and 'last week' means the one before it. "
    "If the question asks about the price, high, low, open, close, range or pip move of a market "
    "instrument over some period, reply ONLY with JSON like: "
    '{"price":true,"instrument":"<exact name from the list>","from":"YYYY-MM-DD","to":"YYYY-MM-DD",'
    '"metric":"low|high|open|close|range|move","pip_size":<number or null>}. '
    "'to' is the last day included. Pip size: gold XAUUSD 0.1, JPY pairs 0.01, other forex pairs "
    "0.0001, otherwise null. If the question is not about market prices, reply ONLY {\"price\":false}. "
    "Instruments: {list}"
)

def norm(s):
    s = s.strip().lower()
    for p in ("https://", "http://"):
        if s.startswith(p):
            s = s[len(p):]
    for p in ("t.me/", "telegram.me/"):
        if s.startswith(p):
            s = s[len(p):]
    return s.lstrip("@").strip("/").strip()

_env_watch = [norm(x) for x in os.environ.get("ALLOWED_CHATS", "").split(",") if x.strip()]
_env_target = norm(os.environ.get("TARGET_CHAT", ""))

# ---------------- AI: Gemini, backup Gemini, Groq (raced, fastest wins) ----------------

def race(fns, hedge):
    pending = set()
    nxt = 0
    while True:
        if nxt < len(fns) and not pending:
            pending.add(POOL.submit(fns[nxt]))
            nxt += 1
        if not pending:
            return None
        done, pending = wait(pending, timeout=(hedge if nxt < len(fns) else None),
                             return_when=FIRST_COMPLETED)
        for f in done:
            try:
                r = f.result()
            except Exception:
                r = None
            if r:
                return r
        if not done and nxt < len(fns):
            pending.add(POOL.submit(fns[nxt]))
            nxt += 1

def gem(model, system, history, text, img, temp, search, tokens):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history]
    parts = [{"text": text}]
    if img and img[0]:
        parts.append({"inline_data": {"mime_type": img[1], "data": base64.b64encode(img[0]).decode()}})
    contents.append({"role": "user", "parts": parts})
    gc = {"temperature": temp, "maxOutputTokens": tokens}
    if model not in THINK_BAD:
        gc["thinkingConfig"] = {"thinkingBudget": 0}
    body = {"system_instruction": {"parts": [{"text": system}]},
            "contents": contents, "generationConfig": gc}
    if search:
        body["tools"] = [{"google_search": {}}]
    h = {"x-goog-api-key": GEMINI_KEY}
    r = None
    for _ in range(3):
        try:
            r = S.post(url, headers=h, json=body, timeout=GEM_TIMEOUT)
        except Exception as e:
            LAST_ERR["gemini"] = "exception: " + str(e)[:150]
            return None
        if r.status_code == 200:
            break
        LAST_ERR["gemini"] = f"{model} {r.status_code}: {r.text[:150]}"
        if r.status_code == 400:
            if "thinkingConfig" in gc:
                THINK_BAD.add(model)
                gc.pop("thinkingConfig")
                continue
            if "tools" in body:
                body.pop("tools")
                continue
        return None
    else:
        return None
    try:
        cand = r.json()["candidates"][0]
        ps = (cand.get("content") or {}).get("parts") or []
        txt = "".join(p.get("text", "") for p in ps if not p.get("thought")).strip()
        if not txt:
            LAST_ERR["gemini"] = f"{model} empty answer"
            return None
        links = []
        for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks") or []:
            w = ch.get("web") or {}
            u = w.get("uri")
            if u and u not in [x[1] for x in links]:
                links.append((w.get("title") or "source", u))
        return txt, links[:3]
    except Exception as e:
        LAST_ERR["gemini"] = "parse: " + str(e)[:150]
        return None

def groq(system, history, text, img, temp):
    if not GROQ_KEY:
        LAST_ERR["groq"] = "no GROQ_API_KEY set"
        return None
    msgs = [{"role": "system", "content": system}]
    for h in history:
        msgs.append({"role": "assistant" if h["role"] == "model" else "user", "content": h["text"]})
    if img and img[0]:
        data_url = f"data:{img[1]};base64,{base64.b64encode(img[0]).decode()}"
        content = [{"type": "text", "text": text},
                   {"type": "image_url", "image_url": {"url": data_url}}]
    else:
        content = text
    msgs.append({"role": "user", "content": content})
    body = {"model": GROQ_MODEL, "messages": msgs, "temperature": temp,
            "max_completion_tokens": 600}
    if "groq" not in THINK_BAD:
        body["reasoning_effort"] = "none"
    r = None
    for _ in range(2):
        try:
            r = S.post("https://api.groq.com/openai/v1/chat/completions",
                       headers={"Authorization": "Bearer " + GROQ_KEY},
                       json=body, timeout=GEM_TIMEOUT)
        except Exception as e:
            LAST_ERR["groq"] = "exception: " + str(e)[:150]
            return None
        if r.status_code == 200:
            break
        LAST_ERR["groq"] = f"{r.status_code}: {r.text[:150]}"
        if r.status_code == 400 and "reasoning_effort" in body:
            THINK_BAD.add("groq")
            body.pop("reasoning_effort")
            continue
        return None
    else:
        return None
    try:
        out = r.json()["choices"][0]["message"]["content"]
        out = re.sub(r"<think>.*?</think>", "", out or "", flags=re.S).strip()
        if not out:
            LAST_ERR["groq"] = "empty answer"
            return None
        return out, []
    except Exception as e:
        LAST_ERR["groq"] = "parse: " + str(e)[:150]
        return None

def ai_full(system, history, text, img=None, temp=0, search=True, tokens=800):
    fns = [
        lambda: gem(MODEL, system, history, text, img, temp, search, tokens),
        lambda: gem(MODEL2, system, history, text, img, temp, False, tokens),
        lambda: groq(system, history, text, img, temp),
    ]
    r = race(fns, HEDGE)
    return r if r else (None, [])

def ai(system, history, text, img=None, temp=0, search=True, tokens=800):
    return ai_full(system, history, text, img, temp, search, tokens)[0]

def ai_test():
    sysm = "Reply with the single word OK."
    lines = [f"Gemini: {MODEL} | backup: {MODEL2}",
             f"Groq: key {'set' if GROQ_KEY else 'MISSING'}, model {GROQ_MODEL}",
             f"Hedge: {HEDGE}s"]
    tests = (("Gemini", "gemini", lambda: gem(MODEL, sysm, [], "ping", None, 0, False, 200)),
             ("Gemini backup", "gemini", lambda: gem(MODEL2, sysm, [], "ping", None, 0, False, 200)),
             ("Groq", "groq", lambda: groq(sysm, [], "ping", None, 0)))
    for label, key, fn in tests:
        t0 = time.time()
        r = fn()
        ms = int((time.time() - t0) * 1000)
        lines.append(f"{label}: OK {ms} ms" if r else f"{label} FAIL: {LAST_ERR[key]}")
    return "\n".join(lines)

async def get_image(event):
    try:
        if event.photo:
            return await event.download_media(bytes), "image/jpeg"
        d = event.document
        if d and (d.mime_type or "").startswith("image/") and d.size < 15000000:
            return await event.download_media(bytes), d.mime_type
    except Exception:
        pass
    return None, None

# ---------------- Exness API (read-only prices) ----------------

def b64u(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")

_priv = None
def load_priv():
    global _priv
    if _priv:
        return _priv
    s = EXN_PRIV.replace("\\n", "\n")
    if "BEGIN" in s:
        _priv = serialization.load_pem_private_key(s.encode(), password=None)
    else:
        h = "".join(s.split())
        try:
            raw = bytes.fromhex(h)
        except ValueError:
            raw = base64.urlsafe_b64decode(h + "=" * (-len(h) % 4))
        _priv = Ed25519PrivateKey.from_private_bytes(raw[:32])
    return _priv

def exn_get(host, path):
    ts = int(time.time() * 1000)
    payload = {"api_key": EXN_KEY, "idempotency_key": "", "timestamp": ts,
               "sign_version": 1, "method": "GET", "path": path,
               "body_hash": b64u(hashlib.sha256(b"").digest())}
    pb = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"EXN-API-KEY": EXN_KEY, "EXN-IDEMPOTENCY-KEY": "",
               "EXN-TIMESTAMP": str(ts), "EXN-SIGN-VERSION": "1",
               "EXN-DATA": b64u(pb), "EXN-SIGN": b64u(load_priv().sign(pb))}
    return S.get(host.rstrip("/") + path, headers=headers, timeout=15)

def find_host(o):
    if isinstance(o, str):
        if o.startswith("http"):
            return o
        if re.match(r"^[\w.-]+\.exness[\w.-]*\.[a-z]+(:\d+)?$", o):
            return "https://" + o
    elif isinstance(o, dict):
        for v in o.values():
            r = find_host(v)
            if r:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find_host(v)
            if r:
                return r
    return None

_gateway = None
_gateway_at = 0
def get_gateway(force=False):
    global _gateway, _gateway_at
    if not force and _gateway and time.time() - _gateway_at < 3600:
        return _gateway
    try:
        r = exn_get(EXN_HOST, f"/v1/trading/access-point?account_id={EXN_ACC}")
        if r.status_code == 200:
            _gateway = find_host(r.json())
            _gateway_at = time.time()
    except Exception as e:
        print("gateway error:", e)
    return _gateway or EXN_HOST

def names_from(o, out=None):
    out = [] if out is None else out
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, list):
        for v in o:
            names_from(v, out)
    elif isinstance(o, dict):
        for k in ("instrument", "name", "symbol", "instruments", "items", "data"):
            if k in o:
                names_from(o[k], out)
    return out

_instr = None
_instr_at = 0
def get_instruments(force=False):
    global _instr, _instr_at
    if not force and _instr and time.time() - _instr_at < 3600:
        return _instr
    r = exn_get(get_gateway(), f"/v1/configuration/accounts/{EXN_ACC}/instruments")
    if r.status_code != 200:
        raise RuntimeError(f"instruments {r.status_code}: {r.text[:200]}")
    _instr = sorted(set(n for n in names_from(r.json()) if 0 < len(n) < 20))
    _instr_at = time.time()
    return _instr

def get_candles(instrument, d_from, d_to_excl):
    q = urlencode({"instrument": instrument, "timeframe": "D1",
                   "from": d_from + "T00:00:00Z", "to": d_to_excl + "T00:00:00Z",
                   "price_type": "bid"})
    r = exn_get(get_gateway(), f"/v1/market-data/accounts/{EXN_ACC}/candles?{q}")
    if r.status_code != 200:
        raise RuntimeError(f"candles {r.status_code}: {r.text[:200]}")
    return r.json()

def _ts(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return 0.0

def cdate(t):
    v = _ts(t)
    if v > 1e11:
        v /= 1000.0
    return datetime.fromtimestamp(v, timezone.utc).date()

def parse_candles(data):
    arr = None
    if isinstance(data, list):
        arr = data
    elif isinstance(data, dict):
        for k in ("candles", "data", "items", "result"):
            if isinstance(data.get(k), list):
                arr = data[k]
                break
        if arr is None:
            for v in data.values():
                if isinstance(v, list):
                    arr = v
                    break
    out = []
    for c in arr or []:
        if not isinstance(c, dict):
            continue
        src = c
        if "high" not in c and "h" not in c:
            for k in ("bid", "mid", "ask"):
                if isinstance(c.get(k), dict):
                    src = c[k]
                    break
        def g(*ks):
            for k in ks:
                if src.get(k) is not None:
                    return float(src[k])
            return None
        h, l, o, cl = g("high", "h"), g("low", "l"), g("open", "o"), g("close", "c")
        t = c.get("time") or c.get("timestamp") or c.get("t") or ""
        if None not in (h, l, o, cl):
            out.append((t, o, h, l, cl))
    return sorted(out, key=lambda x: _ts(x[0]))

_cc = {}
def cached_candles(inst, d1, end_excl, force=False):
    key = (inst, d1, end_excl)
    e = _cc.get(key)
    if not force and e and time.time() - e[0] < CACHE_TTL:
        return e[1]
    c = parse_candles(get_candles(inst, d1, end_excl))
    _cc[key] = (time.time(), c)
    return c

def fmt(x):
    return f"{x:.5f}".rstrip("0").rstrip(".")

def kn(s):
    return s.replace("/", "").replace(" ", "").upper()

VALID_METRICS = {"low", "high", "open", "close", "range", "move"}

METRIC_WORDS = [
    (re.compile(r"\b(low|lowest|bottom)\b", re.I), "low"),
    (re.compile(r"\b(high|highest|top)\b", re.I), "high"),
    (re.compile(r"\b(open|opened|opening)\b", re.I), "open"),
    (re.compile(r"\b(close|closed|closing)\b", re.I), "close"),
    (re.compile(r"\b(range|span)\b", re.I), "range"),
    (re.compile(r"\b(move|moved|movement|change|changed|drop|dropped|pip|pips)\b", re.I), "move"),
]

PIP_SIZES = {"XAUUSD": 0.1, "XAGUSD": 0.001}
ALIASES = {
    "US TECH 100": "USTEC", "US100": "USTEC", "NAS100": "USTEC", "US TECH": "USTEC",
    "US500": "SPX500", "GOLD": "XAUUSD", "SILVER": "XAGUSD",
}
PAIR_RE = re.compile(
    r"\b(US\s*Tech\s*100|US\s*100|USTEC|NAS100|US30|SPX500|GOLD|SILVER|XAUUSD|XAGUSD|"
    r"BTCUSD|ETHUSD|[A-Z]{3,5}USD|[A-Z]{6})\b", re.I)
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def resolve_name(cand, names):
    c = kn(ALIASES.get(cand.upper(), cand))
    for n in names:
        if kn(n) == c:
            return n
    for n in names:
        if kn(n).startswith(c):
            return n
    return None

def resolve_any(cands, names):
    for c in cands:
        for n in names:
            if kn(n) == kn(c):
                return n
    for c in cands:
        r = resolve_name(c, names)
        if r:
            return r
    return None

def date_range(low, now):
    if "last week" in low or "this week" in low:
        monday = now - timedelta(days=now.weekday())
        if "last week" in low:
            monday -= timedelta(days=7)
        friday = monday + timedelta(days=4)
        d2 = friday if ("last week" in low or now.weekday() >= 5) else now
        return monday, d2
    if "yesterday" in low:
        d = now - timedelta(days=1)
        return d, d
    if "today" in low:
        return now, now
    for i, dn in enumerate(DAYS):
        if dn in low:
            back = (now.weekday() - i) % 7 or 7
            d = now - timedelta(days=back)
            return d, d
    return None

def quick_plan(text, names):
    if "?" not in text:
        return None
    metric = None
    for rx, name in METRIC_WORDS:
        if rx.search(text):
            metric = name
            break
    if not metric:
        return None
    inst = None
    for m in PAIR_RE.finditer(text.upper()):
        inst = resolve_name(m.group(1), names)
        if inst:
            break
    if not inst:
        return None
    rng = date_range(text.lower(), datetime.now(TZ))
    if not rng:
        return None
    d1, d2 = rng
    pip = PIP_SIZES.get(inst)
    if not pip and inst.endswith("JPY"):
        pip = 0.01
    elif not pip and len(inst) >= 6 and inst[:6].isalpha():
        pip = 0.0001
    return {"price": True, "instrument": inst,
            "from": d1.strftime("%Y-%m-%d"), "to": d2.strftime("%Y-%m-%d"),
            "metric": metric, "pip_size": pip}

def exness_answer(question):
    if not (EXN_KEY and EXN_PRIV and EXN_ACC):
        return None
    try:
        names = get_instruments()
    except Exception as e:
        print("instruments error:", e)
        names = []
    plan = None
    try:
        plan = quick_plan(question, names)
    except Exception:
        plan = None
    if plan is None and not PLAN_AI:
        return None
    if plan is None:
        now = datetime.now(TZ)
        sysmsg = (PLAN_SYSTEM.replace("{date}", now.strftime("%Y-%m-%d"))
                  .replace("{weekday}", now.strftime("%A"))
                  .replace("{list}", ", ".join(names[:400]) or "unknown"))
        out = ai(sysmsg, [], question, None, 0, False, 300)
        m = re.search(r"\{.*\}", out or "", re.S)
        if not m:
            return None
        try:
            plan = json.loads(m.group(0))
        except Exception:
            return None
    if not plan.get("price"):
        return None
    inst = plan.get("instrument")
    if inst not in names:
        return None
    if plan.get("metric") not in VALID_METRICS:
        return None
    try:
        d1 = datetime.strptime(plan["from"], "%Y-%m-%d")
        d2 = datetime.strptime(plan["to"], "%Y-%m-%d")
    except (KeyError, ValueError):
        return None
    if d1 > d2 or (d2 - d1).days > 366:
        return None
    end_excl = (d2 + timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        c = cached_candles(inst, d1.strftime("%Y-%m-%d"), end_excl)
    except Exception as e:
        print("candles error:", e)
        return None
    if not c:
        return None
    hi, lo = max(x[2] for x in c), min(x[3] for x in c)
    o, cl = c[0][1], c[-1][4]
    pip = plan.get("pip_size")
    metric = plan["metric"]
    if metric == "low":
        return fmt(lo)
    if metric == "high":
        return fmt(hi)
    if metric == "open":
        return fmt(o)
    if metric == "close":
        return fmt(cl)
    if metric == "range":
        return str(round((hi - lo) / pip)) if pip else fmt(hi - lo)
    diff = abs(o - cl)
    return str(round(diff / pip)) if pip else fmt(diff)

# ---------------- the READY table (saved weekly highs and lows) ----------------

READY = [
    ("BTC", ["BTCUSD", "BTC"], re.compile(r"\b(btc|bitcoin)\b|btc\s*/?\s*usd", re.I)),
    ("ETH", ["ETHUSD", "ETH"], re.compile(r"\b(eth|ethereum)\b|eth\s*/?\s*usd", re.I)),
    ("XAUUSD", ["XAUUSD"], re.compile(r"\b(xau|gold)\b|xau\s*/?\s*usd", re.I)),
    ("XAGUSD", ["XAGUSD"], re.compile(r"\b(xag|silver)\b|xag\s*/?\s*usd", re.I)),
    ("USOIL", ["USOIL"], re.compile(r"\b(usoil|crude|wti|oil)\b", re.I)),
    ("USDJPY", ["USDJPY"], re.compile(r"usd\s*/?\s*jpy|\bjpy\b|\byen\b", re.I)),
    ("EURUSD", ["EURUSD"], re.compile(r"eur\s*/?\s*usd|\beuro\b", re.I)),
    ("USTEC", ["USTEC"], re.compile(r"ustec|us\s*tech|nas(daq)?\s*-?\s*100|\bus\s*100\b|\bndx\b", re.I)),
]
TABLE = {"at": 0, "data": {}, "names": {}}

def agg(rows):
    if not rows:
        return None
    return {"hi": max(r[2] for r in rows), "lo": min(r[3] for r in rows),
            "open": rows[0][1], "close": rows[-1][4]}

def build_table():
    names = get_instruments(time.time() - _instr_at > 1800)
    today = datetime.now(timezone.utc).date()
    monday = today - timedelta(days=today.weekday())
    prev = monday - timedelta(days=7)
    one = timedelta(days=1)
    start = prev.strftime("%Y-%m-%d")
    end = (today + one).strftime("%Y-%m-%d")
    data, rn, bad = {}, {}, []
    for label, cands, _ in READY:
        inst = resolve_any(cands, names)
        if not inst:
            bad.append(label)
            continue
        try:
            rows = parse_candles(get_candles(inst, start, end))
        except Exception as e:
            bad.append(f"{label} ({str(e)[:60]})")
            continue
        by = [(cdate(r[0]), r) for r in rows]
        def pick(a, b):
            return agg([r for d, r in by if a <= d < b])
        data[label] = {
            "this_week": pick(monday, today + one),
            "last_week": pick(prev, monday),
            "today": pick(today, today + one),
            "yesterday": pick(today - one, today),
        }
        rn[label] = inst
    TABLE["data"], TABLE["names"], TABLE["at"] = data, rn, time.time()
    return bad

def ready_text(bad):
    lines = [f"READY {datetime.now(TZ).strftime('%a %H:%M:%S')} (Exness bid, daily candles)"]
    for label, _, _ in READY:
        d = TABLE["data"].get(label)
        if not d:
            continue
        w, lw = d["this_week"], d["last_week"]
        s = f"{TABLE['names'][label]}: "
        s += f"this week H {fmt(w['hi'])} L {fmt(w['lo'])}" if w else "this week -"
        if lw:
            s += f" | last week H {fmt(lw['hi'])} L {fmt(lw['lo'])}"
        lines.append(s)
    if bad:
        lines.append("Missing: " + ", ".join(bad))
    return "\n".join(lines)

def table_answer(text):
    if not TABLE["data"] or time.time() - TABLE["at"] > TABLE_MAX_AGE:
        return None
    best = None
    for rx, name in METRIC_WORDS[:4]:
        m = rx.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    if not best:
        return None
    low = text.lower()
    if "last week" in low:
        period = "last_week"
    elif "this week" in low or "week" in low:
        period = "this_week"
    elif "yesterday" in low:
        period = "yesterday"
    elif "today" in low:
        period = "today"
    else:
        return None
    label = None
    for lb, _, rx in READY:
        if rx.search(text):
            label = lb
            break
    if not label or label not in TABLE["data"]:
        return None
    a = TABLE["data"][label].get(period)
    if not a:
        return None
    key = {"low": "lo", "high": "hi", "open": "open", "close": "close"}[best[1]]
    return fmt(a[key])

# ---------------- built-in answers: glossary, win-rate calculator, "why" questions ----------------

# One entry per line:  alias one; alias two :: definition
GL_TEXT = r"""
trading :: Trading is buying and selling financial instruments such as currencies, stocks, crypto or commodities to profit from price changes.
investing; investment :: Investing means holding assets for the long term, usually years, to grow wealth, unlike short-term trading.
forex; fx; foreign exchange; forex market :: Forex is the global market where currencies are traded. It is open 24 hours a day on weekdays and is the largest financial market.
stock; stocks; share; shares :: A stock is a share of ownership in a company.
commodity; commodities :: Commodities are raw goods traded in markets, such as gold, oil, silver and wheat.
index; stock index; indices :: An index tracks the performance of a basket of assets, like the S&P 500 or the Nasdaq 100.
etf; exchange traded fund :: An ETF is a fund that holds a basket of assets and trades on an exchange like a single stock.
cfd; contract for difference :: A CFD is a contract that pays the difference between the opening and closing price of an asset, so you trade price moves without owning it. It is leveraged and high risk.
futures; futures contract :: A futures contract is an agreement to buy or sell an asset at a set price on a set future date.
options; option :: An option gives the right, but not the obligation, to buy or sell an asset at a set price before a set date.
call option; call :: A call option gives the right to buy an asset at the strike price before expiry. It gains when the price rises.
put option; put :: A put option gives the right to sell an asset at the strike price before expiry. It gains when the price falls.
strike price :: The strike price is the fixed price at which an option can be exercised.
dividend; dividends :: A dividend is a share of a company's profit paid out to its shareholders.
ipo; initial public offering :: An IPO is when a private company first sells its shares to the public on a stock exchange.
derivative; derivatives :: A derivative is a contract whose value comes from another asset. Futures, options and CFDs are derivatives.
bond; bonds :: A bond is a loan to a government or company that pays interest and returns the principal at maturity.
blue chip; blue chips :: Blue chips are shares of large, established and financially sound companies.
penny stock; penny stocks :: A penny stock is a very low priced share of a small company. It is thinly traded and high risk.
eps; earnings per share :: EPS is a company's profit divided by its number of shares.
pe ratio; p/e ratio; price to earnings; price to earnings ratio :: The P/E ratio is share price divided by earnings per share. It shows how much investors pay for each dollar of earnings.
stock split :: A stock split increases the number of shares and lowers the price per share in proportion, so the company's value does not change.
buyback; share buyback :: A buyback is when a company repurchases its own shares, reducing the number in circulation.
insider trading :: Insider trading is trading on important non-public information. It is illegal in most countries.
broker :: A broker is a firm that gives you access to a market so you can place trades.
market maker; dealing desk; dd broker :: A market maker quotes both buy and sell prices and takes the other side of client trades.
ecn; ecn broker :: An ECN broker passes orders to a network of liquidity providers instead of trading against you, usually with tighter spreads plus a commission.
stp; stp broker :: An STP broker routes client orders straight to liquidity providers without a dealing desk.
demo account; paper trading :: A demo account lets you practise trading with virtual money at live prices.
dark pool; dark pools :: A dark pool is a private exchange where large institutional orders trade away from public view.
bid; bid price :: The bid is the highest price buyers are currently willing to pay.
ask; ask price; offer :: The ask is the lowest price sellers are currently willing to accept.
spread :: The spread is the difference between the bid and ask price. It is the built-in cost of entering a trade.
tick :: A tick is the smallest possible price change of an instrument.
pip; pips :: A pip is the standard unit of price movement in forex: 0.0001 for most pairs and 0.01 for JPY pairs.
pipette; fractional pip :: A pipette is a tenth of a pip, the fifth decimal place on most pairs.
point; points :: A point is a unit of price movement, usually the smallest price step shown by the platform. Its size differs by broker and instrument.
pip value :: Pip value is how much money one pip is worth for your position size and account currency. For one standard lot of EUR/USD it is about 10 dollars.
lot; lots; lot size; standard lot :: A lot is the trade size. 1.00 is a standard lot (100,000 units of the base currency), 0.10 is a mini lot and 0.01 is a micro lot.
mini lot; micro lot :: A mini lot is 0.10 lot (10,000 units) and a micro lot is 0.01 lot (1,000 units).
base currency; quote currency; counter currency :: In a pair like EUR/USD, the first currency (EUR) is the base and the second (USD) is the quote. The price shows how much quote currency one unit of base costs.
currency pair; pair; pairs :: A currency pair shows the value of one currency against another, like EUR/USD.
major pairs; majors :: Major pairs are the most traded pairs and all include the US dollar: EUR/USD, GBP/USD, USD/JPY and USD/CHF among them.
minor pairs; cross pairs; crosses :: Cross pairs do not include the US dollar, such as EUR/GBP or EUR/JPY.
exotic pairs; exotics :: Exotic pairs combine a major currency with a currency from a smaller or emerging economy, like USD/TRY. They have wider spreads and more risk.
slippage :: Slippage is when an order fills at a different price than requested, usually in fast moves or thin liquidity.
requote :: A requote is when the broker offers a new price because the price moved before your order could fill.
gap; price gap :: A gap is an empty space on the chart where price jumps from one level to another with no trading in between, often after news or over the weekend.
swap; rollover; overnight fee; swap fee :: A swap is the interest charged or paid for holding a position overnight, based on the interest rate difference between the two currencies.
commission :: Commission is a fee some brokers charge per trade, usually per lot.
leverage :: Leverage lets you control a bigger position with less money. At 1:100, $1 controls $100. It multiplies both profits and losses.
margin; required margin; used margin :: Margin is the deposit the broker locks to keep your leveraged trades open.
free margin :: Free margin is the equity you have left to open new trades after subtracting the margin already used.
margin level :: Margin level is equity divided by used margin, shown as a percentage. If it drops too low, you get a margin call or a stop out.
margin call :: A margin call is a broker warning that your equity is too low to keep positions open. If it keeps falling, trades are closed automatically.
stop out; stop out level :: A stop out is when the broker automatically closes your losing positions because your margin level fell below the required level.
equity :: Equity is your account balance plus or minus the profit or loss on your open trades.
balance :: Balance is the money in your account from deposits and closed trades, not counting open profit or loss.
floating profit; floating loss; floating pnl; unrealized profit :: Floating profit or loss is the gain or loss on trades that are still open. It only becomes real when you close them.
pnl; p&l; profit and loss :: P&L is profit and loss, the money made or lost on your trades.
roi; return on investment :: ROI is profit divided by the amount invested, shown as a percentage.
breakeven; break even :: Breakeven is the point where a trade makes neither profit nor loss.
long; going long; long position :: Going long means buying, expecting the price to rise.
short; going short; short position; short selling :: Going short means selling first, expecting the price to fall so you can buy back cheaper.
position; open position :: A position is a trade that is currently open.
pending order :: A pending order is an instruction to open a trade automatically when price reaches a level you chose.
market order :: A market order buys or sells immediately at the current price.
limit order :: A limit order buys or sells only at the price you set, or better.
buy limit; sell limit :: A buy limit is a pending order to buy below the current price. A sell limit is a pending order to sell above it.
buy stop; sell stop :: A buy stop is a pending order to buy above the current price, used for breakouts. A sell stop is a pending order to sell below it.
stop order; stop entry :: A stop order turns into a market order once price reaches your stop price.
stop limit order; stop limit :: A stop-limit order turns into a limit order once the stop price is hit, so it fills only at your limit price or better.
stop loss; sl; stoploss :: A stop loss is an order that closes a trade automatically at a set price to limit your loss.
take profit; tp; profit target :: A take profit is an order that closes a trade automatically at a set price to lock in profit.
trailing stop :: A trailing stop is a stop loss that follows the price by a set distance as the trade moves in your favour, locking in profit.
oco; one cancels the other :: OCO links two orders so that when one fills, the other is cancelled automatically.
gtc; good till cancelled; good til cancelled :: GTC is an order that stays active until it is filled or you cancel it.
fok; fill or kill :: Fill or kill must be filled completely and immediately or it is cancelled.
ioc; immediate or cancel :: Immediate or cancel fills what it can right away and cancels the rest.
hedging; hedge :: Hedging means opening an offsetting position to reduce the risk of another one.
scaling in; scale in :: Scaling in means entering a position in several parts instead of all at once.
scaling out; scale out :: Scaling out means closing a position in several parts to take profit gradually.
pyramiding :: Pyramiding means adding to a winning position as it moves in your favour.
averaging down :: Averaging down means buying more as the price falls to lower your average entry. It raises risk if the price keeps falling.
dca; dollar cost averaging :: Dollar-cost averaging means buying a fixed amount at regular intervals regardless of price.
london session; european session :: The London session is the busiest forex session, roughly 08:00 to 16:00 London time, with high volume and volatility.
new york session; ny session; us session :: The New York session runs roughly 08:00 to 17:00 New York time and is most active when US data is released.
tokyo session; asian session; asia session :: The Asian session covers Tokyo and Sydney hours. It is usually quieter, except for JPY, AUD and NZD pairs.
sydney session :: The Sydney session opens the forex week and has low liquidity until Tokyo opens.
session overlap; london new york overlap :: The overlap of London and New York, roughly 13:00 to 17:00 UTC, has the highest volume and often the biggest moves.
kill zone; killzone; kill zones :: In ICT, a kill zone is a time window with high activity and liquidity, mainly the London open and the New York open.
nfp; non farm payrolls; nonfarm payrolls :: NFP is the US jobs report, released monthly, usually on the first Friday. It often causes big moves in USD, gold and indices.
cpi; consumer price index :: CPI measures the change in consumer prices and is the main inflation gauge. High CPI can push central banks to raise rates.
inflation :: Inflation is the rate at which prices rise, which reduces the purchasing power of money.
deflation :: Deflation is a general fall in prices.
gdp; gross domestic product :: GDP is the total value of goods and services a country produces. It is the main measure of economic size and growth.
pmi :: PMI is a survey-based index of business activity. Above 50 signals expansion and below 50 contraction.
fomc; fed meeting :: The FOMC is the US Federal Reserve committee that sets US interest rates. It meets about eight times a year.
fed; federal reserve :: The Fed is the central bank of the United States.
central bank :: A central bank manages a country's currency, money supply and interest rates, like the Fed or the ECB.
interest rate; interest rates :: The interest rate is the cost of borrowing money, set by the central bank. Higher rates usually strengthen a currency.
rate hike; rate cut :: A rate hike raises interest rates, which usually strengthens the currency. A rate cut lowers them, which usually weakens it.
hawkish :: Hawkish means favouring higher interest rates to fight inflation, usually bullish for the currency.
dovish :: Dovish means favouring lower interest rates to support growth, usually bearish for the currency.
quantitative easing; qe :: QE is when a central bank buys bonds to put money into the economy and lower long-term rates.
quantitative tightening; qt :: QT is when a central bank shrinks its bond holdings, pulling money out of the system.
yield curve; inverted yield curve :: The yield curve plots bond yields by maturity. It is inverted when short-term yields exceed long-term yields, which has often come before recessions.
yield; bond yield :: Yield is the return an investor gets on a bond, shown as a percentage. It moves opposite to the bond's price.
recession :: A recession is a significant fall in economic activity, often counted as two quarters of falling GDP.
stagflation :: Stagflation is high inflation together with slow growth and high unemployment.
dxy; dollar index; us dollar index :: The DXY measures the US dollar against a basket of six major currencies, mainly the euro.
safe haven; safe haven asset; safe havens :: Safe havens are assets investors buy in times of fear, such as gold, the US dollar, the Swiss franc and the yen.
risk on; risk off; risk on risk off :: Risk-on means investors buy riskier assets like stocks and crypto. Risk-off means they move to safe assets.
carry trade :: A carry trade borrows in a low interest rate currency to buy a high interest rate one, earning the rate difference.
intervention; currency intervention :: Intervention is when a central bank buys or sells its own currency to influence the exchange rate.
devaluation; depreciation :: Devaluation is a deliberate fall in a currency's value. Depreciation is a market-driven fall.
purchasing power parity; ppp :: PPP says exchange rates should adjust so the same goods cost the same in different countries.
interest rate parity :: Interest rate parity says the interest rate gap between two countries should equal the gap between the forward and spot exchange rate.
fundamental analysis :: Fundamental analysis values an asset using economic data, news, earnings and other real-world factors.
technical analysis :: Technical analysis studies price charts, patterns and indicators to forecast future moves.
sentiment analysis; market sentiment :: Market sentiment is the overall mood of traders, bullish or bearish, towards an asset.
on chain analysis :: On-chain analysis studies blockchain data such as transfers, wallets and exchange flows to judge crypto activity.
price action :: Price action is trading based on raw price movement and candles, with few or no indicators.
intermarket analysis :: Intermarket analysis studies how bonds, stocks, currencies and commodities influence each other.
multi timeframe analysis; mtf; top down analysis :: Multi-timeframe analysis checks several timeframes, using higher ones for direction and lower ones for entries.
confluence :: Confluence is when several signals or levels agree at the same price, strengthening a trade idea.
timeframe :: A timeframe is the period each candle represents, such as 1 minute, 1 hour or 1 day.
trend :: A trend is the general direction of price: up, down or sideways.
uptrend :: An uptrend is a series of higher highs and higher lows.
downtrend :: A downtrend is a series of lower highs and lower lows.
sideways market; ranging market; range; consolidation :: A range or consolidation is when price moves between support and resistance without a clear direction.
higher high; higher low; lower high; lower low; hh; hl; lh; ll :: Higher highs and higher lows mark an uptrend. Lower highs and lower lows mark a downtrend.
swing high; swing low :: A swing high is a peak with lower highs on both sides. A swing low is a trough with higher lows on both sides.
support :: Support is a price level where falling prices tend to stop and bounce.
resistance :: Resistance is a price level where rising prices tend to stop and turn down.
support and resistance :: Support is a level where falling price tends to bounce. Resistance is a level where rising price tends to turn down. A broken support often becomes resistance and the reverse.
supply zone; demand zone; supply and demand; supply and demand zone :: A supply zone is an area where selling pushed price down sharply. A demand zone is where buying pushed it up. Price often reacts when it returns there.
trendline :: A trendline is a line along swing lows (uptrend) or swing highs (downtrend) that shows direction and possible support or resistance.
channel; price channel :: A channel is two parallel trendlines with price moving between them.
breakout :: A breakout is when price moves beyond support, resistance or a pattern boundary, often with rising volume.
false breakout; fakeout; fake breakout :: A false breakout is when price breaks a level but quickly returns inside, trapping breakout traders.
retest :: A retest is when price comes back to a broken level to test it from the other side.
pullback; retracement :: A pullback or retracement is a temporary move against the main trend before it continues.
reversal :: A reversal is a change in the direction of a trend.
correction :: A correction is a fall of about 10% or more from a recent high within a larger uptrend.
crash :: A crash is a very sudden, steep fall in prices.
bubble :: A bubble is when prices rise far above real value because of hype, before a sharp fall.
bull market :: A bull market is a long period of rising prices.
bear market :: A bear market is a long period of falling prices, often defined as a drop of 20% or more.
bullish; bull :: Bullish means expecting prices to rise.
bearish; bear :: Bearish means expecting prices to fall.
market structure :: Market structure is the pattern of swing highs and lows that shows whether the market is trending up, down or ranging.
break of structure; bos :: A break of structure is when price breaks the previous swing high in an uptrend, or swing low in a downtrend, confirming the trend continues.
change of character; choch; market structure shift; mss :: A change of character is the first break against the prevailing structure, like a lower low in an uptrend, hinting at a possible reversal.
order block; ob :: In SMC and ICT, an order block is the last opposite candle before a strong move that broke structure. It is seen as an area where large players placed orders.
fair value gap; fvg; imbalance :: A fair value gap is a three-candle pattern where the wicks of the first and third candles do not overlap, leaving a gap that price often returns to fill.
liquidity :: Liquidity is how easily an asset can be bought or sold without moving its price much. In SMC it also means clusters of resting stop orders above highs and below lows that price tends to target.
liquidity sweep; liquidity grab; stop hunt; stop run :: A liquidity sweep is when price briefly spikes past an obvious high or low to trigger stop orders, then reverses.
equal highs; equal lows; eqh; eql :: Equal highs or lows are levels touched two or more times where many stop orders pile up, which price often targets.
inducement :: Inducement is a minor move that lures traders into an early entry before price makes the real move.
premium and discount; premium discount :: In ICT, a range is split at 50%. Above is premium, where selling is preferred. Below is discount, where buying is preferred.
breaker block :: A breaker block is a failed order block that price broke through and now acts as support or resistance from the other side.
optimal trade entry; ote :: OTE is an entry in the 62% to 79% retracement zone of a move, common in ICT trading.
smart money; institutional traders :: Smart money means large institutions such as banks and funds, believed to have more capital and information than retail traders.
smart money concepts; smc; ict; inner circle trader :: SMC, popularised as ICT, is a style of trading built on how large institutions are believed to move price: liquidity, order blocks, fair value gaps and market structure. These are retail trading frameworks, not proven by academic research.
amd; power of three; accumulation manipulation distribution :: Power of Three says price moves in three phases: accumulation, manipulation (a false move that takes liquidity) and distribution (the real move).
accumulation :: Accumulation is when large buyers quietly build positions in a range before a rise.
distribution :: Distribution is when large holders quietly sell in a range before a fall.
markup; markdown :: In the Wyckoff cycle, markup is the rising phase after accumulation and markdown is the falling phase after distribution.
wyckoff; wyckoff method; wyckoff theory :: The Wyckoff Method, from Richard Wyckoff, describes market cycles in four phases: accumulation, markup, distribution and markdown, read through price and volume.
spring; upthrust :: In Wyckoff, a spring is a brief drop below support that quickly recovers, signalling the end of accumulation. An upthrust is the opposite at resistance.
dow theory :: Dow Theory, from Charles Dow, says the market discounts everything, trends have three phases (accumulation, public participation, excess), indices must confirm each other, volume should confirm the trend, and a trend continues until a clear reversal.
elliott wave; elliott wave theory :: Elliott Wave Theory says price moves in repeating waves driven by crowd psychology: five impulse waves with the trend and three corrective waves (A, B, C) against it.
fibonacci; fibonacci retracement; fib; fib retracement :: Fibonacci retracement marks possible pullback levels in a move using ratios 23.6%, 38.2%, 50%, 61.8% and 78.6%.
fibonacci extension; fib extension :: Fibonacci extensions project profit targets beyond a move using ratios such as 127.2%, 161.8% and 261.8%.
golden ratio; golden pocket :: The golden ratio is 61.8%. The golden pocket is the 61.8% to 65% retracement zone.
gann; gann theory :: Gann theory, from W.D. Gann, uses geometric angles, time cycles and price squares to forecast markets. It is controversial.
harmonic patterns; gartley; butterfly; bat; crab :: Harmonic patterns such as Gartley, Bat, Butterfly and Crab use specific Fibonacci ratios between price swings to find reversal zones.
ichimoku; ichimoku cloud; kumo :: Ichimoku Cloud is an indicator that shows trend, momentum, support and resistance. Price above the cloud is bullish and below it is bearish.
market profile; value area; poc; point of control :: Market Profile shows how much trading happened at each price. The point of control is the price with the most volume. The value area holds about 70% of the volume.
volume profile :: Volume profile shows traded volume at each price level instead of each time period.
auction market theory :: Auction Market Theory says markets move to find prices where buyers and sellers agree, rotating between balance (range) and imbalance (trend).
efficient market hypothesis; emh :: The EMH says prices already reflect all available information, so consistently beating the market is not possible except by luck or by taking extra risk.
random walk theory; random walk :: Random Walk Theory says price changes are random and cannot be predicted from past prices.
adaptive market hypothesis; amh :: The AMH, by Andrew Lo, says market efficiency changes over time as participants adapt, like evolution.
modern portfolio theory; mpt :: MPT, by Harry Markowitz, says investors can reduce risk for a given return by diversifying across assets that are not perfectly correlated.
behavioral finance; behavioural finance :: Behavioural finance studies how psychology and biases lead investors to make irrational decisions.
prospect theory :: Prospect Theory, by Kahneman and Tversky, shows people feel losses more strongly than equal gains, which is why traders hold losers and sell winners too early.
loss aversion :: Loss aversion is feeling the pain of a loss about twice as strongly as the pleasure of an equal gain.
confirmation bias :: Confirmation bias is seeking information that supports your existing view and ignoring what contradicts it.
recency bias :: Recency bias is giving too much weight to recent events.
gamblers fallacy; gambler's fallacy :: The gambler's fallacy is believing a streak makes the opposite result more likely, like expecting a win after several losses. Each trade is independent.
sunk cost fallacy :: The sunk cost fallacy is staying in a losing trade because of what you have already lost.
herd mentality; herd behavior; herding :: Herd mentality is following the crowd instead of your own analysis, which fuels bubbles and crashes.
disposition effect :: The disposition effect is selling winners too early and holding losers too long.
anchoring :: Anchoring is relying too heavily on the first piece of information, like your entry price.
revenge trading :: Revenge trading is trying to win back a loss quickly with oversized or impulsive trades.
overtrading :: Overtrading is taking too many trades, or trades that are too large, usually from boredom, emotion or chasing.
fomo; fear of missing out :: FOMO is fear of missing out: entering a trade late because you are afraid to miss a move.
fud :: FUD is fear, uncertainty and doubt: negative news or rumours that push people to sell.
fear and greed index :: The Fear and Greed Index measures market sentiment from extreme fear to extreme greed.
black swan; black swan theory :: A black swan is a rare, unpredictable event with huge impact, a term from Nassim Taleb.
mean reversion :: Mean reversion is the idea that price tends to return to its average after moving far from it.
momentum; momentum trading :: Momentum is the speed and strength of a price move. Momentum trading buys what is rising and sells what is falling, expecting it to continue.
trend following :: Trend following trades in the direction of the trend and holds until the trend ends.
breakout trading :: Breakout trading enters when price breaks above resistance or below support.
range trading :: Range trading buys near support and sells near resistance in a sideways market.
news trading :: News trading trades the price reaction to economic releases and news. It is fast and volatile.
scalping :: Scalping is very short-term trading, holding for seconds to minutes to take small profits.
day trading :: Day trading means opening and closing trades within the same day.
swing trading :: Swing trading means holding trades for days to weeks to catch bigger price swings.
position trading :: Position trading means holding trades for weeks to months based on long-term trends.
grid trading :: Grid trading places buy and sell orders at fixed steps above and below price to profit from oscillation. It is risky in strong trends.
arbitrage :: Arbitrage is buying and selling the same asset in different markets to profit from price differences.
algorithmic trading; algo trading; algo; trading bot :: Algorithmic trading uses programs to place trades automatically by rules.
high frequency trading; hft :: HFT is algorithmic trading with extremely fast execution, thousands of orders per second.
copy trading; social trading :: Copy trading automatically copies the trades of another trader.
martingale :: A martingale doubles position size after each loss to recover in one win. A long losing streak can wipe out an account.
anti martingale :: Anti-martingale increases size after wins and cuts size after losses.
kelly criterion :: The Kelly Criterion gives the optimal fraction of capital to risk: W minus (1 minus W) divided by R, where W is the win probability and R is the win-to-loss ratio.
risk of ruin :: Risk of ruin is the probability of losing enough capital that you can no longer trade.
position sizing; position size :: Position sizing is deciding how big each trade should be so that a stop loss hit costs only a set percentage of your account.
risk per trade :: Risk per trade is the amount you accept to lose on one trade, commonly 1 to 2 percent of the account.
1% rule; 2% rule; 1 percent rule; one percent rule; 2 percent rule :: The 1% (or 2%) rule says never risk more than 1 to 2 percent of your account on a single trade.
risk reward; risk reward ratio; risk to reward; rr :: Risk-reward ratio compares what you risk to what you aim to make. Risking $1 to make $3 is 1:3.
r multiple; r multiples :: An R multiple measures a trade result in units of initial risk. Making twice your risk is +2R and losing your full stop is -1R.
win rate; winrate :: Win rate is the percentage of trades that end in profit. It only means something together with average win and loss size.
expectancy :: Expectancy is the average amount you expect to win or lose per trade: (win rate x average win) minus (loss rate x average loss).
profit factor :: Profit factor is gross profit divided by gross loss. Above 1 means profitable and above 1.5 is generally seen as good.
drawdown :: Drawdown is the drop from an account's peak value to its lowest point afterwards, usually shown as a percentage.
max drawdown; maximum drawdown :: Max drawdown is the largest peak-to-trough fall in account value over a period, shown as a percentage.
recovery factor :: Recovery factor is net profit divided by maximum drawdown.
sharpe ratio :: The Sharpe ratio measures return per unit of risk (volatility). Above 1 is generally considered good.
sortino ratio :: The Sortino ratio is like Sharpe but counts only downside volatility.
calmar ratio :: The Calmar ratio is annual return divided by maximum drawdown.
value at risk; var :: Value at Risk estimates the largest loss likely over a period at a given confidence level, such as 95%.
diversification :: Diversification is spreading money across different assets to reduce risk.
correlation :: Correlation shows how two assets move relative to each other, from -1 (opposite) to +1 (together).
beta :: Beta shows how much an asset moves relative to the market. Beta above 1 means it moves more than the market.
alpha :: Alpha is return above what the market or benchmark delivers.
standard deviation :: Standard deviation measures how spread out prices or returns are. It is a common volatility measure.
volatility :: Volatility is how much and how fast a price moves. High volatility means bigger swings, more risk and more opportunity.
implied volatility; iv :: Implied volatility is the market's expectation of future volatility, derived from option prices.
vix; fear index :: The VIX measures expected 30-day volatility of the S&P 500 from option prices. It is nicknamed the fear index.
backtesting; backtest :: Backtesting is testing a strategy on historical data to see how it would have performed.
forward testing :: Forward testing runs a strategy in real time on a demo or small live account after backtesting.
overfitting; curve fitting :: Overfitting is tuning a strategy so closely to past data that it fits noise and fails in live trading.
edge; trading edge :: An edge is a repeatable advantage that gives positive expectancy over many trades.
sample size :: Sample size is the number of trades used to judge a strategy. Small samples can mislead.
trading plan :: A trading plan is a written set of rules covering what you trade, entries, exits, risk and routine.
trading journal :: A trading journal is a record of every trade with reasons, results and emotions, used to learn from mistakes.
moving average; ma :: A moving average is the average of price over a set number of periods. It smooths price to show the trend.
sma; simple moving average :: The SMA is the plain average of closing prices over a set number of periods.
ema; exponential moving average :: The EMA gives more weight to recent prices, so it reacts faster than an SMA.
golden cross :: A golden cross is when a shorter moving average (usually the 50) crosses above a longer one (usually the 200), seen as bullish.
death cross :: A death cross is when a shorter moving average crosses below a longer one, seen as bearish.
macd :: MACD is the difference between a 12 and a 26 period EMA, with a 9 period EMA signal line. Crossovers and the histogram show momentum shifts.
rsi; relative strength index :: RSI is a momentum oscillator from 0 to 100. Above 70 is usually overbought and below 30 oversold. The default period is 14.
stochastic; stochastic oscillator :: The stochastic oscillator compares the closing price to its range over a period, from 0 to 100. Above 80 is overbought and below 20 is oversold.
bollinger bands :: Bollinger Bands are a moving average (usually 20) with bands two standard deviations above and below. They widen in high volatility and narrow when quiet.
atr; average true range :: ATR measures volatility as the average range of price per period. It is often used to set stop loss distance.
adx; average directional index :: ADX measures trend strength, not direction. Above 25 suggests a strong trend and below 20 a weak one.
cci; commodity channel index :: CCI measures how far price is from its average. Readings above +100 or below -100 are seen as extremes.
williams %r; williams r :: Williams %R is an oscillator from 0 to -100. Above -20 is overbought and below -80 is oversold.
parabolic sar; psar; sar :: Parabolic SAR places dots above or below price to show trend direction and possible stop levels. The dots flip when the trend reverses.
vwap :: VWAP is the volume weighted average price for the day. Institutions use it as a benchmark.
obv; on balance volume :: OBV adds volume on up days and subtracts it on down days to show buying or selling pressure.
pivot points :: Pivot points are levels calculated from the previous period's high, low and close that act as support and resistance.
divergence :: Divergence is when price and an indicator move in opposite directions, hinting that momentum is fading.
bullish divergence :: Bullish divergence is when price makes a lower low but the indicator makes a higher low, hinting at a possible rise.
bearish divergence :: Bearish divergence is when price makes a higher high but the indicator makes a lower high, hinting at a possible fall.
hidden divergence :: Hidden divergence signals trend continuation. In an uptrend, price makes a higher low while the indicator makes a lower low.
overbought; oversold :: Overbought means price rose too far too fast and may pull back. Oversold means it fell too far and may bounce. In strong trends, both can last a long time.
oscillator :: An oscillator is an indicator that moves between fixed bounds to show momentum, like RSI.
lagging indicator; leading indicator :: A lagging indicator, like a moving average, confirms moves after they start. A leading indicator, like RSI, tries to signal moves before they happen.
volume :: Volume is the number of units traded in a period. High volume confirms moves.
open interest :: Open interest is the total number of open futures or options contracts that have not been settled.
order book; depth of market; dom; level 2 :: The order book lists pending buy and sell orders at each price. Depth of market shows their size.
order flow; footprint chart :: Order flow studies the actual buy and sell orders executed at each price to read pressure.
contango; backwardation :: Contango is when futures prices are higher than the spot price. Backwardation is when they are lower.
candlestick; candle; candlesticks :: A candlestick shows one period's open, high, low and close price in a single bar.
bullish candle; green candle :: A bullish candle closes higher than it opened.
bearish candle; red candle :: A bearish candle closes lower than it opened.
wick; shadow; tail :: A wick is the thin line above or below a candle's body showing the high or low reached.
candle body; body :: The body is the thick part of a candle between the open and close.
ohlc :: OHLC stands for open, high, low and close, the four prices of each candle.
doji :: A doji has almost equal open and close, giving a very small body. It shows indecision.
dragonfly doji; gravestone doji; long legged doji :: A dragonfly doji has a long lower wick and hints at a bullish reversal at lows. A gravestone doji has a long upper wick and hints at a bearish reversal at highs.
hammer :: A hammer has a small body at the top and a long lower wick, at least twice the body, after a fall. It hints at a bullish reversal.
inverted hammer :: An inverted hammer has a small body at the bottom and a long upper wick after a fall. It hints at a bullish reversal and needs confirmation.
hanging man :: A hanging man looks like a hammer but appears after a rise. It hints at a bearish reversal.
shooting star :: A shooting star has a small body at the bottom and a long upper wick after a rise. It hints at a bearish reversal.
pin bar :: A pin bar is a candle with a long wick and a small body, showing rejection of a price level.
marubozu :: A marubozu is a candle with no or almost no wicks, showing strong momentum in one direction.
spinning top :: A spinning top has a small body with wicks on both sides, showing indecision.
engulfing; bullish engulfing; bearish engulfing :: An engulfing pattern is when the second candle's body completely covers the previous one. Bullish engulfing after a fall hints at a rise and bearish engulfing after a rise hints at a fall.
harami :: A harami is a small candle contained within the previous large candle's body, showing slowing momentum and a possible reversal.
morning star; evening star :: A morning star is a three-candle bullish reversal at lows. An evening star is its bearish counterpart at highs.
three white soldiers; three black crows :: Three white soldiers are three long bullish candles in a row, a bullish reversal. Three black crows are three long bearish candles in a row, a bearish reversal.
piercing line; dark cloud cover :: A piercing line is a bullish two-candle reversal where the second candle closes above the midpoint of the first. Dark cloud cover is the bearish version.
tweezer top; tweezer bottom :: Tweezers are two candles with the same high (top) or the same low (bottom), hinting at a reversal.
inside bar :: An inside bar is a candle whose range is fully inside the previous candle's range. It shows consolidation and is often followed by a breakout.
outside bar :: An outside bar is a candle that engulfs the previous candle's high and low.
heikin ashi :: Heikin Ashi candles are calculated from averages to smooth price, making trends easier to see.
renko :: A Renko chart is built from fixed-size bricks and ignores time.
head and shoulders; head & shoulders :: Head and shoulders is a bearish reversal pattern with three peaks, the middle one (the head) highest. A break below the neckline confirms it.
inverse head and shoulders :: Inverse head and shoulders is the bullish mirror of head and shoulders, with three troughs and the middle one lowest.
neckline :: The neckline is the support or resistance line joining the lows (or highs) between the peaks of a head and shoulders.
double top; double bottom :: A double top is when price hits resistance twice and fails, an M shape that is bearish. A double bottom is a W shape that is bullish.
triple top; triple bottom :: A triple top or bottom is the same idea as a double top or bottom, with three touches.
cup and handle :: Cup and handle is a bullish continuation pattern: a rounded bottom (the cup) followed by a small pullback (the handle) before a breakout.
ascending triangle; descending triangle; symmetrical triangle; triangle :: An ascending triangle has flat resistance and rising lows, usually breaking up. A descending triangle has flat support and falling highs, usually breaking down. A symmetrical triangle converges and can break either way.
rising wedge; falling wedge; wedge :: A rising wedge is price rising in a narrowing channel and is usually bearish. A falling wedge is the opposite and usually bullish.
flag; bull flag; bear flag :: A flag is a short, tilted consolidation after a sharp move (the pole), usually followed by continuation.
pennant :: A pennant is a small symmetrical triangle after a sharp move, usually followed by continuation.
dead cat bounce :: A dead cat bounce is a small temporary recovery after a big fall that then continues down.
bull trap; bear trap :: A bull trap is a false breakout above resistance that traps buyers before price falls. A bear trap is a false breakdown below support that traps sellers before price rises.
short squeeze :: A short squeeze is when price rises sharply and forces short sellers to buy back to cut losses, pushing price even higher.
long squeeze :: A long squeeze is when price falls and forces leveraged longs to sell, pushing price even lower.
pump and dump :: A pump and dump is a scheme where promoters hype an asset to raise its price, then sell to the buyers it attracted.
whale; whales :: A whale is a holder with so much capital that their trades can move the price.
liquidation :: Liquidation is the forced closing of a leveraged position when margin is not enough, common in crypto futures.
funding rate :: The funding rate is a periodic payment between longs and shorts in perpetual futures that keeps the contract price close to spot.
perpetual futures; perps; perpetual contract :: Perpetual futures are futures with no expiry date, popular in crypto, kept near spot by the funding rate.
spot trading; spot market; spot :: Spot trading is buying or selling for immediate delivery at the current price.
margin trading :: Margin trading is trading with borrowed funds from the broker or exchange.
bitcoin; btc :: Bitcoin is the first and largest cryptocurrency, created in 2009 by Satoshi Nakamoto, with a fixed supply cap of 21 million coins.
ethereum; eth; ether :: Ethereum is a blockchain with smart contracts, and ether (ETH) is its coin. It has used proof of stake since 2022.
altcoin; altcoins :: An altcoin is any cryptocurrency other than Bitcoin.
stablecoin; stablecoins :: A stablecoin is a crypto designed to hold a stable value, usually pegged to the US dollar, like USDT and USDC.
cryptocurrency; crypto :: A cryptocurrency is a digital currency secured by cryptography and recorded on a blockchain.
blockchain :: A blockchain is a shared ledger where transactions are recorded in linked blocks that are very hard to change.
defi; decentralized finance :: DeFi is financial services built on blockchains with smart contracts instead of banks.
smart contract; smart contracts :: A smart contract is a self-executing program on a blockchain that runs when its conditions are met.
nft; nfts :: An NFT is a non-fungible token, a unique digital item recorded on a blockchain.
mining; crypto mining :: Mining is the process of validating transactions and creating new blocks in proof of work, rewarded with coins.
proof of work; pow :: Proof of work is a consensus method where miners compete to solve computational puzzles to add blocks, as in Bitcoin.
proof of stake; pos :: Proof of stake is a consensus method where validators lock up coins as stake to be chosen to add blocks, as in Ethereum.
staking :: Staking is locking coins to support a proof of stake network and earn rewards.
gas fee; gas :: A gas fee is the fee paid to process a transaction on Ethereum and similar chains.
wallet; crypto wallet :: A crypto wallet is a tool that stores the keys that give access to your crypto.
cold wallet; hot wallet :: A hot wallet is connected to the internet. A cold wallet is kept offline, like a hardware wallet, and is safer for large amounts.
seed phrase; recovery phrase :: A seed phrase is a list of 12 or 24 words that restores your wallet. Whoever has it controls your funds, so never share it.
private key; public key :: A private key proves ownership of crypto and must stay secret. A public key (or the address made from it) can be shared to receive funds.
cex; dex; centralized exchange; decentralized exchange :: A CEX is an exchange run by a company that holds your funds. A DEX is an exchange on a blockchain where you keep custody of your own funds.
liquidity pool :: A liquidity pool is a pool of tokens locked in a smart contract so users can trade on a DEX. Providers earn fees.
yield farming; liquidity mining :: Yield farming is lending or providing crypto to DeFi protocols to earn rewards.
impermanent loss :: Impermanent loss is the loss liquidity providers face when token prices change compared to simply holding.
airdrop :: An airdrop is a free distribution of tokens to wallets, often as a promotion.
ico; ido; ieo :: An ICO, IDO or IEO is a way for a crypto project to sell new tokens to raise money.
tokenomics :: Tokenomics is the supply, distribution and incentives of a token.
circulating supply; total supply; max supply :: Circulating supply is the coins in public hands. Total supply is all existing coins minus burned ones. Max supply is the cap that will ever exist.
market cap; market capitalization :: Market cap is the price of one coin or share times the circulating supply.
btc dominance; bitcoin dominance :: Bitcoin dominance is Bitcoin's share of the total crypto market cap.
halving; bitcoin halving; btc halving :: Bitcoin halving cuts the mining reward in half about every four years (every 210,000 blocks), slowing new supply.
hodl :: HODL means holding crypto through volatility instead of selling. It started as a misspelling of hold.
dyor :: DYOR means do your own research.
rug pull :: A rug pull is a scam where developers drain funds or abandon a project after raising money.
ath; all time high :: ATH is the all-time high, the highest price an asset has ever reached.
atl; all time low :: ATL is the all-time low, the lowest price an asset has ever reached.
burn; token burn :: A token burn is permanently removing tokens from circulation.
layer 2; l2 :: A layer 2 is a network built on top of a blockchain to make transactions faster and cheaper.
fork; hard fork; soft fork :: A fork is a change to a blockchain's rules. A hard fork is not backward compatible and can split the chain in two.
satoshi; sat; sats :: A satoshi is the smallest unit of Bitcoin, one hundred millionth of a BTC (0.00000001).
memecoin; meme coin :: A memecoin is a coin based on a joke or trend, like Dogecoin. It is driven by hype and very high risk.
kyc :: KYC means know your customer, the identity verification exchanges require.
"""

def _gn(s):
    s = s.lower().replace("\u2019", "'").replace("&", " and ").replace("'", "")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

GLOSSARY = {}
for _line in GL_TEXT.strip().splitlines():
    if "::" not in _line:
        continue
    _al, _txt = _line.split("::", 1)
    _txt = _txt.strip()
    for _k in _al.split(";"):
        _k = _gn(_k)
        if _k:
            GLOSSARY[_k] = _txt

_GL_LEAD = re.compile(
    r"^(?:what do (?:you|we|they|people) mean by|what do you understand by|what does|what are|what is|whats|"
    r"how does|how do|how is|define|explain(?: to me)?(?: what)?(?: is| are| does)?|"
    r"meaning of|definition of|tell me about|describe|can you explain|please explain|explain me)\s+"
    r"(?:an |a |the )?(.+)$")
_GL_TAIL = re.compile(r"\s+(?:mean|means|meaning|stand for|stands for|work|works|in trading|in forex|in crypto|"
                      r"in stocks|in the market|in markets|in finance|exactly|actually|really|again)$")
_GL_DROP = re.compile(r"\s+(?:theory|pattern|indicator|strategy|concept|principle|method|technique|"
                      r"candle|candlestick|formation)$")
_GL_DIFF = re.compile(r"(?:difference|differences) between (?:an |a |the )?(.+?) (?:and|vs|versus) (?:an |a |the )?(.+)$")
_GL_VS = re.compile(r"^(?:an |a |the )?(.+?) (?:vs|versus) (?:an |a |the )?(.+)$")
_GL_BARE_SKIP = {"btc", "eth", "bitcoin", "ethereum", "dxy", "vix", "long", "short", "stock", "stocks",
                 "index", "bond", "bonds", "options", "option", "call", "put", "pair", "pairs", "spot"}

def _gl_clean(c):
    for _ in range(3):
        n = _GL_TAIL.sub("", c)
        if n == c:
            break
        c = n
    return c.strip()

def _gl_find(c):
    c = c.strip()
    if not c:
        return None
    vs = [c, c[:-1] if c.endswith("s") else c + "s"]
    for v in list(vs):
        d = _GL_DROP.sub("", v)
        if d != v:
            vs.append(d)
    for v in vs:
        for suf in ("", " theory", " pattern", " indicator", " strategy", " concept", " method"):
            if (v + suf) in GLOSSARY:
                return v + suf
    return None

def _gl_name(x):
    x = _gl_clean(x)
    return x.upper() if len(x) <= 4 else x.title()

def glossary_answer(text):
    first = (text.strip().splitlines() or [""])[0]
    t = _gn(first)
    if not t:
        return None
    m = _GL_DIFF.search(t) or _GL_VS.match(t)
    if m:
        a = _gl_find(_gl_clean(m.group(1)))
        b = _gl_find(_gl_clean(m.group(2)))
        if a and b and GLOSSARY[a] != GLOSSARY[b]:
            return f"{_gl_name(m.group(1))}: {GLOSSARY[a]}\n{_gl_name(m.group(2))}: {GLOSSARY[b]}"
        return None
    m = _GL_LEAD.match(t)
    if m:
        cand = _gl_clean(m.group(1))
    elif len(t.split()) <= 4 and t not in _GL_BARE_SKIP:
        cand = t
    else:
        return None
    k = _gl_find(cand)
    return GLOSSARY[k] if k else None

CALC_SYSTEM = (
    "Extract numbers from a trading profit question into JSON. Reply ONLY with JSON like "
    '{"calc":true,"winrate":<percent number>,"trades":<number>,"win_size":<number or null>,'
    '"loss_size":<number or null>,"rr":<reward to risk ratio as a number or null>,'
    '"risk_amount":<money risked per trade or null>,"risk_pct":<percent of balance risked per trade or null>,'
    '"balance":<starting balance or null>,"unit":"$" or "pips" or "R" or ""}. '
    "win_size and loss_size are the average win and average loss per trade. A ratio of 1:2 means rr 2. "
    'If it is not a win-rate profit question, or numbers are missing, reply ONLY {"calc":false}.'
)
CALC_TRIGGER = re.compile(r"win\s*-?\s*rate|winning\s+(?:rate|percentage)|%\s*win", re.I)
CALC_WORDS = re.compile(r"profit|loss|p\s*&\s*l|pnl|net|balance|account|earn|make|gain|result|return", re.I)

def calc_profit(p):
    def num(k):
        v = p.get(k)
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None
    w, n = num("winrate"), num("trades")
    if w is None or n is None or n <= 0:
        return None
    w = w / 100 if w > 1 else w
    if not 0 <= w <= 1:
        return None
    ws, ls, rr = num("win_size"), num("loss_size"), num("rr")
    risk, rp, bal = num("risk_amount"), num("risk_pct"), num("balance")
    unit = (p.get("unit") or "").strip()
    if risk is None and rp is not None and bal is not None:
        risk = bal * rp / 100
        unit = unit or "$"
    if ls is None and risk is not None:
        ls = risk
    if ws is None and rr is not None and ls is not None:
        ws = rr * ls
    if ls is None and ws is not None and rr:
        ls = ws / rr
    if ws is None and ls is None and rr is not None:
        ws, ls, unit = rr, 1.0, "R"
    if ws is None or ls is None:
        return None
    wins = n * w
    losses = n - wins
    profit = wins * ws - losses * ls
    if unit == "$":
        amt = ("-" if profit < 0 else "") + f"${abs(profit):,.2f}"
    elif unit == "R":
        amt = f"{profit:,.2f}R"
    else:
        amt = f"{profit:,.2f} {unit}".strip()
    return f"Net result: {amt} ({wins:g} wins, {losses:g} losses; fixed size, no compounding)"

def calc_answer(text):
    if not (CALC_TRIGGER.search(text) and CALC_WORDS.search(text)):
        return None
    out = ai(CALC_SYSTEM, [], text, None, 0, False, 250)
    m = re.search(r"\{.*\}", out or "", re.S)
    if not m:
        return None
    try:
        p = json.loads(m.group(0))
    except Exception:
        return None
    if not p.get("calc"):
        return None
    return calc_profit(p)

WHY_SYSTEM = (
    "You are a trading assistant. Today is {date}. Use Google Search to find the most recent reason "
    "for the market move being asked about. Answer in at most 2 short sentences. Name the main driver(s) "
    "and use words like 'likely' or 'mainly', because market moves have no single certain cause. "
    "No links, no lists."
)
WHY_RE = re.compile(r"\b(why|reason|cause|behind|explain)\b", re.I)
ASSET_RE = re.compile(r"\b(btc|bitcoin|eth|ethereum|crypto|gold|xau|silver|oil|crude|market|stocks?|"
                      r"nasdaq|dollar|dxy|usd|altcoins?|solana|xrp)\b", re.I)
MOVE_RE = re.compile(r"\b(declin\w*|drop\w*|fall\w*|fell|crash\w*|dump\w*|down|slump\w*|plung\w*|"
                     r"pump\w*|rall\w*|surg\w*|rise|rose|rising|jump\w*|spik\w*|increas\w*)\b", re.I)

def why_answer(text):
    if not (WHY_RE.search(text) and ASSET_RE.search(text) and MOVE_RE.search(text)):
        return None
    if WHY_WAIT <= 0:
        return None
    sysm = WHY_SYSTEM.replace("{date}", datetime.now(TZ).strftime("%Y-%m-%d"))
    f = POOL.submit(gem, MODEL, sysm, [], text, None, 0, True, 250)
    try:
        r = f.result(timeout=WHY_WAIT)
    except Exception:
        r = None
    return r[0] if r else None

def answer_question(text):
    try:
        a = glossary_answer(text)
        if a:
            return a
    except Exception as e:
        print("glossary error:", e)
    try:
        a = table_answer(text)
        if a:
            return a
    except Exception as e:
        print("table answer error:", e)
    try:
        a = calc_answer(text)
        if a:
            return a
    except Exception as e:
        print("calc error:", e)
    try:
        a = why_answer(text)
        if a:
            return a
    except Exception as e:
        print("why error:", e)
    if re.search(r"\b(price|high|low|open|close|range|pip|pips|move|moved|candle|"
                 r"gold|xau|xag|eur|usd|gbp|jpy|chf|aud|nzd|cad|btc|eth|oil|nas|"
                 r"us30|ustec|spx|dxy)\b", text, re.I) and "?" in text:
        try:
            a = exness_answer(text)
            if a:
                return a
        except Exception as e:
            print("exness error:", e)
    return ai(SYSTEM, [], text, None, 0, SEARCH_USERBOT, 800)

def exness_test(instr):
    lines = []
    try:
        lines.append("Gateway: " + get_gateway())
        names = get_instruments()
        lines.append(f"Instruments: {len(names)} e.g. {', '.join(names[:8])}")
        d2 = (datetime.now(TZ) + timedelta(days=1)).strftime("%Y-%m-%d")
        d1 = (datetime.now(TZ) - timedelta(days=7)).strftime("%Y-%m-%d")
        t0 = time.time()
        data = get_candles(instr, d1, d2)
        ms = int((time.time() - t0) * 1000)
        c = parse_candles(data)
        lines.append(f"{instr} candles parsed: {len(c)} ({ms} ms)")
        for x in c[-5:]:
            lines.append(f"{x[0]} O{fmt(x[1])} H{fmt(x[2])} L{fmt(x[3])} C{fmt(x[4])}")
        if not c:
            lines.append("Raw: " + json.dumps(data)[:500])
    except Exception as e:
        lines.append("Error: " + str(e)[:400])
    return "\n".join(lines)

def table_loop():
    while True:
        try:
            if EXN_KEY and EXN_PRIV and EXN_ACC:
                if time.time() - _gateway_at > 1800:
                    get_gateway(True)
                build_table()
            S.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
                  headers={"x-goog-api-key": GEMINI_KEY}, timeout=10)
            if GROQ_KEY:
                S.get("https://api.groq.com/openai/v1/models",
                      headers={"Authorization": "Bearer " + GROQ_KEY}, timeout=10)
        except Exception as e:
            print("table loop error:", e)
        time.sleep(TABLE_EVERY)

# ---------------- keep-alive web server ----------------

class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), Ping).serve_forever(),
    daemon=True).start()

client = TelegramClient(StringSession(SESSION), API_ID, API_HASH)
try:
    client2 = TelegramClient(StringSession(SESSION_2), API_ID, API_HASH) if SESSION_2 else None
except Exception as e:
    print("SESSION_STRING_2 invalid, running with account 1 only:", e, flush=True)
    client2 = None

# ---------------- saved settings ----------------

async def find_saved(cl, prefix):
    for kw in ({"search": prefix, "limit": 30}, {"limit": 500}):
        try:
            async for m in cl.iter_messages("me", **kw):
                if m.raw_text and m.raw_text.startswith(prefix):
                    return m
        except Exception:
            pass
    return None

# ---------------- Telegram data center and speed check ----------------

async def dc_report(cl, label):
    try:
        near = await cl(functions.help.GetNearestDcRequest())
        ts = []
        for _ in range(15):
            t = time.perf_counter()
            await cl(functions.help.GetNearestDcRequest())
            ts.append((time.perf_counter() - t) * 1000)
            await asyncio.sleep(0.05)
        ts.sort()
        p50 = ts[len(ts) // 2]
        p95 = ts[min(len(ts) - 1, int(len(ts) * 0.95))]
        return (f"Account {label}: account DC{near.this_dc}, nearest DC{near.nearest_dc} "
                f"({near.country}).\nRound trip to Telegram from this server: "
                f"median {p50:.0f} ms, slowest {p95:.0f} ms")
    except Exception as e:
        return f"Account {label}: DC check error: {str(e)[:200]}"

# ---------------- admin check for groups (cached) ----------------

_admins = {}
async def admin_ids(cl, chat):
    key = (id(cl), chat.id)
    ent = _admins.get(key)
    if ent and time.time() - ent[0] < 600:
        return ent[1]
    ids = set()
    ok = False
    try:
        async for u in cl.iter_participants(chat, filter=ChannelParticipantsAdmins):
            ids.add(u.id)
        ok = True
    except Exception as e:
        print("admins error:", e)
    if ok:
        _admins[key] = (time.time(), ids)
        return ids
    return ent[1] if ent else set()

async def sender_ok(cl, event, chat):
    sid = event.sender_id
    if sid is None or sid == chat.id:
        return True
    return sid in await admin_ids(cl, chat)

# ---------------- userbot factory (one per account) ----------------

loaders = []

def make_userbot(cl, label):
    st = {"routes": [], "mode": "auto", "start": 17, "end": 24, "groups": []}
    if label == "1" and _env_target:
        st["routes"] = [{"watch": w, "target": _env_target} for w in _env_watch]
    holder = {"cfg": None}
    seen = set()

    def is_active():
        m = st["mode"]
        if m == "on":
            return True
        if m == "off":
            return False
        now = datetime.now(TZ)
        return now.weekday() == 6 and st["start"] <= now.hour < st["end"]

    def status_text():
        routes = ("\n".join(f"{i}. {r['watch']} -> {r['target']}"
                            for i, r in enumerate(st["routes"], 1)) if st["routes"] else "none")
        return (f"Account {label}\n"
                f"Routes (watching -> target):\n{routes}\n"
                f"Groups (comment first, admin questions): {', '.join(st['groups']) or 'none'}\n"
                f"Mode: {st['mode']} (auto = Sunday {st['start']}:00-{st['end']}:00)\n"
                f"Answering now: {'YES' if is_active() else 'NO'}")

    async def load():
        m = await find_saved(cl, "CONFIG:")
        if not m:
            return
        try:
            data = json.loads(m.raw_text[7:])
        except Exception:
            return
        if "routes" in data:
            st["routes"] = data["routes"]
        elif data.get("target"):
            st["routes"] = [{"watch": norm(a), "target": norm(data["target"])}
                            for a in data.get("allowed", [])]
        for k in ("mode", "start", "end", "groups"):
            if k in data:
                st[k] = data[k]
        if not st["groups"] and data.get("comment"):
            st["groups"] = list(data["comment"])
        holder["cfg"] = m

    async def save():
        txt = "CONFIG:" + json.dumps(st)
        if holder["cfg"]:
            try:
                await holder["cfg"].edit(txt)
                return
            except Exception as e:
                if "not modified" in str(e).lower():
                    return
        holder["cfg"] = await cl.send_message("me", txt)

    loaders.append(load)

    @cl.on(events.NewMessage(chats="me"))
    async def commands(event):
        t = (event.raw_text or "").strip()
        if not t.startswith("/"):
            return
        try:
            parts = t.split(None, 1)
            c = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            tokens = arg.replace("->", " ").replace(">", " ").replace(",", " ").split()
            if c == "/add":
                if len(tokens) != 2:
                    msg = "Use: /add watching, target\nExample: /add algotradelab, algoswingtrade"
                else:
                    w, g = norm(tokens[0]), norm(tokens[1])
                    if any(r["watch"] == w and r["target"] == g for r in st["routes"]):
                        msg = "That route already exists.\n\n" + status_text()
                    else:
                        st["routes"].append({"watch": w, "target": g})
                        await save()
                        msg = f"Added: {w} -> {g}\n\n" + status_text()
            elif c == "/remove":
                if not tokens:
                    msg = "Use: /remove watching [target]"
                else:
                    w = norm(tokens[0])
                    g = norm(tokens[1]) if len(tokens) > 1 else None
                    keep, gone = [], []
                    for r in st["routes"]:
                        if (r["watch"] == w or w in r["watch"]) and (g is None or r["target"] == g):
                            gone.append(f"{r['watch']} -> {r['target']}")
                        else:
                            keep.append(r)
                    st["routes"] = keep
                    await save()
                    msg = (f"Removed: {', '.join(gone)}" if gone else "Not found") + "\n\n" + status_text()
            elif c == "/addgroup":
                names = [norm(x) for x in arg.split(",") if x.strip()]
                if not names:
                    msg = "Use: /addgroup name   (a channel or its discussion group)"
                else:
                    for n in names:
                        if n not in st["groups"]:
                            st["groups"].append(n)
                    await save()
                    msg = f"Group added: {', '.join(names)}\n\n" + status_text()
            elif c == "/removegroup":
                n = norm(arg)
                if not n:
                    msg = "Use: /removegroup name"
                else:
                    keep = [g for g in st["groups"] if not (g == n or n in g)]
                    removed = len(st["groups"]) - len(keep)
                    st["groups"] = keep
                    await save()
                    msg = ("Group removed." if removed else "Group not found.") + "\n\n" + status_text()
            elif c == "/clear":
                st["routes"] = []
                await save()
                msg = "Cleared all routes.\n\n" + status_text()
            elif c == "/run":
                st["mode"] = "on"
                await save()
                msg = "Bot is RUNNING (answers any time).\n\n" + status_text()
            elif c == "/close":
                st["mode"] = "off"
                await save()
                msg = "Bot is CLOSED (no answers).\n\n" + status_text()
            elif c == "/auto":
                st["mode"] = "auto"
                await save()
                msg = "Auto mode on.\n\n" + status_text()
            elif c == "/hours":
                a, b = int(tokens[0]), int(tokens[1])
                assert 0 <= a < b <= 24
                st["start"], st["end"] = a, b
                await save()
                msg = f"Sunday window: {a}:00-{b}:00\n\n" + status_text()
            elif c == "/ready":
                bad = await asyncio.to_thread(build_table)
                msg = ready_text(bad)
            elif c == "/dc":
                msg = await dc_report(cl, label)
            elif c == "/ai":
                msg = await asyncio.to_thread(ai_test)
            elif c == "/exness":
                msg = await asyncio.to_thread(exness_test, (tokens[0] if tokens else "USTEC").upper())
            elif c == "/list":
                msg = status_text()
            else:
                msg = ("Commands: /add watching, target | /remove watching | /clear | /run | /close | "
                       "/auto | /hours 17 24 | /exness USTEC | /list | /addgroup name | "
                       "/removegroup name | /ready | /dc | /ai")
        except Exception as e:
            msg = f"Error: {e}"
        await cl.send_message("me", msg[:4000])

    @cl.on(events.NewMessage(incoming=True))
    async def handler(event):
        t0 = time.time()
        if not is_active():
            return
        if not (event.is_channel or event.is_group):
            return
        lag = t0 - event.message.date.timestamp()
        chat = event.chat or await event.get_chat()
        name = ((getattr(chat, "title", "") or "") + " " + (getattr(chat, "username", "") or "")).lower()
        is_post = bool(event.is_channel and not event.is_group)
        fwd = event.message.fwd_from
        copy_of = None
        if event.is_group and fwd and getattr(fwd, "channel_post", None):
            copy_of = (getattr(getattr(fwd, "from_id", None), "channel_id", None), fwd.channel_post)
        key = (chat.id, event.id) if is_post else copy_of
        human_group = bool(event.is_group and copy_of is None)

        do_comment = bool(st["groups"] and any(g in name for g in st["groups"]))
        targets = []
        for r in st["routes"]:
            if r["watch"] in name and r["target"] not in targets:
                targets.append(r["target"])
        do_targets = bool(targets)
        if not do_comment and not do_targets:
            return
        if human_group and do_comment and not await sender_ok(cl, event, chat):
            do_comment = False
            if not do_targets:
                return

        marks = []
        if key is not None:
            if len(seen) > 4000:
                seen.clear()
            if do_comment:
                if (key, "c") in seen:
                    do_comment = False
                else:
                    seen.add((key, "c"))
                    marks.append((key, "c"))
            if do_targets:
                if (key, "t") in seen:
                    do_targets = False
                else:
                    seen.add((key, "t"))
                    marks.append((key, "t"))
        if not do_comment and not do_targets:
            return

        def release():
            for m in marks:
                seen.discard(m)

        text = event.raw_text or ""
        img = await get_image(event)
        q = text
        if img[0]:
            ex = await asyncio.to_thread(ai, "You extract text from images.", [], EXTRACT,
                                         img, 0, False, 300)
            if ex and "NO_QUESTION" not in ex:
                q = ex.strip()
            elif "?" not in text:
                release()
                return
        if "?" not in q:
            release()
            return

        answer = await asyncio.to_thread(answer_question, q)
        if not answer:
            release()
            return

        jobs = []
        if do_comment:
            if is_post:
                jobs.append(cl.send_message(chat, answer[:4000], comment_to=event.id))
            else:
                jobs.append(event.reply(answer[:4000]))
        if do_targets:
            for g in targets:
                jobs.append(cl.send_message(g, answer[:4000]))
        res = await asyncio.gather(*jobs, return_exceptions=True)
        if do_comment and isinstance(res[0], Exception):
            print("comment error:", res[0])
            if key is not None:
                seen.discard((key, "c"))
        for r in res[1 if do_comment else 0:]:
            if isinstance(r, Exception):
                print("send error:", r)
        ms = int((time.time() - t0) * 1000)
        print(f"answered in {ms} ms, post age at start {lag:.1f}s: {answer[:40]}")
        asyncio.create_task(cl.send_message(
            "me", f"⏱ {name.strip()[:30]}: {ms} ms (post was {lag:.1f}s old when I saw it) -> {answer[:60]}"))

make_userbot(client, "1")
if client2:
    make_userbot(client2, "2")

async def main():
    await client.start()
    me = await client.get_me()
    print("Account 1 logged in as:", me.first_name, flush=True)
    ok2 = False
    if client2:
        try:
            await client2.start()
            me2 = await client2.get_me()
            print("Account 2 logged in as:", me2.first_name, flush=True)
            ok2 = True
        except Exception as e:
            print("account 2 failed to start:", e, flush=True)
    for ld in loaders:
        try:
            await ld()
        except Exception as e:
            print("load error:", e)
    threading.Thread(target=table_loop, daemon=True).start()
    if ok2:
        await asyncio.gather(client.run_until_disconnected(),
                             client2.run_until_disconnected())
    else:
        await client.run_until_disconnected()

loop.run_until_complete(main())
