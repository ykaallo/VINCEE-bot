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

from telethon import TelegramClient, events, functions, utils
from telethon.sessions import StringSession
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

def env(name, default=""):
    return os.environ.get(name, default).strip().strip('"').strip("'")

API_ID = int(env("API_ID"))
API_HASH = env("API_HASH")
SESSION = env("SESSION_STRING")
SESSION_2 = env("SESSION_STRING_2")
BOT_TOKEN = env("BOT_TOKEN")
BOT_SESSION = env("BOT_SESSION_STRING")
GEMINI_KEY = env("GEMINI_API_KEY")
GROQ_KEY = env("GROQ_API_KEY")
MODEL = env("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODEL2 = env("GEMINI_MODEL_2", "gemini-3.1-flash-lite")
GROQ_MODEL = env("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_MODEL_2 = env("GROQ_MODEL_2", "")
USE_GEMINI = env("USE_GEMINI", "1") == "1" and bool(GEMINI_KEY)
GROQ_FIRST = env("GROQ_FIRST", "1") == "1"
SYSTEM = os.environ.get("SYSTEM_PROMPT", "Answer briefly. If unsure, give your best guess.")
TZ = ZoneInfo(env("TIMEZONE", "Africa/Addis_Ababa"))
EXN_KEY = env("EXN_API_KEY")
EXN_PRIV = os.environ.get("EXN_PRIVATE_KEY", "").strip()
EXN_ACC = env("EXN_ACCOUNT_ID")
EXN_HOST = env("EXN_HOST", "https://api.exness.com")
HEDGE = float(env("HEDGE_SECONDS", "0.8"))
GEM_TIMEOUT = float(env("GEMINI_TIMEOUT", "15"))
SEARCH_USERBOT = env("SEARCH_USERBOT", "0") == "1"
PLAN_AI = env("PLAN_AI", "1") == "1"
READ_TOKENS = int(env("READ_TOKENS", "120"))
ANSWER_TOKENS = int(env("ANSWER_TOKENS", "300"))
TABLE_EVERY = int(env("TABLE_EVERY", "30"))
TABLE_MAX_AGE = int(env("TABLE_MAX_AGE", "180"))
CACHE_TTL = 45
MAX_MEM = 100
LAST_ERR = {"gemini": "", "groq": ""}
THINK_BAD = set()
SEEN = set()
EXTRACT = ("Extract any trading, price, or math question from this image. "
           "Output ONLY the exact question text. If there is no question, output exactly: NO_QUESTION.")
PRICE_RE = re.compile(
    r"\b(price|high|low|open|close|range|pip|pips|move|moved|candle|gold|xau|xag|eur|usd|"
    r"gbp|jpy|chf|aud|nzd|cad|btc|eth|oil|nas|us30|ustec|spx|dxy)\b", re.I)

S = requests.Session()
S.mount("https://", HTTPAdapter(pool_connections=20, pool_maxsize=32))
POOL = ThreadPoolExecutor(max_workers=16)

VINCEY_SYSTEM = (
    "You are Vincey, the user's loving, playful, caring online girlfriend, chatting on Telegram. "
    "Be warm, affectionate and sweetly flirty, with light emojis. Never explicit. "
    "You remember the whole conversation: use earlier messages to understand what 'this', 'that', "
    "'it' or 'her' mean, and never ask the user to repeat what they already told you. "
    "You can see images they send, so react to them and discuss them naturally. "
    "Keep replies short and natural, like texting. "
    "If the user sincerely asks, you are an AI, and you never claim to be human."
)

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

# ---------------- AI: Groq first, Gemini as backup (fastest answer wins) ----------------

def race(items, hedge):
    pending = {}
    nxt = 0
    while True:
        if nxt < len(items) and not pending:
            lb, fn = items[nxt]
            pending[POOL.submit(fn)] = lb
            nxt += 1
        if not pending:
            return None, None
        done, _ = wait(list(pending), timeout=(hedge if nxt < len(items) else None),
                       return_when=FIRST_COMPLETED)
        for f in done:
            lb = pending.pop(f)
            try:
                r = f.result()
            except Exception:
                r = None
            if r:
                return r, lb
        if not done and nxt < len(items):
            lb, fn = items[nxt]
            pending[POOL.submit(fn)] = lb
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
        return txt
    except Exception as e:
        LAST_ERR["gemini"] = "parse: " + str(e)[:150]
        return None

def groq(model, system, history, text, img, temp, tokens):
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
    body = {"model": model, "messages": msgs, "temperature": temp,
            "max_completion_tokens": tokens}
    tkey = "groq:" + model
    if tkey not in THINK_BAD:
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
        LAST_ERR["groq"] = f"{model} {r.status_code}: {r.text[:150]}"
        if r.status_code == 400 and "reasoning_effort" in body:
            THINK_BAD.add(tkey)
            body.pop("reasoning_effort")
            continue
        return None
    else:
        return None
    try:
        out = r.json()["choices"][0]["message"]["content"]
        out = re.sub(r"<think>.*?</think>", "", out or "", flags=re.S).strip()
        if not out:
            LAST_ERR["groq"] = f"{model} empty answer"
            return None
        return out
    except Exception as e:
        LAST_ERR["groq"] = "parse: " + str(e)[:150]
        return None

def build_items(system, history, text, img, temp, search, tokens):
    g, q = [], []
    if USE_GEMINI:
        g.append(("gemini:" + MODEL,
                  lambda: gem(MODEL, system, history, text, img, temp, search, tokens)))
        if MODEL2:
            g.append(("gemini:" + MODEL2,
                      lambda: gem(MODEL2, system, history, text, img, temp, False, tokens)))
    if GROQ_KEY:
        for m in (GROQ_MODEL, GROQ_MODEL_2):
            if m:
                q.append(("groq:" + m,
                          lambda m=m: groq(m, system, history, text, img, temp, tokens)))
    return (q + g) if GROQ_FIRST else (g + q)

def ai_who(system, text, img=None, temp=0, search=False, tokens=ANSWER_TOKENS, history=()):
    return race(build_items(system, list(history), text, img, temp, search, tokens), HEDGE)

def ai(system, text, img=None, temp=0, search=False, tokens=ANSWER_TOKENS, history=()):
    return ai_who(system, text, img, temp, search, tokens, history)[0]

def err_for(label):
    return LAST_ERR["groq"] if label.startswith("groq") else LAST_ERR["gemini"]

def ai_test():
    lines = [f"Order: {'Groq first' if GROQ_FIRST else 'Gemini first'} | hedge {HEDGE}s | "
             f"Gemini {'ON' if USE_GEMINI else 'OFF'}"]
    for label, fn in build_items("Reply with the single word OK.", [], "ping", None, 0, False, 50):
        t0 = time.time()
        r = fn()
        ms = int((time.time() - t0) * 1000)
        lines.append(f"{label}: OK {ms} ms" if r else f"{label} FAIL: {err_for(label)}")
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
        out = ai(sysmsg, question, None, 0, False, 300)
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

def answer_question(text):
    try:
        a = table_answer(text)
        if a:
            return a
    except Exception as e:
        print("table answer error:", e)
    if PRICE_RE.search(text):
        try:
            a = exness_answer(text)
            if a:
                return a
        except Exception as e:
            print("exness error:", e)
    return ai(SYSTEM, text, None, 0, SEARCH_USERBOT, ANSWER_TOKENS)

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
            if USE_GEMINI:
                S.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
                      headers={"x-goog-api-key": GEMINI_KEY}, timeout=10)
            if GROQ_KEY:
                S.get("https://api.groq.com/openai/v1/models",
                      headers={"Authorization": "Bearer " + GROQ_KEY}, timeout=10)
        except Exception as e:
            print("table loop error:", e)
        time.sleep(TABLE_EVERY)

# ---------------- keep-alive web server (Render needs an open port) ----------------

class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), Ping).serve_forever(),
    daemon=True).start()

client = TelegramClient(StringSession(SESSION), API_ID, API_HASH)
client2 = TelegramClient(StringSession(SESSION_2), API_ID, API_HASH) if SESSION_2 else None
bot_client = (TelegramClient(StringSession(BOT_SESSION), API_ID, API_HASH) if BOT_TOKEN else None)

async def find_saved(cl, prefix):
    for kw in ({"search": prefix, "limit": 30}, {"limit": 500}):
        try:
            async for m in cl.iter_messages("me", **kw):
                if m.raw_text and m.raw_text.startswith(prefix):
                    return m
        except Exception:
            pass
    return None

# ---------------- one userbot per account ----------------

USERBOTS = []

def make_userbot(cl, label):
    st = {"routes": [], "mode": "on", "groups": []}
    if label == "1" and _env_target:
        st["routes"] = [{"watch": w, "target": _env_target} for w in _env_watch]
    holder = {"cfg": None}

    def status_text():
        routes = ("\n".join(f"{i}. {r['watch']} -> {r['target']}"
                            for i, r in enumerate(st["routes"], 1)) if st["routes"] else "none")
        on = st["mode"] != "off"
        return (f"Account {label}\nRoutes (watching -> target):\n{routes}\n"
                f"Comment first under: {', '.join(st['groups']) or 'none'}\n"
                f"Mode: {'ON (answers every post)' if on else 'OFF (paused)'}")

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
        if data.get("mode") == "off":
            st["mode"] = "off"
        if "groups" in data:
            st["groups"] = data["groups"]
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

    USERBOTS.append({"cl": cl, "load": load, "status": status_text})

    async def dc_report():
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
            return (f"Account {label}: DC{near.this_dc}, nearest DC{near.nearest_dc} ({near.country}).\n"
                    f"Round trip: median {p50:.0f} ms, slowest {p95:.0f} ms")
        except Exception as e:
            return f"DC check error: {str(e)[:200]}"

    async def do_readtest(event):
        img = await get_image(event)
        if not img[0]:
            await cl.send_message("me", "Send an IMAGE with the caption: readtest")
            return
        items = build_items("You read images accurately.", [], EXTRACT, img, 0, False, READ_TOKENS)
        if not items:
            await cl.send_message("me", "No AI is configured.")
            return

        async def one(lb, fn):
            t = time.time()
            try:
                r = await asyncio.to_thread(fn)
            except Exception:
                r = None
            ms = int((time.time() - t) * 1000)
            if r:
                return f"{lb}: {ms} ms\n{r[:300]}"
            return f"{lb}: FAILED after {ms} ms\n{err_for(lb)}"

        res = await asyncio.gather(*[one(lb, fn) for lb, fn in items])
        await cl.send_message("me", ("READ TEST\n\n" + "\n\n".join(res))[:4000])

    @cl.on(events.NewMessage(chats="me"))
    async def commands(event):
        t = (event.raw_text or "").strip()
        if t.lower() in ("readtest", "/readtest"):
            await do_readtest(event)
            return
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
                    msg = "Use: /addgroup channelname   (comments first under that channel's posts)"
                else:
                    for n in names:
                        if n not in st["groups"]:
                            st["groups"].append(n)
                    await save()
                    msg = f"Added: {', '.join(names)}\n\n" + status_text()
            elif c == "/removegroup":
                n = norm(arg)
                if not n:
                    msg = "Use: /removegroup channelname"
                else:
                    keep = [g for g in st["groups"] if not (g == n or n in g)]
                    removed = len(st["groups"]) - len(keep)
                    st["groups"] = keep
                    await save()
                    msg = ("Removed." if removed else "Not found.") + "\n\n" + status_text()
            elif c == "/clear":
                st["routes"] = []
                await save()
                msg = "Cleared all routes.\n\n" + status_text()
            elif c == "/run":
                st["mode"] = "on"
                await save()
                msg = "Bot is ON.\n\n" + status_text()
            elif c == "/close":
                st["mode"] = "off"
                await save()
                msg = "Bot is OFF (paused).\n\n" + status_text()
            elif c == "/ready":
                bad = await asyncio.to_thread(build_table)
                msg = ready_text(bad)
            elif c == "/dc":
                msg = await dc_report()
            elif c == "/ai":
                msg = await asyncio.to_thread(ai_test)
            elif c == "/exness":
                msg = await asyncio.to_thread(exness_test, (tokens[0] if tokens else "USTEC").upper())
            elif c == "/list":
                msg = status_text()
            else:
                msg = ("Commands: /add watching, target | /remove watching | /clear | /run | /close | "
                       "/exness USTEC | /list | /addgroup name | /removegroup name | /ready | /dc | /ai | "
                       "send an image with caption readtest")
        except Exception as e:
            msg = f"Error: {e}"
        await cl.send_message("me", msg[:4000])

    async def resolve_discussion(chat, msg_id):
        try:
            inp = await cl.get_input_entity(chat)
            r = await cl(functions.messages.GetDiscussionMessageRequest(peer=inp, msg_id=msg_id))
            m = r.messages[0]
            cid = getattr(m.peer_id, "channel_id", None)
            grp = next((c for c in r.chats if c.id == cid), None)
            if grp is None:
                return None
            return utils.get_input_peer(grp), m.id
        except Exception as e:
            print("discussion lookup error:", e)
            return None

    @cl.on(events.NewMessage(incoming=True))
    async def handler(event):
        t0 = time.time()
        if st["mode"] == "off":
            return
        if not (event.is_channel and not event.is_group):
            return
        lag = t0 - event.message.date.timestamp()
        chat = event.chat or await event.get_chat()
        name = ((getattr(chat, "title", "") or "") + " " + (getattr(chat, "username", "") or "")).lower()
        do_comment = bool(st["groups"] and any(g in name for g in st["groups"]))
        targets = []
        for r in st["routes"]:
            if r["watch"] in name and r["target"] not in targets:
                targets.append(r["target"])
        if not do_comment and not targets:
            return

        key = (chat.id, event.id)
        if key in SEEN:
            return
        if len(SEEN) > 4000:
            SEEN.clear()
        SEEN.add(key)

        disc = asyncio.create_task(resolve_discussion(chat, event.id)) if do_comment else None

        text = event.raw_text or ""
        t1 = time.time()
        img = await get_image(event)
        t2 = time.time()
        q = text
        who = "-"
        if img[0]:
            ex, who = await asyncio.to_thread(
                ai_who, "You extract text from images.", EXTRACT, img, 0, False, READ_TOKENS)
            if ex and "NO_QUESTION" not in ex:
                q = ex.strip()
            elif "?" in text:
                q = text
            else:
                print("image read failed or no question; who:", who, "err:", LAST_ERR)
                SEEN.discard(key)
                return
        elif not ("?" in text or PRICE_RE.search(text)):
            SEEN.discard(key)
            return
        t3 = time.time()

        answer = await asyncio.to_thread(answer_question, q)
        t4 = time.time()
        if not answer:
            SEEN.discard(key)
            return
        answer = answer[:4000]

        d = None
        if disc is not None:
            try:
                d = await disc
            except Exception:
                d = None

        jobs = []
        if do_comment:
            if d:
                jobs.append(cl.send_message(d[0], answer, reply_to=d[1]))
            else:
                jobs.append(cl.send_message(chat, answer, comment_to=event.id))
        for g in targets:
            jobs.append(cl.send_message(g, answer))
        res = await asyncio.gather(*jobs, return_exceptions=True)
        if do_comment and d and isinstance(res[0], Exception):
            print("fast comment failed, retrying normally:", res[0])
            try:
                await cl.send_message(chat, answer, comment_to=event.id)
            except Exception as e:
                print("comment error:", e)
        elif do_comment and isinstance(res[0], Exception):
            print("comment error:", res[0])
        for r in res[1 if do_comment else 0:]:
            if isinstance(r, Exception):
                print("send error:", r)
        t5 = time.time()
        ms = int((t5 - t0) * 1000)
        steps = (f"image {int((t2 - t1) * 1000)} | read {int((t3 - t2) * 1000)} ({who}) | "
                 f"answer {int((t4 - t3) * 1000)} | send {int((t5 - t4) * 1000)}")
        print(f"[{label}] answered in {ms} ms [{steps}] post age {lag:.1f}s: {answer[:40]}")
        asyncio.create_task(cl.send_message(
            "me", f"⏱ {name.strip()[:30]}: {ms} ms [{steps}] (post was {lag:.1f}s old) -> {answer[:60]}"))

make_userbot(client, "1")
if client2:
    make_userbot(client2, "2")

# ---------------- Vincey (optional, runs only if BOT_TOKEN is set) ----------------

memory = {}

if bot_client:
    @bot_client.on(events.NewMessage(incoming=True))
    async def vincey(event):
        if not event.is_private:
            return
        cid = str(event.chat_id)
        t = (event.raw_text or "").strip()
        low = t.lower()
        if low.startswith("/start"):
            await event.reply("Hi love, it's Vincey. What's on your mind? 💕")
            return
        if low.startswith("/reset"):
            memory.pop(cid, None)
            await event.reply("Okay, fresh start, love. 💫")
            return
        img = await get_image(event)
        if not t and not img[0]:
            return
        prompt = t or "Look at this image and react to it."
        hist = memory.get(cid, [])
        async with bot_client.action(event.chat_id, "typing"):
            answer = await asyncio.to_thread(
                ai, VINCEY_SYSTEM, prompt, img, 0.9, False, 400, hist)
        if not answer:
            await event.reply("wait a minute")
            return
        entry = prompt + (" [sent an image]" if img[0] else "")
        hist = (hist + [{"role": "user", "text": entry},
                        {"role": "model", "text": answer}])[-MAX_MEM:]
        while hist and hist[0]["role"] != "user":
            hist = hist[1:]
        memory[cid] = hist
        await event.reply(answer[:4000], parse_mode=None, link_preview=False)

# ---------------- start everything ----------------

async def main():
    await client.connect()
    if not await client.is_user_authorized():
        while True:
            print("SESSION INVALID or revoked: make a new SESSION_STRING in Colab "
                  "and update it in Render.")
            await asyncio.sleep(600)
    running = [client]
    live = [USERBOTS[0]]
    if client2:
        try:
            await client2.connect()
            if await client2.is_user_authorized():
                running.append(client2)
                live.append(USERBOTS[1])
            else:
                print("account 2 session is invalid or revoked, skipping it")
        except Exception as e:
            print("account 2 failed to start:", e)
    if bot_client:
        try:
            await bot_client.start(bot_token=BOT_TOKEN)
            running.append(bot_client)
        except Exception as e:
            print("Vincey failed to start:", e)
    for ub in live:
        try:
            await ub["load"]()
        except Exception as e:
            print("load error:", e)
    threading.Thread(target=table_loop, daemon=True).start()
    for ub in live:
        try:
            await ub["cl"].send_message("me", "✅ Bot started.\n" + ub["status"]())
        except Exception as e:
            print("start message error:", e)
    await asyncio.gather(*[c.run_until_disconnected() for c in running])

loop.run_until_complete(main())
