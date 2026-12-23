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

_GL = [
    (["drawdown"], "Drawdown is the drop from an account's peak value to its lowest point afterwards, usually shown as a percentage."),
    (["max drawdown", "maximum drawdown"], "Max drawdown is the largest peak-to-trough fall in account value over a period, shown as a percentage."),
    (["pip", "pips"], "A pip is the smallest standard price move in a forex pair: 0.0001 for most pairs, 0.01 for JPY pairs."),
    (["lot", "lots", "lot size"], "A lot is the trade size. 1 standard lot is 100,000 units of the base currency, 0.1 is a mini lot and 0.01 is a micro lot."),
    (["leverage"], "Leverage lets you control a bigger position with less money. At 1:100, $1 controls $100. It multiplies both profits and losses."),
    (["margin"], "Margin is the deposit your broker holds to keep your leveraged trades open."),
    (["margin call"], "A margin call is a broker warning that your equity is too low to keep positions open. If it keeps falling, trades are closed automatically (stop out)."),
    (["equity"], "Equity is your account balance plus or minus the profit or loss on your open trades."),
    (["spread"], "The spread is the gap between the buy (ask) and sell (bid) price. It is the built-in cost of a trade."),
    (["slippage"], "Slippage is when an order fills at a different price than requested, usually in fast or thin markets."),
    (["stop loss", "sl"], "A stop loss is an order that closes a trade automatically at a set price to limit your loss."),
    (["take profit", "tp"], "A take profit is an order that closes a trade automatically at a set price to lock in profit."),
    (["risk reward", "risk reward ratio", "risk to reward", "rr", "r r"], "Risk-reward ratio compares what you risk to what you aim to make. Risking $1 to make $3 is 1:3."),
    (["win rate", "winrate"], "Win rate is the percentage of trades that end in profit. It only means something together with average win and loss size."),
    (["scalping"], "Scalping is very short-term trading, holding for seconds to minutes to take small profits."),
    (["day trading"], "Day trading means opening and closing trades within the same day."),
    (["swing trading"], "Swing trading means holding trades for days to weeks to catch bigger price swings."),
    (["bullish", "bull"], "Bullish means expecting prices to rise."),
    (["bearish", "bear"], "Bearish means expecting prices to fall."),
    (["bull market"], "A bull market is a long period of rising prices."),
    (["bear market"], "A bear market is a long period of falling prices, often defined as a drop of 20% or more."),
    (["liquidity"], "Liquidity is how easily something can be bought or sold without moving its price much."),
    (["volatility"], "Volatility is how much and how fast a price moves."),
    (["fomo"], "FOMO is fear of missing out: entering a trade late because you are afraid to miss a move."),
    (["hedging", "hedge"], "Hedging means opening an offsetting position to reduce the risk of another one."),
    (["long", "going long", "long position"], "Going long means buying, expecting the price to rise."),
    (["short", "going short", "short position", "short selling"], "Going short means selling, expecting the price to fall."),
    (["support"], "Support is a price level where falling prices tend to stop and bounce."),
    (["resistance"], "Resistance is a price level where rising prices tend to stop and turn down."),
    (["breakeven", "break even"], "Breakeven is the point where a trade makes neither profit nor loss."),
    (["candlestick", "candle"], "A candlestick shows one period's open, high, low and close price in a single bar."),
    (["market order"], "A market order buys or sells immediately at the current price."),
    (["limit order"], "A limit order buys or sells only at the price you set, or better."),
    (["dca", "dollar cost averaging"], "Dollar-cost averaging means buying a fixed amount at regular intervals regardless of price."),
    (["halving", "bitcoin halving", "btc halving"], "Bitcoin halving cuts the mining reward in half about every four years (every 210,000 blocks), slowing new supply."),
    (["market cap", "market capitalization"], "Market cap is the price of one coin or share times the circulating supply."),
]
GLOSSARY = {}
for _keys, _txt in _GL:
    for _k in _keys:
        GLOSSARY[_k] = _txt
GL_RE = re.compile(
    r"^(?:what(?:'s| is| are| does|s)?|define|explain|meaning of)\s+(?:an? |the )?("
    + "|".join(re.escape(k) for k in sorted(GLOSSARY, key=len, reverse=True))
    + r")(?:\s+mean|\s+in trading|\s+in forex)?$", re.I)

def glossary_answer(text):
    first = (text.strip().splitlines() or [""])[0].replace("\u2019", "'").lower()
    t = re.sub(r"[^\w\s']", " ", first)
    t = re.sub(r"\s+", " ", t).strip()
    m = GL_RE.match(t)
    return GLOSSARY.get(m.group(1)) if m else None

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
