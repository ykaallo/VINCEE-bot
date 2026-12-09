import os, io, re, json, time, base64, hashlib, asyncio, threading, requests
from datetime import datetime, timedelta
from urllib.parse import urlencode, quote
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, HTTPServer

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

from telethon import TelegramClient, events
from telethon.sessions import StringSession
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
SESSION = os.environ["SESSION_STRING"]
SESSION_2 = os.environ.get("SESSION_STRING_2", "").strip()
BOT_TOKEN = os.environ["BOT_TOKEN"]
BOT_SESSION = os.environ.get("BOT_SESSION_STRING", "")
GEMINI_KEY = os.environ["GEMINI_API_KEY"].strip()
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b").strip()
SYSTEM = os.environ.get("SYSTEM_PROMPT", "Answer briefly. If unsure, give your best guess.")
TZ = ZoneInfo(os.environ.get("TIMEZONE", "Africa/Addis_Ababa"))
EXN_KEY = os.environ.get("EXN_API_KEY", "").strip()
EXN_PRIV = os.environ.get("EXN_PRIVATE_KEY", "").strip()
EXN_ACC = os.environ.get("EXN_ACCOUNT_ID", "").strip()
EXN_HOST = os.environ.get("EXN_HOST", "https://api.exness.com").strip()
MAX_MEM = 100
UA = {"User-Agent": "VinceyBot/1.0 (telegram bot)"}
WANT_IMG = re.compile(
    r"\b(image|images|picture|pictures|pic|pics|photo|photos|look like|looks like|show me)\b", re.I)
LAST_ERR = {"gemini": "", "groq": ""}

VINCEY_SYSTEM = (
    "You are Vincey, the user's loving, playful, caring online girlfriend, chatting on Telegram. "
    "Be warm, affectionate and sweetly flirty, with light emojis. Never explicit. "
    "You remember the whole conversation: use earlier messages to understand what 'this', 'that', "
    "'it' or 'her' mean, and never ask the user to repeat what they already told you. "
    "You can see images they send, so react to them and discuss them naturally. "
    "The app automatically attaches real clickable links and web pictures to your replies when "
    "they are useful, so never say you cannot show pictures or links, and never write links "
    "yourself. Keep replies short and natural, like texting. "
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

mem_msg = None
mem_dirty = False
memory = {}

def touch():
    global mem_dirty
    mem_dirty = True

# ---------------- AI (Gemini first, Groq as backup) ----------------

def gemini_full(system, history, text, img, temp, search):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    contents = [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history]
    parts = [{"text": text}]
    if img and img[0]:
        parts.append({"inline_data": {"mime_type": img[1], "data": base64.b64encode(img[0]).decode()}})
    contents.append({"role": "user", "parts": parts})
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {"temperature": temp},
    }
    if search:
        body["tools"] = [{"google_search": {}}]
    h = {"x-goog-api-key": GEMINI_KEY}
    try:
        r = requests.post(url, headers=h, json=body, timeout=30)
        if r.status_code != 200 and "tools" in body:
            LAST_ERR["gemini"] = f"{r.status_code} with search: {r.text[:150]}"
            body.pop("tools")
            r = requests.post(url, headers=h, json=body, timeout=30)
        if r.status_code != 200:
            LAST_ERR["gemini"] = f"{r.status_code}: {r.text[:200]}"
            print("gemini error:", LAST_ERR["gemini"])
            return None, []
        cand = r.json()["candidates"][0]
        ps = (cand.get("content") or {}).get("parts") or []
        txt = "".join(p.get("text", "") for p in ps if not p.get("thought")).strip()
        if not txt:
            LAST_ERR["gemini"] = "empty answer, finish: " + str(cand.get("finishReason"))
            print("gemini error:", LAST_ERR["gemini"])
            return None, []
        links = []
        chunks = (cand.get("groundingMetadata") or {}).get("groundingChunks") or []
        for ch in chunks:
            w = ch.get("web") or {}
            u = w.get("uri")
            if u and u not in [x[1] for x in links]:
                links.append((w.get("title") or "source", u))
        LAST_ERR["gemini"] = ""
        return txt, links[:3]
    except Exception as e:
        LAST_ERR["gemini"] = "exception: " + str(e)[:200]
        print("gemini error:", LAST_ERR["gemini"])
        return None, []

def call_gemini(system, history, text, img, temp, search):
    return gemini_full(system, history, text, img, temp, search)[0]

def call_groq(system, history, text, img, temp):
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
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer " + GROQ_KEY},
            json={"model": GROQ_MODEL, "messages": msgs, "temperature": temp},
            timeout=30)
        if r.status_code != 200:
            LAST_ERR["groq"] = f"{r.status_code}: {r.text[:200]}"
            print("groq error:", LAST_ERR["groq"])
            return None
        out = r.json()["choices"][0]["message"]["content"]
        out = re.sub(r"<think>.*?</think>", "", out or "", flags=re.S).strip()
        if not out:
            LAST_ERR["groq"] = "empty answer"
            return None
        LAST_ERR["groq"] = ""
        return out
    except Exception as e:
        LAST_ERR["groq"] = "exception: " + str(e)[:200]
        print("groq error:", LAST_ERR["groq"])
        return None

def ai(system, history, text, img=None, temp=0, search=True):
    return (call_gemini(system, history, text, img, temp, search)
            or call_groq(system, history, text, img, temp))

def ai_full(system, history, text, img=None, temp=0, search=True):
    t, links = gemini_full(system, history, text, img, temp, search)
    if t:
        return t, links
    return call_groq(system, history, text, img, temp), []

def ai_test():
    lines = [f"Gemini model: {MODEL}", f"Groq: key {'set' if GROQ_KEY else 'MISSING'}, model {GROQ_MODEL}"]
    t, _ = gemini_full("Reply with the single word OK.", [], "ping", None, 0, False)
    lines.append("Gemini plain: OK" if t else "Gemini plain FAIL: " + LAST_ERR["gemini"])
    t, _ = gemini_full("Reply with the single word OK.", [], "ping", None, 0, True)
    lines.append("Gemini + search: OK" if t else "Gemini + search FAIL: " + LAST_ERR["gemini"])
    g = call_groq("Reply with the single word OK.", [], "ping", None, 0)
    lines.append("Groq: OK" if g else "Groq FAIL: " + LAST_ERR["groq"])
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

# ---------------- web pictures (Wikipedia) ----------------

def wiki_image(term):
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "generator": "search", "gsrsearch": term, "gsrlimit": 5,
            "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 900,
            "format": "json"}, headers=UA, timeout=20)
        pages = (r.json().get("query") or {}).get("pages") or {}
        for p in sorted(pages.values(), key=lambda x: x.get("index", 99)):
            th = p.get("thumbnail") or {}
            if th.get("source"):
                im = requests.get(th["source"], headers=UA, timeout=30)
                if im.status_code == 200 and len(im.content) < 9000000:
                    title = p["title"]
                    page = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
                    return im.content, title, page
    except Exception as e:
        print("wiki error:", e)
    return None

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
    return requests.get(host.rstrip("/") + path, headers=headers, timeout=30)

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
def get_gateway():
    global _gateway, _gateway_at
    if _gateway and time.time() - _gateway_at < 3600:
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
def get_instruments():
    global _instr, _instr_at
    if _instr and time.time() - _instr_at < 3600:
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

def fmt(x):
    return f"{x:.5f}".rstrip("0").rstrip(".")

VALID_METRICS = {"low", "high", "open", "close", "range", "move"}

METRIC_WORDS = [
    (re.compile(r"\b(low|lowest|bottom)\b", re.I), "low"),
    (re.compile(r"\b(high|highest|top)\b", re.I), "high"),
    (re.compile(r"\b(open|opened|opening)\b", re.I), "open"),
    (re.compile(r"\b(close|closed|closing)\b", re.I), "close"),
    (re.compile(r"\b(range|span)\b", re.I), "range"),
    (re.compile(r"\b(move|moved|movement|change|changed|pip|pips)\b", re.I), "move"),
]

PIP_SIZES = {"XAUUSD": 0.1, "XAGUSD": 0.001}
ALIASES = {
    "US TECH 100": "USTEC",
    "US100": "USTEC",
    "NAS100": "USTEC",
    "US TECH": "USTEC",
    "US500": "SPX500",
    "GOLD": "XAUUSD",
    "SILVER": "XAGUSD"
}
PAIR_RE = re.compile(r"\b(US\s*Tech\s*100|US\s*100|USTEC|NAS100|US30|SPX500|XAUUSD|XAGUSD|BTCUSD|ETHUSD|[A-Z]{3,5}USD|[A-Z]{6})\b", re.I)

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
        cand = m.group(1).upper()
        if cand in ALIASES:
            cand = ALIASES[cand]
        elif cand.replace(" ", "") in ALIASES:
            cand = ALIASES[cand.replace(" ", "")]

        if cand in names:
            inst = cand
            break

        for n in names:
            if n.upper().startswith(cand):
                inst = n
                break
        if inst:
            break

    if not inst:
        return None

    now = datetime.now(TZ)
    low = text.lower()
    if "today" in low:
        d1 = d2 = now
    elif "yesterday" in low:
        d1 = d2 = now - timedelta(days=1)
    elif "this week" in low or "last week" in low:
        days = now.weekday() + 1
        monday = now - timedelta(days=days - 1)
        if "last week" in low:
            monday -= timedelta(days=7)
        friday = monday + timedelta(days=4)
        d1 = monday
        d2 = now if now.weekday() < 5 else friday
    else:
        return None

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

    if plan is None:
        now = datetime.now(TZ)
        sysmsg = (PLAN_SYSTEM.replace("{date}", now.strftime("%Y-%m-%d"))
                  .replace("{weekday}", now.strftime("%A"))
                  .replace("{list}", ", ".join(names[:400]) or "unknown"))
        out = ai(sysmsg, [], question, None, 0, False)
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
        c = parse_candles(get_candles(inst, d1.strftime("%Y-%m-%d"), end_excl))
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

PRICE_HINT = re.compile(
    r"\b(price|high|low|open|close|range|pip|pips|move|moved|candle|"
    r"gold|xau|xag|eur|usd|gbp|jpy|chf|aud|nzd|cad|"
    r"btc|eth|oil|nas|us30|ustec|spx|dxy)\b", re.I)

def looks_like_price_question(t):
    return bool(PRICE_HINT.search(t)) and "?" in t

def answer_question(text):
    if looks_like_price_question(text):
        try:
            a = exness_answer(text)
            if a:
                return a
        except Exception as e:
            print("exness error:", e)
    return ai(SYSTEM, [], text, None, 0)

def exness_test(instr):
    lines = []
    try:
        lines.append("Gateway: " + get_gateway())
        names = get_instruments()
        lines.append(f"Instruments: {len(names)} e.g. {', '.join(names[:8])}")
        d2 = (datetime.now(TZ) + timedelta(days=1)).strftime("%Y-%m-%d")
        d1 = (datetime.now(TZ) - timedelta(days=7)).strftime("%Y-%m-%d")
        data = get_candles(instr, d1, d2)
        c = parse_candles(data)
        lines.append(f"{instr} candles parsed: {len(c)}")
        for x in c[-5:]:
            lines.append(f"{x[0]} O{fmt(x[1])} H{fmt(x[2])} L{fmt(x[3])} C{fmt(x[4])}")
        if not c:
            lines.append("Raw: " + json.dumps(data)[:500])
    except Exception as e:
        lines.append("Error: " + str(e)[:400])
    return "\n".join(lines)

# ---------------- keep-alive web server ----------------

class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), Ping).serve_forever(),
    daemon=True).start()

client = TelegramClient(StringSession(SESSION), API_ID, API_HASH)
client2 = TelegramClient(StringSession(SESSION_2), API_ID, API_HASH) if SESSION_2 else None
bot_client = TelegramClient(StringSession(BOT_SESSION), API_ID, API_HASH)

# ---------------- saved settings and memory ----------------

async def find_saved(cl, prefix):
    for kw in ({"search": prefix, "limit": 30}, {"limit": 500}):
        try:
            async for m in cl.iter_messages("me", **kw):
                if m.raw_text and m.raw_text.startswith(prefix):
                    return m
        except Exception:
            pass
    return None

async def load_memory():
    global mem_msg
    m = await find_saved(client, "MEMORY:")
    if m and m.file:
        try:
            data = await m.download_media(bytes)
            memory.update(json.loads(data.decode()))
            mem_msg = m
        except Exception:
            pass

async def save_memory():
    global mem_msg
    f = io.BytesIO(json.dumps(memory).encode())
    f.name = "memory.json"
    new = await client.send_file("me", f, caption="MEMORY: do not delete")
    if mem_msg:
        try:
            await mem_msg.delete()
        except Exception:
            pass
    mem_msg = new

async def memory_saver():
    global mem_dirty
    while True:
        await asyncio.sleep(60)
        if mem_dirty:
            mem_dirty = False
            try:
                await save_memory()
            except Exception:
                mem_dirty = True

def trim(hist):
    hist = hist[-MAX_MEM:]
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    return hist

# ---------------- userbot factory (one per account) ----------------

loaders = []

def make_userbot(cl, label):
    st = {"routes": [], "mode": "auto", "start": 17, "end": 24, "comment": []}
    if label == "1" and _env_target:
        st["routes"] = [{"watch": w, "target": _env_target} for w in _env_watch]
    holder = {"cfg": None}

    def is_active():
        m = st["mode"]
        if m == "on":
            return True
        if m == "off":
            return False
        now = datetime.now(TZ)
        return now.weekday() == 6 and st["start"] <= now.hour < st["end"]

    def status_text():
        if st["routes"]:
            routes = "\n".join(f"{i}. {r['watch']} -> {r['target']}"
                               for i, r in enumerate(st["routes"], 1))
        else:
            routes = "none"
        return (f"Account {label}\n"
                f"Routes (watching -> target):\n{routes}\n"
                f"First-comment groups: {', '.join(st['comment']) or 'none'}\n"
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
        for k in ("mode", "start", "end", "comment"):
            if k in data:
                st[k] = data[k]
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
            elif c == "/comment":
                if not arg:
                    msg = "Use: /comment groupname   (or /comment off)"
                elif arg.lower() == "off":
                    st["comment"] = []
                    await save()
                    msg = "First-comment mode off.\n\n" + status_text()
                else:
                    n = norm(arg)
                    if n not in st["comment"]:
                        st["comment"].append(n)
                    await save()
                    msg = f"Will comment first in: {n}\n\n" + status_text()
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
            elif c == "/ai":
                msg = await asyncio.to_thread(ai_test)
            elif c == "/exness":
                msg = await asyncio.to_thread(exness_test, (tokens[0] if tokens else "USTEC").upper())
            elif c == "/list":
                msg = status_text()
            else:
                msg = ("Commands: /add watching, target | /remove watching | /comment group | "
                       "/comment off | /clear | /run | /close | /auto | /hours 17 24 | "
                       "/ai | /exness USTEC | /list")
        except Exception as e:
            msg = f"Error: {e}"
        await cl.send_message("me", msg[:4000])

    @cl.on(events.NewMessage(incoming=True))
    async def handler(event):
        if not is_active():
            return
        if not (event.is_channel or event.is_group):
            return
        chat = await event.get_chat()
        name = ((getattr(chat, "title", "") or "") + " " + (getattr(chat, "username", "") or "")).lower()

        fwd = event.message.fwd_from
        is_post_copy = bool(event.is_group and fwd and getattr(fwd, "channel_post", None))
        reply_here = is_post_copy and any(c in name for c in st["comment"])

        targets = []
        for r in st["routes"]:
            if r["watch"] in name and r["target"] not in targets:
                targets.append(r["target"])
        if not reply_here and not targets:
            return

        text = event.raw_text or ""
        img = await get_image(event)

        if img[0]:
            extract_prompt = (
                "Extract any trading, price, or math question from this image. "
                "Output ONLY the exact question text. If there is no question, output exactly: NO_QUESTION."
            )
            extracted = await asyncio.to_thread(
                ai, "You extract text from images.", [], extract_prompt, img, 0, False)

            if extracted and "NO_QUESTION" not in extracted:
                text = (text + "\n" + extracted).strip()
            elif not text:
                return

        if "?" not in text:
            return

        answer = await asyncio.to_thread(answer_question, text)
        if not answer:
            return

        if reply_here:
            try:
                await event.reply(answer[:4000])
            except Exception as e:
                print("comment error:", e)
        for g in targets:
            try:
                await cl.send_message(g, answer[:4000])
            except Exception as e:
                print("send error:", e)

make_userbot(client, "1")
if client2:
    make_userbot(client2, "2")

# ---------------- VINCEY: the girlfriend bot ----------------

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
        touch()
        await event.reply("Okay, fresh start, love. 💫")
        return
    img = await get_image(event)
    if not t and not img[0]:
        return
    prompt = t or "Look at this image and react to it."
    hist = memory.get(cid, [])
    async with bot_client.action(event.chat_id, "typing"):
        answer, links = await asyncio.to_thread(ai_full, VINCEY_SYSTEM, hist, prompt, img, 0.9)
    if not answer:
        await event.reply("wait a minute")
        return
    entry = prompt + (" [sent an image]" if img[0] else "")
    memory[cid] = trim(hist + [{"role": "user", "text": entry},
                               {"role": "model", "text": answer}])
    touch()
    reply = answer[:3300]
    if links:
        reply += "\n\n🔗 Links:\n" + "\n".join(f"{i}. {ti}\n{u}" for i, (ti, u) in enumerate(links, 1))
    await event.reply(reply[:4000], parse_mode=None, link_preview=False)
    if t and not img[0] and WANT_IMG.search(t):
        term = await asyncio.to_thread(
            ai, "Reply with ONLY the 1 to 4 word subject to find a picture of. No other words.",
            [], t, None, 0, False)
        found = await asyncio.to_thread(wiki_image, (term or t).strip()[:80])
        if found:
            data, title, page = found
            f = io.BytesIO(data)
            f.name = "photo.jpg"
            await bot_client.send_file(event.chat_id, f, caption=f"📷 {title}\n{page}", parse_mode=None)
        else:
            await event.reply("I couldn't find a picture for that one, love. 💕")

async def main():
    await client.start()
    ok2 = False
    if client2:
        try:
            await client2.start()
            ok2 = True
        except Exception as e:
            print("account 2 failed to start:", e)
    await bot_client.start(bot_token=BOT_TOKEN)
    for ld in loaders:
        try:
            await ld()
        except Exception as e:
            print("load error:", e)
    await load_memory()
    asyncio.create_task(memory_saver())
    if ok2:
        await asyncio.gather(client.run_until_disconnected(),
                             client2.run_until_disconnected())
    else:
        await client.run_until_disconnected()

loop.run_until_complete(main())
