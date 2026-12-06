import os, io, re, json, time, base64, hashlib, asyncio, threading, requests
from datetime import datetime, timedelta
from urllib.parse import urlencode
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
BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")
IMG_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
VINCEY_LOOK = os.environ.get(
    "VINCEY_LOOK",
    "Vincey, a sweet, friendly young woman with long dark wavy hair, warm brown eyes and a "
    "gentle smile, wearing a cozy casual outfit (fully clothed), soft natural lighting, "
    "realistic digital illustration")
SYSTEM = os.environ.get(
    "SYSTEM_PROMPT",
    "Answer the question directly in 1-3 short sentences. This includes theory and definition "
    "questions about trading and forex. Never refuse or ask for clarification. "
    "If unsure, give your best guess.")
TZ = ZoneInfo(os.environ.get("TIMEZONE", "Africa/Addis_Ababa"))
EXN_KEY = os.environ.get("EXN_API_KEY", "").strip()
EXN_PRIV = os.environ.get("EXN_PRIVATE_KEY", "").strip()
EXN_ACC = os.environ.get("EXN_ACCOUNT_ID", "").strip()
EXN_HOST = os.environ.get("EXN_HOST", "https://api.exness.com").strip()
MAX_MEM = 100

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

state = {"routes": [], "mode": "auto", "start": 17, "end": 24}
_env_watch = [norm(x) for x in os.environ.get("ALLOWED_CHATS", "").split(",") if x.strip()]
_env_target = norm(os.environ.get("TARGET_CHAT", ""))
if _env_target:
    state["routes"] = [{"watch": w, "target": _env_target} for w in _env_watch]

cfg_msg = None
mem_msg = None
mem_dirty = False
memory = {}

def touch():
    global mem_dirty
    mem_dirty = True

def is_active():
    m = state["mode"]
    if m == "on":
        return True
    if m == "off":
        return False
    now = datetime.now(TZ)
    return now.weekday() == 6 and state["start"] <= now.hour < state["end"]

# ---------------- AI (Gemini first, Groq as backup) ----------------

def source_links(data, limit=3):
    try:
        chunks = data["candidates"][0]["groundingMetadata"]["groundingChunks"]
    except Exception:
        return ""
    seen, lines = set(), []
    for c in chunks:
        w = c.get("web") or {}
        u = w.get("uri")
        if u and u not in seen:
            seen.add(u)
            lines.append(f"🔗 {w.get('title') or 'Link'}: {u}")
        if len(lines) >= limit:
            break
    return ("\n\n" + "\n".join(lines)) if lines else ""

def call_gemini(system, history, text, img, temp, search, links=False):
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
    h = {"x-goog-api-key": GEMINI_KEY}
    # try with Google Search first, then again without it
    for use_search in ([True, False] if search else [False]):
        b = dict(body)
        if use_search:
            b["tools"] = [{"google_search": {}}]
        try:
            r = requests.post(url, headers=h, json=b, timeout=90)
            if r.status_code != 200:
                print(f"gemini error (search={use_search}):", r.status_code, r.text[:200])
                continue
            cands = r.json().get("candidates") or []
            ps = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            out = "".join(p.get("text", "") for p in ps if not p.get("thought")).strip()
            if out:
                return out + (source_links(r.json()) if (links and use_search) else "")
            print(f"gemini empty reply (search={use_search}):", r.text[:200])
        except Exception as e:
            print(f"gemini exception (search={use_search}):", e)
    return None

def call_groq(system, history, text, img, temp):
    if not GROQ_KEY:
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
            timeout=90)
        if r.status_code != 200:
            print("groq error:", r.status_code, r.text[:200])
            return None
        out = r.json()["choices"][0]["message"]["content"]
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        return out or None
    except Exception as e:
        print("groq exception:", e)
        return None

def ai(system, history, text, img=None, temp=0, search=True, links=False):
    return (call_gemini(system, history, text, img, temp, search, links)
            or call_groq(system, history, text, img, temp))

WANT_LINKS = re.compile(r"\b(links?|sources?|urls?|websites?|articles?)\b", re.I)
WANT_IMAGE = re.compile(
    r"\b(send|show|give|draw|generate|make|create)\b.*\b(pic|pics|picture|pictures|image|images|photo|photos|selfie|drawing)\b"
    r"|\b(image|picture|photo|pic) of\b", re.I)

WANT_YT = re.compile(r"\b(youtube|yt|video|videos|song|songs|music|clip|mv|watch)\b", re.I)

def yt_search(query):
    try:
        r = requests.get(
            "https://www.youtube.com/results?" + urlencode({"search_query": query}),
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                   "(KHTML, like Gecko) Chrome/120 Safari/537.36",
                     "Accept-Language": "en-US,en;q=0.9"},
            cookies={"CONSENT": "YES+1"}, timeout=20)
        m = re.search(r'"videoId":"([A-Za-z0-9_-]{11})"', r.text)
        if m:
            return "https://www.youtube.com/watch?v=" + m.group(1)
        print("youtube: no video found for", query)
    except Exception as e:
        print("youtube exception:", e)
    return None

def find_youtube(hist, prompt):
    q = ai("Turn the user's request into one YouTube search query, using the conversation "
           "for context (e.g. what 'the video' refers to). Reply with ONLY the query.",
           hist, prompt, None, 0, False)
    q = (q or "").strip().strip('"').strip()
    print("youtube query:", repr(q))
    if not q:
        return None
    return yt_search(q) or ("https://www.youtube.com/results?" + urlencode({"search_query": q}))

def gen_image(prompt):
    body = {"contents": [{"parts": [{"text": "Safe-for-work, wholesome, tasteful image. " + prompt}]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]}}
    models = []
    for m in (IMG_MODEL, "gemini-2.5-flash-image", "gemini-2.0-flash-preview-image-generation"):
        if m and m not in models:
            models.append(m)
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            r = requests.post(url, headers={"x-goog-api-key": GEMINI_KEY}, json=body, timeout=120)
            if r.status_code != 200:
                print(f"image error ({model}):", r.status_code, r.text[:200])
                continue
            cands = r.json().get("candidates") or []
            for p in ((cands[0].get("content") or {}).get("parts") or []) if cands else []:
                d = p.get("inlineData") or p.get("inline_data")
                if d and d.get("data"):
                    return base64.b64decode(d["data"])
            print(f"image ({model}): no image in reply:", r.text[:200])
        except Exception as e:
            print(f"image exception ({model}):", e)
    return None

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
def get_gateway():
    global _gateway
    if _gateway:
        return _gateway
    try:
        r = exn_get(EXN_HOST, f"/v1/trading/access-point?account_id={EXN_ACC}")
        if r.status_code == 200:
            _gateway = find_host(r.json())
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
def get_instruments():
    global _instr
    if _instr:
        return _instr
    r = exn_get(get_gateway(), f"/v1/configuration/accounts/{EXN_ACC}/instruments")
    if r.status_code != 200:
        raise RuntimeError(f"instruments {r.status_code}: {r.text[:200]}")
    _instr = sorted(set(n for n in names_from(r.json()) if 0 < len(n) < 20))
    return _instr

def get_candles(instrument, d_from, d_to_excl):
    q = urlencode({"instrument": instrument, "timeframe": "D1",
                   "from": d_from + "T00:00:00Z", "to": d_to_excl + "T00:00:00Z",
                   "price_type": "bid"})
    r = exn_get(get_gateway(), f"/v1/market-data/accounts/{EXN_ACC}/candles?{q}")
    if r.status_code != 200:
        raise RuntimeError(f"candles {r.status_code}: {r.text[:200]}")
    return r.json()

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
    return sorted(out, key=lambda x: str(x[0]))

def fmt(x):
    return f"{x:.5f}".rstrip("0").rstrip(".")

def exness_answer(question):
    if not (EXN_KEY and EXN_PRIV and EXN_ACC):
        return None
    try:
        names = get_instruments()
    except Exception as e:
        print("instruments error:", e)
        names = []
    now = datetime.now(TZ)
    sysmsg = (PLAN_SYSTEM.replace("{date}", now.strftime("%Y-%m-%d"))
              .replace("{weekday}", now.strftime("%A"))
              .replace("{list}", ", ".join(names[:400]) or "unknown"))
    out = ai(sysmsg, [], question, None, 0, False)
    m = re.search(r"\{.*\}", out or "", re.S)
    if not m:
        return None
    plan = json.loads(m.group(0))
    if not plan.get("price"):
        return None
    inst, d1, d2 = plan["instrument"], plan["from"], plan["to"]
    end_excl = (datetime.strptime(d2, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    c = parse_candles(get_candles(inst, d1, end_excl))
    if not c:
        return None
    hi, lo = max(x[2] for x in c), min(x[3] for x in c)
    o, cl = c[0][1], c[-1][4]
    pip = plan.get("pip_size")
    metric = plan.get("metric", "low")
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

def answer_question(text):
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
bot_client = TelegramClient(StringSession(), API_ID, API_HASH)

# ---------------- saved settings and memory ----------------

async def find_saved(prefix):
    for kw in ({"search": prefix, "limit": 30}, {"limit": 500}):
        try:
            async for m in client.iter_messages("me", **kw):
                if m.raw_text and m.raw_text.startswith(prefix):
                    return m
        except Exception:
            pass
    return None

async def load():
    global cfg_msg
    m = await find_saved("CONFIG:")
    if not m:
        return
    try:
        data = json.loads(m.raw_text[7:])
    except Exception:
        return
    if "routes" in data:
        state["routes"] = data["routes"]
    elif data.get("target"):
        state["routes"] = [{"watch": norm(a), "target": norm(data["target"])}
                           for a in data.get("allowed", [])]
    for k in ("mode", "start", "end"):
        if k in data:
            state[k] = data[k]
    cfg_msg = m

async def save():
    global cfg_msg
    txt = "CONFIG:" + json.dumps(state)
    if cfg_msg:
        try:
            await cfg_msg.edit(txt)
            return
        except Exception as e:
            if "not modified" in str(e).lower():
                return
    cfg_msg = await client.send_message("me", txt)

async def load_memory():
    global mem_msg
    m = await find_saved("MEMORY:")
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

# ---------------- control commands (Saved Messages) ----------------

def status_text():
    if state["routes"]:
        routes = "\n".join(f"{i}. {r['watch']} -> {r['target']}" for i, r in enumerate(state["routes"], 1))
    else:
        routes = "none"
    return (f"Routes (watching -> target):\n{routes}\n"
            f"Mode: {state['mode']} (auto = Sunday {state['start']}:00-{state['end']}:00)\n"
            f"Answering now: {'YES' if is_active() else 'NO'}")

@client.on(events.NewMessage(chats="me"))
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
                if any(r["watch"] == w and r["target"] == g for r in state["routes"]):
                    msg = "That route already exists.\n\n" + status_text()
                else:
                    state["routes"].append({"watch": w, "target": g})
                    await save()
                    msg = f"Added: {w} -> {g}\n\n" + status_text()
        elif c == "/remove":
            if not tokens:
                msg = "Use: /remove watching [target]"
            else:
                w = norm(tokens[0])
                g = norm(tokens[1]) if len(tokens) > 1 else None
                keep, gone = [], []
                for r in state["routes"]:
                    if (r["watch"] == w or w in r["watch"]) and (g is None or r["target"] == g):
                        gone.append(f"{r['watch']} -> {r['target']}")
                    else:
                        keep.append(r)
                state["routes"] = keep
                await save()
                msg = (f"Removed: {', '.join(gone)}" if gone else "Not found") + "\n\n" + status_text()
        elif c == "/clear":
            state["routes"] = []
            await save()
            msg = "Cleared all routes.\n\n" + status_text()
        elif c == "/run":
            state["mode"] = "on"
            await save()
            msg = "Bot is RUNNING (answers any time).\n\n" + status_text()
        elif c == "/close":
            state["mode"] = "off"
            await save()
            msg = "Bot is CLOSED (no answers).\n\n" + status_text()
        elif c == "/auto":
            state["mode"] = "auto"
            await save()
            msg = "Auto mode on.\n\n" + status_text()
        elif c == "/hours":
            a, b = int(tokens[0]), int(tokens[1])
            assert 0 <= a < b <= 24
            state["start"], state["end"] = a, b
            await save()
            msg = f"Sunday window: {a}:00-{b}:00\n\n" + status_text()
        elif c == "/exness":
            msg = await asyncio.to_thread(exness_test, (tokens[0] if tokens else "USTEC").upper())
        elif c == "/list":
            msg = status_text()
        else:
            msg = ("Commands: /add watching, target | /remove watching | /clear | "
                   "/run | /close | /auto | /hours 17 24 | /exness USTEC | /list")
    except Exception as e:
        msg = f"Error: {e}"
    await client.send_message("me", msg[:4000])

# ---------------- userbot: watches channels and groups ----------------

@client.on(events.NewMessage(incoming=True))
async def handler(event):
    if not is_active():
        return
    if not (event.is_channel or event.is_group):
        return
    if not state["routes"]:
        return
    chat = await event.get_chat()
    name = ((getattr(chat, "title", "") or "") + " " + (getattr(chat, "username", "") or "")).lower()
    targets = []
    for r in state["routes"]:
        if r["watch"] in name and r["target"] not in targets:
            targets.append(r["target"])
    if not targets:
        return
    text = event.raw_text or ""
    img = await get_image(event)
    if img[0]:
        q = await asyncio.to_thread(
            ai, "You read images accurately.", [],
            "Read this image. If it contains a question, reply with ONLY that question. "
            "Otherwise reply exactly: NO_QUESTION", img, 0, False)
        if not q or "NO_QUESTION" in q:
            if "?" in text:
                q = text
            else:
                return
    else:
        if "?" not in text:
            return
        q = text
    answer = await asyncio.to_thread(answer_question, q)
    if not answer:
        return
    for g in targets:
        try:
            await client.send_message(g, answer[:4000])
        except Exception:
            pass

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
    if t and not img[0] and WANT_IMAGE.search(t):
        async with bot_client.action(event.chat_id, "photo"):
            if re.search(r"\b(yourself|you|your|me and you|us)\b", t, re.I):
                ip = f"{VINCEY_LOOK}. Request: {t}"
            else:
                ip = t
            data = await asyncio.to_thread(gen_image, ip)
        if data:
            f = io.BytesIO(data)
            f.name = "image.png"
            caption = "Here you go, love 💕"
            await event.reply(caption, file=f)
            memory[cid] = trim(hist + [{"role": "user", "text": t},
                                       {"role": "model", "text": caption + " [sent an image]"}])
            touch()
            return
        await event.reply("Aw, my camera glitched, babe 📸 try again in a sec? 💕")
        return
    wants_links = bool(t and WANT_LINKS.search(t))
    yt_url = None
    sysmsg = VINCEY_SYSTEM
    async with bot_client.action(event.chat_id, "typing"):
        if wants_links and WANT_YT.search(t):
            yt_url = await asyncio.to_thread(find_youtube, hist, prompt)
            if yt_url:
                sysmsg = (VINCEY_SYSTEM + " The YouTube link is attached automatically after your "
                          "message, so never tell them to search for it and never write a URL yourself. "
                          "Just say one short sweet line.")
        answer = await asyncio.to_thread(ai, sysmsg, hist, prompt, img, 0.9, True,
                                         wants_links and not yt_url)
    if answer and yt_url:
        answer += "\n\n▶️ " + yt_url
    if not answer:
        await event.reply("wait a minute")
        return
    entry = prompt + (" [sent an image]" if img[0] else "")
    memory[cid] = trim(hist + [{"role": "user", "text": entry},
                               {"role": "model", "text": answer}])
    touch()
    await event.reply(answer[:4000])

async def main():
    await client.start()
    await bot_client.start(bot_token=BOT_TOKEN)
    await load()
    await load_memory()
    asyncio.create_task(memory_saver())
    await client.run_until_disconnected()

loop.run_until_complete(main())
