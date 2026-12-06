import os, io, re, json, base64, asyncio, threading, requests
from datetime import datetime
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, HTTPServer
from telethon import TelegramClient, events
from telethon.sessions import StringSession

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
SESSION = os.environ["SESSION_STRING"]
BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")
SYSTEM = os.environ.get("SYSTEM_PROMPT", "Answer briefly. If unsure, say: wait a minute")
TZ = ZoneInfo(os.environ.get("TIMEZONE", "Africa/Addis_Ababa"))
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

def call_gemini(system, history, text, img, temp):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    contents = [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history]
    parts = [{"text": text}]
    if img and img[0]:
        parts.append({"inline_data": {"mime_type": img[1], "data": base64.b64encode(img[0]).decode()}})
    contents.append({"role": "user", "parts": parts})
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": temp},
    }
    h = {"x-goog-api-key": GEMINI_KEY}
    try:
        r = requests.post(url, headers=h, json=body, timeout=90)
        if r.status_code != 200:
            body.pop("tools")
            r = requests.post(url, headers=h, json=body, timeout=90)
        if r.status_code != 200:
            return None
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip() or None
    except Exception:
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
            return None
        out = r.json()["choices"][0]["message"]["content"]
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        return out or None
    except Exception:
        return None

def ai(system, history, text, img=None, temp=0):
    return (call_gemini(system, history, text, img, temp)
            or call_groq(system, history, text, img, temp))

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
        elif c == "/list":
            msg = status_text()
        else:
            msg = ("Commands: /add watching, target | /remove watching | /clear | "
                   "/run | /close | /auto | /hours 17 24 | /list")
    except Exception as e:
        msg = f"Error: {e}"
    await client.send_message("me", msg)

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
        prompt = ("This image was posted in a channel. If it contains a question, read it and "
                  "answer it directly. If it contains no question, reply exactly: NO_QUESTION. "
                  "Caption: " + text)
        answer = await asyncio.to_thread(ai, SYSTEM, [], prompt, img, 0)
        if not answer or "NO_QUESTION" in answer:
            return
    else:
        if "?" not in text:
            return
        answer = await asyncio.to_thread(ai, SYSTEM, [], text, None, 0)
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
    async with bot_client.action(event.chat_id, "typing"):
        answer = await asyncio.to_thread(ai, VINCEY_SYSTEM, hist, prompt, img, 0.9)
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

client.loop.run_until_complete(main())
