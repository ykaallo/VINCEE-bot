import os, json, asyncio, threading, requests, base64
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
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
SYSTEM = os.environ.get("SYSTEM_PROMPT", "Answer briefly. If unsure, say: wait a minute")
TZ = ZoneInfo(os.environ.get("TIMEZONE", "Africa/Addis_Ababa"))
FUN_SYSTEM = ("You are VINCE, a fun and witty assistant. Answer any question briefly. "
              "If an image is sent, look at it carefully and answer about it.")
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # inline image limit safety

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

def is_active():
    m = state["mode"]
    if m == "on":
        return True
    if m == "off":
        return False
    now = datetime.now(TZ)
    return now.weekday() == 6 and state["start"] <= now.hour < state["end"]

def ask_ai(question, system=None, image=None, mime=None):
    """image = raw bytes (optional), mime = e.g. 'image/jpeg'"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    parts = []
    if image:
        parts.append({"inline_data": {
            "mime_type": mime or "image/jpeg",
            "data": base64.b64encode(image).decode("ascii"),
        }})
    parts.append({"text": question})
    body = {
        "system_instruction": {"parts": [{"text": system or SYSTEM}]},
        "contents": [{"role": "user", "parts": parts}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0},
    }
    h = {"x-goog-api-key": GEMINI_KEY}
    r = requests.post(url, headers=h, json=body, timeout=90)
    if r.status_code != 200:
        body.pop("tools")
        r = requests.post(url, headers=h, json=body, timeout=90)
    if r.status_code != 200:
        return None
    try:
        out = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in out).strip() or None
    except Exception:
        return None

class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), Ping).serve_forever(),
    daemon=True).start()

client = TelegramClient(StringSession(SESSION), API_ID, API_HASH)
bot_client = TelegramClient(StringSession(), API_ID, API_HASH)

async def load():
    global cfg_msg
    async for m in client.iter_messages("me", limit=100):
        if m.raw_text and m.raw_text.startswith("CONFIG:"):
            try:
                data = json.loads(m.raw_text[7:])
            except Exception:
                continue
            if "routes" in data:
                state["routes"] = data["routes"]
            elif data.get("target"):
                state["routes"] = [{"watch": norm(a), "target": norm(data["target"])}
                                   for a in data.get("allowed", [])]
            for k in ("mode", "start", "end"):
                if k in data:
                    state[k] = data[k]
            cfg_msg = m
            return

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

def status_text():
    if state["routes"]:
        lines = [f"{i}. {r['watch']} -> {r['target']}" for i, r in enumerate(state["routes"], 1)]
        routes = "\n".join(lines)
    else:
        routes = "none"
    return (f"Routes (watching -> target):\n{routes}\n"
            f"Mode: {state['mode']} (auto = Sunday {state['start']}:00-{state['end']}:00)\n"
            f"Answering now: {'YES' if is_active() else 'NO'}")

@client.on(events.NewMessage(chats="me"))
async def commands(event):
    t = event.raw_text.strip()
    if t.startswith("CONFIG:") or not t.startswith("/"):
        return
    try:
        parts = t.split(None, 1)
        c = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if c == "/add":
            tokens = arg.replace("->", " ").replace(">", " ").replace(",", " ").split()
            if len(tokens) != 2:
                msg = "Use: /add watching target\nExample: /add algotradelab algoswingtrade"
            else:
                w, g = norm(tokens[0]), norm(tokens[1])
                if any(r["watch"] == w and r["target"] == g for r in state["routes"]):
                    msg = "That route already exists.\n\n" + status_text()
                else:
                    state["routes"].append({"watch": w, "target": g})
                    await save()
                    msg = f"Added: {w} -> {g}\n\n" + status_text()
        elif c == "/remove":
            tokens = arg.replace("->", " ").replace(">", " ").replace(",", " ").split()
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
            a, b = arg.split()
            a, b = int(a), int(b)
            assert 0 <= a < b <= 24
            state["start"], state["end"] = a, b
            await save()
            msg = f"Sunday window: {a}:00-{b}:00\n\n" + status_text()
        elif c == "/list":
            msg = status_text()
        else:
            msg = ("Commands: /add watching target, /remove watching, /clear, "
                   "/run, /close, /auto, /hours 17 24, /list")
    except Exception as e:
        msg = f"Error: {e}"
    await client.send_message("me", msg)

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
    text = event.raw_text
    if not text or "?" not in text:
        return
    answer = await asyncio.to_thread(ask_ai, text)
    if answer:
        for g in targets:
            try:
                await client.send_message(g, answer[:4000])
            except Exception:
                pass

def image_mime(event):
    """Return a mime type if the message carries an image, else None."""
    if event.photo:
        return "image/jpeg"
    f = event.file
    if f and f.mime_type and f.mime_type.startswith("image/"):
        return f.mime_type
    return None

@bot_client.on(events.NewMessage(incoming=True))
async def fun(event):
    if not event.is_private:
        return
    text = (event.raw_text or "").strip()
    if text.startswith("/start"):
        await event.reply("Send me any question, or a photo (add a caption to ask about it).")
        return

    mime = image_mime(event)
    img = None
    if mime:
        if event.file and event.file.size and event.file.size > MAX_IMAGE_BYTES:
            await event.reply("That image is too big. Send a smaller one.")
            return
        try:
            img = await event.download_media(file=bytes)
        except Exception:
            img = None
        if not img:
            await event.reply("wait a minute")
            return
        if not text:
            text = "Describe this image and answer any question it contains."
    elif not text:
        return

    answer = await asyncio.to_thread(ask_ai, text, FUN_SYSTEM, img, mime)
    await event.reply((answer or "wait a minute")[:4000])

async def main():
    await client.start()
    await bot_client.start(bot_token=BOT_TOKEN)
    await load()
    await client.run_until_disconnected()

client.loop.run_until_complete(main())
                
