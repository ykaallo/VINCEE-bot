import os, json, asyncio, threading, requests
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
FUN_SYSTEM = "You are VINCE, a fun and witty assistant. Answer any question briefly."

state = {
    "allowed": [x.strip().lower() for x in os.environ.get("ALLOWED_CHATS", "").split(",") if x.strip()],
    "target": os.environ.get("TARGET_CHAT", "").strip().lstrip("@"),
    "mode": "auto",   # auto = Sunday evening only, on = always, off = never
    "start": 17,      # Sunday window start hour
    "end": 24,        # Sunday window end hour
}
cfg_msg = None

def is_active():
    m = state["mode"]
    if m == "on":
        return True
    if m == "off":
        return False
    now = datetime.now(TZ)
    return now.weekday() == 6 and state["start"] <= now.hour < state["end"]

def ask_ai(question, system=None):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {
        "system_instruction": {"parts": [{"text": system or SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0},
    }
    h = {"x-goog-api-key": GEMINI_KEY}
    r = requests.post(url, headers=h, json=body, timeout=60)
    if r.status_code != 200:
        body.pop("tools")
        r = requests.post(url, headers=h, json=body, timeout=60)
    if r.status_code != 200:
        return None
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip() or None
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
    async for m in client.iter_messages("me", search="CONFIG:", limit=10):
        if m.raw_text and m.raw_text.startswith("CONFIG:"):
            try:
                state.update(json.loads(m.raw_text[7:]))
                cfg_msg = m
                return
            except Exception:
                pass

async def save():
    global cfg_msg
    txt = "CONFIG:" + json.dumps(state)
    if cfg_msg:
        try:
            await cfg_msg.edit(txt)
            return
        except Exception:
            pass
    cfg_msg = await client.send_message("me", txt)

def status_text():
    return (f"Watching: {', '.join(state['allowed']) or 'nothing'}\n"
            f"Target: {state['target'] or 'not set'}\n"
            f"Mode: {state['mode']} (auto = Sunday {state['start']}:00-{state['end']}:00)\n"
            f"Answering now: {'YES' if is_active() else 'NO'}")

@client.on(events.NewMessage(chats="me"))
async def commands(event):
    t = event.raw_text.strip()
    if t.startswith("CONFIG:") or not t.startswith("/"):
        return
    parts = t.split(None, 1)
    c = parts[0].lower()
    arg = parts[1].strip().lower().lstrip("@") if len(parts) > 1 else ""
    if c == "/add" and arg:
        if arg not in state["allowed"]:
            state["allowed"].append(arg)
        await save()
        msg = f"Added: {arg}"
    elif c == "/remove" and arg:
        state["allowed"] = [a for a in state["allowed"] if a != arg]
        await save()
        msg = f"Removed: {arg}"
    elif c == "/target" and arg:
        state["target"] = arg
        await save()
        msg = f"Target set: {arg}"
    elif c == "/run":
        state["mode"] = "on"
        await save()
        msg = "Bot is RUNNING (answers any time)."
    elif c == "/close":
        state["mode"] = "off"
        await save()
        msg = "Bot is CLOSED (no answers)."
    elif c == "/auto":
        state["mode"] = "auto"
        await save()
        msg = f"Auto mode: Sunday {state['start']}:00-{state['end']}:00 only."
    elif c == "/hours":
        try:
            a, b = arg.split()
            a, b = int(a), int(b)
            assert 0 <= a < b <= 24
            state["start"], state["end"] = a, b
            await save()
            msg = f"Sunday window: {a}:00-{b}:00"
        except Exception:
            msg = "Use: /hours 17 24 (start hour, end hour)"
    elif c == "/list":
        msg = status_text()
    else:
        msg = "Commands: /run, /close, /auto, /hours 17 24, /add name, /remove name, /target username, /list"
    await client.send_message("me", msg)

@client.on(events.NewMessage(incoming=True))
async def handler(event):
    if not is_active():
        return
    if not (event.is_channel or event.is_group):
        return
    if not state["allowed"] or not state["target"]:
        return
    chat = await event.get_chat()
    name = ((getattr(chat, "title", "") or "") + " " + (getattr(chat, "username", "") or "")).lower()
    if not any(a in name for a in state["allowed"]):
        return
    text = event.raw_text
    if not text or "?" not in text:
        return
    answer = await asyncio.to_thread(ask_ai, text)
    if answer:
        await client.send_message(state["target"], answer[:4000])

@bot_client.on(events.NewMessage(incoming=True))
async def fun(event):
    if not event.is_private:
        return
    if event.raw_text.startswith("/start"):
        await event.reply("Send me any question.")
        return
    answer = await asyncio.to_thread(ask_ai, event.raw_text, FUN_SYSTEM)
    await event.reply((answer or "wait a minute")[:4000])

async def main():
    await client.start()
    await bot_client.start(bot_token=BOT_TOKEN)
    await load()
    await client.run_until_disconnected()

client.loop.run_until_complete(main())
