import os, json, asyncio, threading, requests
from http.server import BaseHTTPRequestHandler, HTTPServer
from telethon import TelegramClient, events
from telethon.sessions import StringSession

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
SESSION = os.environ["SESSION_STRING"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
SYSTEM = os.environ.get("SYSTEM_PROMPT", "Answer briefly. If unsure, say: wait a minute")

state = {
    "allowed": [x.strip().lower() for x in os.environ.get("ALLOWED_CHATS", "").split(",") if x.strip()],
    "target": os.environ.get("TARGET_CHAT", "").strip().lstrip("@"),
}
cfg_msg = None

def ask_ai(question):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM}]},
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
    elif c == "/list":
        msg = f"Watching: {', '.join(state['allowed']) or 'nothing'}\nTarget: {state['target'] or 'not set'}"
    else:
        msg = "Commands: /add name, /remove name, /target username, /list"
    await client.send_message("me", msg)

@client.on(events.NewMessage(incoming=True))
async def handler(event):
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

async def main():
    await client.start()
    await load()
    await client.run_until_disconnected()

client.loop.run_until_complete(main())
