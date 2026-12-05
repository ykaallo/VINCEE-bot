import os, asyncio, requests
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, filters

TOKEN = os.environ["BOT_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
SYSTEM = os.environ.get(
    "SYSTEM_PROMPT",
    "You are a helpful assistant. Answer directly and briefly. "
    "If you are not sure, say so instead of guessing."
)

def ask_ai(question):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0},
    }
    headers = {"x-goog-api-key": GEMINI_KEY}
    r = requests.post(url, headers=headers, json=body, timeout=60)
    if r.status_code != 200:
        body.pop("tools")  # retry without web search
        r = requests.post(url, headers=headers, json=body, timeout=60)
    if r.status_code != 200:
        return f"AI error {r.status_code}: {r.text[:200]}"
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts) or "No answer."
    except Exception:
        return "No answer."

async def start(update, ctx):
    await update.message.reply_text("Send me any question.")

async def handle(update, ctx):
    answer = await asyncio.to_thread(ask_ai, update.message.text)
    await update.message.reply_text(answer[:4000])

app = ApplicationBuilder().token(TOKEN).build()
app.add_handler(CommandHandler("start", start))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle))
app.run_webhook(
    listen="0.0.0.0",
    port=int(os.environ.get("PORT", 10000)),
    url_path=TOKEN,
    webhook_url=f"{os.environ['RENDER_EXTERNAL_URL']}/{TOKEN}",
)
