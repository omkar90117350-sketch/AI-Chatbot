import os, logging
from flask import Flask, request, jsonify, send_from_directory

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot")

app = Flask(__name__, static_folder="static")

_client = None

def get_client():
    global _client
    if _client:
        return _client
    # .strip() removes accidental spaces from Render environment variables
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from google import genai
        _client = genai.Client(api_key=key)
        logger.info("Gemini ready")
        return _client
    except Exception as e:
        logger.error("Gemini init: %s", e)
        return None

SYSTEM = """You are Nova, an advanced AI assistant. You are:
- Extremely intelligent, helpful, and friendly
- Great at coding, math, writing, analysis, creative tasks
- You give clear, well-structured, detailed answers
- Use markdown formatting: headers, bullet points, code blocks when helpful
- Be conversational yet professional"""

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    body = request.get_json(silent=True) or {}
    message = (body.get("message") or "").strip()
    history = body.get("history", [])

    if not message:
        return jsonify({"error": "No message"}), 400

    client = get_client()
    if not client:
        return jsonify({"error": "GEMINI_API_KEY not set on server"}), 503

    try:
        from google.genai import types

        # Build prompt from history
        prompt = SYSTEM + "\n\n"
        for msg in history[-16:]:  # keeps last 8 exchanges
            role = "User" if msg.get("role") == "user" else "Nova"
            prompt += f"{role}: {msg.get('content', '')}\n\n"
        prompt += f"User: {message}\n\nNova:"

        # UPDATED: Using gemini-2.5-flash-lite for higher free-tier quota
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=2048,
            ),
        )
        return jsonify({"reply": response.text.strip()})

    except Exception as e:
        error_str = str(e)
        logger.error("Chat error: %s", error_str)
        
        # Check for Rate Limit / Quota errors
        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
            return jsonify({
                "reply": "⚠️ Nova's free daily energy is exhausted! Please try again in a few minutes or tomorrow."
            }), 200 # Using 200 so the message displays in your chat UI
            
        return jsonify({"error": "Something went wrong. Please try again later."}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "key_set": bool(os.environ.get("GEMINI_API_KEY"))})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
else:
    get_client()
