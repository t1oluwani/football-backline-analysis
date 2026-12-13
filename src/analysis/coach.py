"""AI Coach narration: analysis findings -> coach script (Gemini) -> speech (ElevenLabs).

Keys are read from the environment or a local .env file (copy .env.example to .env).
Both calls raise CoachError with a message that is safe to show in the UI.
"""
import json
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_LLM_MODEL = "gemini-2.5-flash"   # or add GEMINI_MODEL to .env to override

TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
TTS_MODEL = "eleven_multilingual_v2"
TTS_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"    # or add ELEVENLABS_VOICE_ID to .env to override

COACH_PROMPT = """You are a football coach reviewing one conceded goal with your defenders.
Using ONLY the findings below, explain in 3-5 natural spoken sentences what happened to the
defensive shape and what to work on. No greetings, no numbers the findings don't contain.
The text is read aloud, so write plain sentences with no markdown, lists or headings.
If the label is BREAKTHROUGH, the shape held: say so and do not invent faults.
If the label is INCONCLUSIVE, say the footage was not enough to judge the shape.

Findings:
{findings}
"""


class CoachError(Exception):
    """A missing key, missing package or failed API call."""


def extract_findings(result):
    """The tactical findings an LLM needs, pulled from an analysis result dict."""
    cls = result["classification"]
    return {
        "label": cls["label"],
        "reason": cls["reason"],
        "faults": [
            {"fault": e["fault"], "when_s": [e["start_t"], e["end_t"]],
             "peak": e["peak"], "threshold": e["threshold"], "unit": e["unit"]}
            for e in cls["faults"]
        ],
        "metrics": result["metrics_summary"],
        "summary_lines": result["summary"],
    }


def _require_key(api_key, env_var):
    key = api_key or os.environ.get(env_var)
    if not key:
        raise CoachError(f"Set {env_var} in your .env file (see .env.example), then restart the app.")
    return key


def generate_coach_script(findings, api_key=None, model=None):
    """Generates a short, coach-style spoken script for the clip."""
    key = _require_key(api_key, "GEMINI_API_KEY")
    try:
        from google import genai
        from google.genai import errors, types
    except ImportError:
        raise CoachError("The google-genai package is missing. Run: pip install google-genai")

    prompt = COACH_PROMPT.format(findings=json.dumps(findings, indent=2, default=float))
    try:
        response = genai.Client(api_key=key).models.generate_content(
            model=model or os.environ.get("GEMINI_MODEL") or DEFAULT_LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=2000),
        )
    except errors.APIError as e:
        raise CoachError(f"Coach script request failed: {e}")

    script = (response.text or "").strip()
    reason = response.candidates[0].finish_reason if response.candidates else None
    if not script or (reason is not None and getattr(reason, "name", str(reason)) != "STOP"):
        raise CoachError(f"No complete script came back (finish reason: {reason}).")
    return script


def narrate_script(script, api_key=None, voice_id=None):
    """Uses ElevenLabs to generate a spoken version of the script. Returns MP3 bytes."""
    key = _require_key(api_key, "ELEVENLABS_API_KEY")
    voice_id = voice_id or os.environ.get("ELEVENLABS_VOICE_ID") or TTS_VOICE_ID
    try:
        import requests
    except ImportError:
        raise CoachError("The requests package is missing. Run: pip install requests")

    try:
        response = requests.post(
            TTS_URL.format(voice_id=voice_id),
            headers={"xi-api-key": key},
            params={"output_format": "mp3_44100_128"},
            json={"text": script, "model_id": TTS_MODEL},
            timeout=60,
        )
    except requests.RequestException as e:
        raise CoachError(f"Narration request failed: {e}")
    if not response.ok:
        raise CoachError(f"Narration failed ({response.status_code}): {response.text[:300]}")
    return response.content