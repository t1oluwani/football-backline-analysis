"""AI Coach narration: analysis findings -> coach script (Gemini) -> speech (ElevenLabs).

Keys are read from the environment or a local .env file (copy .env.example to .env).
Both calls raise CoachError with a message that is safe to show in the UI.
"""
import os
import json
import requests

from google import genai
from google.genai import errors
from dotenv import load_dotenv
load_dotenv()

TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
TTS_MODEL = "eleven_multilingual_v2"

COACH_PROMPT = """You are a passionate football coach in the film room reviewing a conceded goal with your defenders.
Translate the findings below into 3-5 spoken, direct sentences addressing the squad ("we", "us", "boys"). Speak like a real manager, use emotional weight, urgency, and plain football language. Call out mistakes firmly ("this is unacceptable", "we cannot allow this") and state clearly what we need to fix on the training pitch. 

Rules:
- NEVER read out raw numbers, metrics, timestamps, or distances (translate data into concepts like "our line was way too deep," "we left massive gaps between center-backs," or "nobody got tight to the ball").
- No greetings, no markdown, no bullet points—write only plain sentences meant to be read aloud.
- If the label is BREAKTHROUGH, acknowledge that the shape held, credit the discipline, and tell them to keep that standard rather than inventing faults.
- If the label is INCONCLUSIVE, simply tell the squad the camera angle didn't show enough to judge our shape properly.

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
    prompt = COACH_PROMPT.format(findings=json.dumps(findings, indent=2, default=float))
    client = genai.Client(api_key=key)
    
    try:
        response = client.models.generate_content(
            model=model or os.environ.get("GEMINI_MODEL"),
            contents=prompt,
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
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID")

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