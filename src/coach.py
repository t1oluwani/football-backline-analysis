"""AI Coach narration... not implemented yet.

Planned flow:
    findings = extract_findings(result)         # implemented: pure data shaping
    script   = generate_coach_script(findings)  # STUB: LLM call goes here
    audio    = narrate_script(script)           # STUB: ElevenLabs call goes here
"""
import json

COACH_PROMPT = """You are a football coach reviewing one conceded goal with your defenders.
Using ONLY the findings below, explain in 3-5 natural spoken sentences what happened to the
defensive shape and what to work on. No greetings, no numbers the findings don't contain.

Findings:
{findings}
"""


def extract_findings(result):
    """The tactical findings an LLM needs, pulled from an analysis result dict.

    This part is real (pure data shaping): it is the input contract for the LLM call.
    """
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


def generate_coach_script(findings, api_key=None, model=None):
    """Generates a short, coach-style spoken script for the clip."""
    
    raise NotImplementedError("LLM integration not implemented yet")


def narrate_script(script, api_key=None, voice_id=None):
    """Uses ElevenLabs to generate a spoken version of the script."""

    raise NotImplementedError("ElevenLabs integration not implemented yet")
