"""Streamlit frontend for the defensive breakdown detector.

Upload a clip of the build-up to a goal -> run the existing analysis pipeline ->
explore the annotated video, the tactical board, the BREAKDOWN / BREAKTHROUGH call,
a summary, the full evidence, and an AI-coach section (Gemini script + ElevenLabs audio).

This file only orchestrates and displays: all analysis lives in src/ (analysis.analyze)
and all styling in src/streamlit_ui.py (the design system).

Run from the repo root:
    streamlit run app.py
"""
import copy
import os
import sys

import base64
import streamlit as st
import streamlit.components.v1 as components

from vis.audio_vis import voice_orb, radial_waveform, pulse_ring, circular_eq, VISUALS

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
for p in (SRC, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from analysis.analysis import analyze, weights_available        
from analysis.faults import THRESHOLDS
import analysis.coach as coach                                           
import vis.streamlit_ui as ui                                 

UPLOAD_DIR = os.path.join(ROOT, "data", "input", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")

LABEL_MEANING = {
    "BREAKDOWN":    "The defense lost its structure: at least one structural fault held before the shot.",
    "BREAKTHROUGH": "The defense held its shape: the goal was scored in spite of an intact structure.",
    "INCONCLUSIVE": "Tracking coverage was too thin to judge the defensive shape reliably.",
}

METRIC_HELP = {
    "max_gap": "Largest distance between adjacent back-line defenders (m)",
    "pressure_dist": "Distance from the ball to its nearest defender (m)",
    "lateral_lag": "How far the line's center trails the ball across the pitch (m)",
    "goal_side": "Defending outfield players between the ball and their goal",
}

FAULT_HELP = {
    "line_gap": "Two neighbouring back-line defenders are farther apart than the threshold.",
    "lagging_defender": "The deepest back-line defender sits farther behind the line's typical (median) depth than the threshold.",
    "delayed_shift": "The center of the back line is farther from the ball, measured across the pitch, than the threshold.",
    "numerical_deficit": "Fewer outfield defenders than the threshold are between the ball and their own goal.",
    "unpressured_ball": "The nearest defender (goalkeeper included) is farther from the ball than the threshold.",
}

st.set_page_config(page_title="Backline: Breakdown vs Breakthrough", page_icon="", layout="wide", initial_sidebar_state=225)
ui.inject_css()


# ---------------------------------------------------------------- helpers
def show_video(path, caption=None):
    if path and os.path.exists(path):
        st.video(path)
        if caption:
            st.caption(caption)
        return True
    return False


def fmt(v, suffix=""):
    return "---" if v is None else f"{v:.1f}{suffix}"


def centered_heading(text):
    st.markdown(f"<h3 style='text-align:center;'>{text}</h3>", unsafe_allow_html=True)
    

def reset_thresholds():
    for name, cfg in THRESHOLDS.items():
        cast = int if cfg["unit"] == "defenders" else float
        st.session_state[f"{name}_value"] = cast(cfg["value"])
        st.session_state[f"{name}_sustain"] = float(cfg["sustain_s"])


def threshold_controls():
    """Sidebar inputs, pre-filled from configs. Returns a THRESHOLDS-shaped dict."""
    if any(f"{n}_value" not in st.session_state for n in THRESHOLDS):
        reset_thresholds()

    chosen = copy.deepcopy(THRESHOLDS)      # never mutate the module-level defaults
    with st.expander("Fault Rules Settings"):
        for name, cfg in chosen.items():
            st.markdown(f"**{name.replace('_', ' ').capitalize()}**", help=FAULT_HELP[name])
            c1, c2 = st.columns(2)
            is_count = cfg["unit"] == "defenders"
            cfg["value"] = c1.number_input(
                f"Threshold ({cfg['unit']})", key=f"{name}_value",
                min_value=0 if is_count else 0.0, step=1 if is_count else 0.5)
            cfg["sustain_s"] = c2.number_input(
                "Must hold (s)", key=f"{name}_sustain", min_value=0.0, step=0.25)
        st.button("Reset to defaults", on_click=reset_thresholds, use_container_width=True)
    return chosen


def run_analysis(video_path, thresholds):
    with st.status("Analyzing clip…", expanded=True) as status:
        try:
            result = analyze(video_path, OUTPUT_DIR, progress=st.write,
                             thresholds=thresholds)
        except FileNotFoundError as e:       # missing weights
            status.update(label="Analysis unavailable", state="error")
            st.error(str(e))
            return
        except Exception as e:
            status.update(label="Analysis failed", state="error")
            st.error(f"The pipeline failed on this clip: {e}")
            st.caption("Common causes: unreadable/corrupt video, no pitch markings visible "
                       "(homography can't be estimated), or an unsupported camera angle.")
            return
        status.update(label="Analysis complete", state="complete")
    st.session_state.result = result
    for key in ("coach_script", "coach_audio"):
        st.session_state.pop(key, None)

def build_glossary(cls):
    """One entry per fault that was committed (held long enough in the critical window)."""
    events = {}
    for e in cls["faults"]:
        events.setdefault(e["fault"], []).append(e)

    items = []
    for key, evs in events.items():
        th = cls["thresholds"].get(key, {})
        rule = f"Threshold {th.get('value', '?')} {th.get('unit', '')}, must hold {th.get('sustain_s', '?')} s."
        items.append({"title": key.replace("_", " ").capitalize(),
                      "definition": rule, "status": "fault",
                      "evidence": " ".join(e["description"] for e in evs)})
    return items

# ---------------------------------------------------------------- sidebar: upload & controls
with st.sidebar:
    st.markdown(ui.brand_block(), unsafe_allow_html=True)
    st.caption("Tune the thresholds and hold times to control how strictly the defense is judged.")

    missing = weights_available()
    if missing:
        st.warning("Model weights not found, the real pipeline can't run yet. "
                   "Place the fine-tuned weights in `src/models/` "
                   f"({', '.join(os.path.basename(p) for p in missing.values())}). ")

    thresholds = threshold_controls()
    st.caption("Upload a 10-20 s tactical-camera football clip of a build-up to a goal, ending at the shot.")


    uploaded = st.file_uploader("Video clip", type=["mp4", "mov", "avi", "mkv", "webm"])
    if uploaded is not None and st.button("Analyze clip", type="primary", use_container_width=True,
                                          disabled=bool(missing)):
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        clip_path = os.path.join(UPLOAD_DIR, uploaded.name)
        with open(clip_path, "wb") as f:
            f.write(uploaded.getbuffer())
        run_analysis(clip_path, thresholds)

    previous = st.session_state.get("result")
    if previous and previous["classification"]["thresholds"] != thresholds:
        st.info("Thresholds changed. Click **Analyze clip** again to apply them.")

    if "result" in st.session_state and st.button("Clear results", use_container_width=True):
        del st.session_state.result
        st.rerun()


# ---------------------------------------------------------------- main
result = st.session_state.get("result")

if result is None:
    st.markdown(ui.hero(), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown(ui.card("Measured, not judged",
                        "<p style='margin:0;color:var(--text2);line-height:1.6'>Every verdict is an "
                        "operational definition over pitch geometry: line gaps, depth, lateral shift, "
                        "numbers goal-side, pressure, never an opinion on the players.</p>"),
                unsafe_allow_html=True)
    c2.markdown(ui.card("Evidence first",
                        "<p style='margin:0;color:var(--text2);line-height:1.6'>Each structural fault is "
                        "reported as an event: when it held, for how long, its peak value as well as the "
                        "threshold it broke. Also defines the faults that occurred.</p>"),
                unsafe_allow_html=True)
    c3.markdown(ui.card("Honest about uncertainty",
                        "<p style='margin:0;color:var(--text2);line-height:1.6'>Tracking coverage "
                        "returns INCONCLUSIVE instead of a guess, and interpolated positions are always "
                        "drawn distinctly, so you'll know where the system inferred.</p>"),
                unsafe_allow_html=True)
    st.info("Upload a clip in the sidebar to begin.")
    st.stop()


# ------------------------------------------------ conclusion banner
cls = result["classification"]
chips = []
if cls.get("window"):
    chips.append(ui.chip("critical window",
                         f"{cls['window']['start_t']}–{cls['window']['end_t']} s"))
chips.append(ui.chip("tracking coverage", f"{cls['coverage']:.0%}"))
chips.append(ui.chip("fault events", str(len(cls["faults"]))))
info = result.get("info")
if info:
    chips.append(ui.chip("defending", f"team {info['defending']}"))
st.markdown(ui.verdict_banner(cls["label"], LABEL_MEANING.get(cls["label"], ""),
                              cls["reason"], chips), unsafe_allow_html=True)

tab_video, tab_board, tab_summary, tab_coach = st.tabs(
    ["🎥 Annotated video", "🧭 Tactical board", "📋 Summary & full breakdown", "🎙️ AI coach"])

# ------------------------------------------------ A/B: annotated video + metrics
with tab_video:
    col_v, col_m = st.columns([2, 1])
    with col_v:
        if not show_video(result.get("annotated_video"),
                          "Defensive radii, back-line links with gap distances (red once over the "
                          "threshold), the pressure circle around the ball, and a live metric "
                          "HUD. The amber triangle marks the ball."):    
            st.error("The annotated video is missing from the output directory.")
    with col_m:
        s = result["metrics_summary"]
        st.subheader("Clip metrics")
        r1c1, r1c2 = st.columns(2)
        r1c1.metric("Widest back-line gap", fmt(s.get("max_gap_peak"), " m"),
                    help=METRIC_HELP["max_gap"])
        r1c2.metric("Avg largest gap", fmt(s.get("max_gap_mean"), " m"))
        r2c1, r2c2 = st.columns(2)
        r2c1.metric("Least pressure on ball", fmt(s.get("pressure_dist_peak"), " m"),
                    help=METRIC_HELP["pressure_dist"])
        r2c2.metric("Min goal-side defenders",
                    "-" if s.get("goal_side_min") is None else f"{s['goal_side_min']:.0f}",
                    help=METRIC_HELP["goal_side"])
        r3c1, r3c2 = st.columns(2)
        r3c1.metric("Avg line height", fmt(s.get("line_depth_mean"), " m"),
                    help="Back line's median distance from its own goal")
        r3c2.metric("Compactness", fmt(s.get("compactness_mean"), " m"),
                    help="Mean pairwise distance between defending players")
        st.caption(f"Measured on {s.get('frames_used', 0)} usable frames.")
    
    st.subheader("Committed Faults")
    glossary = build_glossary(cls)
    if glossary:
        st.markdown(ui.fault_glossary(glossary), unsafe_allow_html=True)
    else:
        st.caption("No fault held long enough in the critical window.")

# ------------------------------------------------ C: tactical board
with tab_board:
    col_b, col_s = st.columns([2, 1])
    with col_b:
        if not show_video(result.get("board_video"),
                          "Top-down, time-accurate board with every computed metric drawn live: "
                          "back-line links and gaps, defensive radii, pressure circle, line-depth "
                          "marker and header HUD. The legend band below the pitch decodes every marker."):
            st.error("The board video is missing from the output directory.")
    with col_s:
        st.subheader("Reading the board")
        if info:
            st.markdown(
                f"- Team **{info['defending']}** (green) is defending the goal\n"
                f"- Team **{info['attacking']}** (white) is attacking.\n"
                "- The metrics watch the defending team's **back line**: its gaps, depth, lateral "
                "shift relative to the ball, numbers goal-side, and pressure on the ball."
            )
        else:
            st.warning("The defending team could not be inferred for this clip, so sides are "
                       "unlabeled and no tactical metrics were computed.")

        frames = result.get("metric_frames") or []
        if frames:
            st.subheader("Key series over time")
            chart = {
                "t (s)": [m["t"] for m in frames],
                "widest gap (m)": [m["max_gap"] for m in frames],
                "ball pressure dist (m)": [m["pressure_dist"] for m in frames],
                "lateral lag (m)": [m["lateral_lag"] for m in frames],
            }
            import pandas as pd
            df = pd.DataFrame(chart).set_index("t (s)")
            st.line_chart(df, color=ui.CHART_COLORS)
            used = cls["thresholds"]
            st.caption(f"Thresholds: gap {used['line_gap']['value']} m · "
                       f"pressure {used['unpressured_ball']['value']} m · "
                       f"lateral lag {used['delayed_shift']['value']} m (adjustable in the sidebar).")

    st.subheader("Committed Faults")
    glossary = build_glossary(cls)
    if glossary:
        st.markdown(ui.fault_glossary(glossary), unsafe_allow_html=True)
    else:
        st.caption("No fault held long enough in the critical window.")
        
# ------------------------------------------------ D/E: conclusion, summary, full breakdown
with tab_summary:
    st.subheader("Summary")
    st.markdown(ui.summary_card(result["summary"]), unsafe_allow_html=True)

    with st.expander("Full breakdown; every fault event, metric and threshold", expanded=False):
        st.markdown("#### Fault events in the critical window")
        if cls["faults"]:
            st.table([
                {"Fault": e["fault"].replace("_", " "),
                 "When (s)": f"{e['start_t']}–{e['end_t']}",
                 "Duration (s)": e["duration"],
                 "Peak": f"{e['peak']:.1f} {e['unit']}" if isinstance(e["peak"], float) else f"{e['peak']} {e['unit']}",
                 "Threshold": f"{e['threshold']} {e['unit']}",
                 "What happened": e["description"]}
                for e in cls["faults"]
            ])
        else:
            st.markdown("_No fault event held long enough in the critical window._")

        st.markdown("#### Fault definitions and thresholds")
        st.table([
            {"Fault": n.replace("_", " "),
             "Threshold": f"{c['value']} {c['unit']}",
             "Must hold for": f"{c['sustain_s']} s"}
            for n, c in cls["thresholds"].items()
        ])
        st.caption("Labels are operational definitions: they describe measured geometry over the "
                   "critical window, not the true cause of the goal or the quality of either team.")

        st.markdown("#### Clip-level metrics")
        st.json(result["metrics_summary"])

        st.markdown("#### Classification record")
        st.json({k: cls[k] for k in ("label", "reason", "window", "coverage")})

        if result.get("save_dir"):
            st.caption(f"All intermediate stages (detections, board rows, homographies, results.json) "
                       f"are saved under `{result['save_dir']}`.")

# ------------------------------------------------ F: AI coach
with tab_coach:
    st.markdown("<h3 style='text-align:center;'>Coach Post Play Analysis</h3>", unsafe_allow_html=True)
    findings = coach.extract_findings(result)

    _, mid, _ = st.columns([1, 1, 1])        # change ratios to set the shared width
    with mid:
        request = st.button("Request Evaluation", type="primary", use_container_width=True)
        choice = st.selectbox("Visual", list(VISUALS), label_visibility="collapsed")

    if request:
        for key in ("coach_script", "coach_audio"):
            st.session_state.pop(key, None)

        with st.status("Requesting evaluation…", expanded=True) as status:
            try:
                st.write("Reviewing the defensive findings…")
                st.write("Coach is writing feedback…")
                st.session_state.coach_script = coach.generate_coach_script(findings)
                st.write("✓ Script ready")

                st.write("Coach is recording…")
                st.session_state.coach_audio = coach.narrate_script(st.session_state.coach_script)
                st.write("✓ Audio ready")

                status.update(label="Feedback ready", state="complete", expanded=False)
            except coach.CoachError as e:
                status.update(label="Feedback unavailable", state="error")
                st.error(str(e))

    if "coach_audio" in st.session_state:
        VISUALS[choice](st.session_state.coach_audio)

    if "coach_script" in st.session_state:
        with st.expander("View transcript", expanded=False):
            st.write(st.session_state.coach_script)