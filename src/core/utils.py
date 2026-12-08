import os
import cv2

from configs.videos import RUNS_DIR

def map_class_ids(model, class_labels):
    """Map model class IDs to our class labels."""
    class_ids = {i: class_labels[n.lower()] for i, n in model.names.items() if n.lower() in class_labels}
    assert class_ids, f"class names not found in model.names: {model.names}"
    return class_ids


def create_unique_name(path):
    """Create a unique file name by appending a number if the file already exists."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(f"{root}_{n}{ext}"):
        n += 1
    return f"{root}_{n}{ext}"


def get_runs_dir():
    """Absolute runs dir (so runs don't land in whatever dir your virtual env is based in) - a weird bug I kept running into."""
    runs_dir = os.path.abspath(RUNS_DIR)
    os.makedirs(runs_dir, exist_ok=True)
    return runs_dir


def get_video_info(video_path):
    """Return (width, height, fps) of a video."""
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return w, h, fps


def reencode_for_web(video_path, out_path=None):
    """Re-encode an OpenCV-written (mp4v) video to H.264 so browsers/Streamlit can play it.

    Uses PyAV (already a dependency). Falls back to returning the original path with a
    warning if no H.264 encoder is available, rather than failing the whole analysis.
    """
    if out_path is None:
        root, _ = os.path.splitext(video_path)
        out_path = f"{root}_web.mp4"
    try:
        import av
    except ImportError:
        print("[utils] PyAV not installed; leaving video as-is (may not play in a browser)")
        return video_path

    for codec in ("libx264", "h264_videotoolbox", "h264"):
        try:
            with av.open(video_path) as inp, av.open(out_path, "w") as out:
                vs = inp.streams.video[0]
                rate = vs.average_rate or 30
                ostream = out.add_stream(codec, rate=rate)
                ostream.width, ostream.height = vs.width, vs.height
                ostream.pix_fmt = "yuv420p"
                if codec == "libx264":
                    ostream.options = {"crf": "23", "preset": "veryfast"}
                for frame in inp.decode(vs):
                    out.mux(ostream.encode(frame.reformat(format="yuv420p")))
                out.mux(ostream.encode())   # flush
            return out_path
        except Exception as e:                       # try the next encoder
            err = e
    print(f"[utils] H.264 re-encode failed ({err}); leaving video as-is")
    return video_path


def resize_video(video_path, out_path, size):
    """Write a copy of the video resized (stretched) to size = (width, height)."""
    _, _, fps = get_video_info(video_path)
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, size))
    cap.release()
    writer.release()
    return out_path