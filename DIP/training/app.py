import hashlib
import io
import subprocess
import sys
import tempfile
import threading
from time import perf_counter
from pathlib import Path

import onnxruntime as ort
import pandas as pd
import PIL
import streamlit as st
from PIL import Image

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(REPO_ROOT / "DIP" / "training" / "src"))
sys.path.insert(0, str(REPO_ROOT / "CN" / "src"))

EDGE_MODEL = (
    REPO_ROOT / "model_share/deploy/model_int8.onnx"
)
EDGE_LABELS = (
    REPO_ROOT / "model_share/deploy/labels.json"
)
EDGE_PREPROCESSING = (
    REPO_ROOT / "model_share/deploy/preprocessing.json"
)
POLICY_PATH = (
    REPO_ROOT / "CN/results/cn_edge_fog/policy_tree.joblib"
)


def _sha256(path: Path) -> str:
    if not path.is_file():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


EDGE_MODEL_SHA256 = _sha256(EDGE_MODEL)
GIT_COMMIT = _git_commit()
MANIFEST_PATH = REPO_ROOT / "DIP/training/data/manifests/quality_features.csv"


@st.cache_data(show_spinner=False)
def load_demo_reference() -> dict[str, tuple[str, str]]:
    if not MANIFEST_PATH.is_file():
        return {}
    try:
        frame = pd.read_csv(
            MANIFEST_PATH,
            usecols=["image_id", "class_label", "severity_label"],
            dtype={"image_id": str},
        )
    except Exception:
        return {}
    return {
        str(row.image_id).zfill(8): (
            str(row.class_label),
            str(row.severity_label),
        )
        for row in frame.itertuples(index=False)
    }


FOG_CHECKPOINTS = [
    REPO_ROOT / "DIP/training/checkpoints/"
    "effb0_224_bs64_mixed_focal_reran/best.pt",

    REPO_ROOT / "DIP/training/checkpoints/"
    "effb0_224_bs64_mixed_eff/best.pt",

    REPO_ROOT / "DIP/training/checkpoints/"
    "effb0_224_bs64_mixed/best.pt",
]

# --------------------------------------------------
# STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WBC Classification | Edge–Fog AI",
    page_icon="🔬",
    layout="wide"
)

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp, [data-testid="stHeader"] { background: #0d151c; color: #e6f1f4; }
.stApp h1, .stApp h2, .stApp h3 { color: #e6f1f4; }
.stApp h1 { font-size: clamp(1.65rem, 4vw, 2.5rem); }
[data-testid="stMetric"] { background: #16252e; border: 1px solid #29434c; border-radius: .6rem; padding: .75rem; }
[data-testid="stMetricValue"] { color: #75e3d2; font-size: clamp(1.1rem, 3vw, 1.8rem); }
[data-testid="stBaseButton-primary"] { background: #75e3d2; border-color: #75e3d2; color: #0d151c; }
[data-testid="stBaseButton-primary"]:hover { background: #abf6e9; color: #0d151c; }
[role="progressbar"] > div > div { background-color: #52cbb8; }
</style>
""", unsafe_allow_html=True)
st.title("WBC Classification | Edge–Fog AI")
st.caption("Made by A. Haneeth and Nivrutha Varshini · IIIT Raichur")

st.write(
    "13-class white blood cell classification using image quality "
    "assessment and adaptive Edge–Fog routing."
)

st.info(
    "Research prototype: predictions are experimental and "
    "must not be used as a clinical diagnosis."
)

# --------------------------------------------------
# IMPORT PROJECT MODULES
# --------------------------------------------------

try:
    from cn.edge.local_predictor import OnnxEdgePredictor
    from cn.edge.policy import LearnedPolicy
    from cn.edge.profiles import get
    from cn.client import FogClient
    from cn.server import FogServer
    from cn.fog_backend import TorchFogBackend

    from quality.degradation import describe_quality
    from quality.features import extract_image_features

except Exception as e:
    st.error(f"Unable to import project modules: {e}")
    st.stop()


# --------------------------------------------------
# LOAD EDGE, POLICY AND FOG SERVER ONCE
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading Edge and Fog models...")
def load_pipeline():

    required_paths = [
        EDGE_MODEL,
        EDGE_LABELS,
        EDGE_PREPROCESSING,
        POLICY_PATH,
        *FOG_CHECKPOINTS
    ]

    missing = [str(p) for p in required_paths if not p.is_file()]

    if missing:
        raise FileNotFoundError(
            "Required model files are missing:\n" + "\n".join(missing)
        )

    # Load INT8 Edge model
    edge = OnnxEdgePredictor(
        model_path=str(EDGE_MODEL),
        labels_path=str(EDGE_LABELS),
        preprocessing_path=str(EDGE_PREPROCESSING),
        predict_script=str(
            REPO_ROOT / "model_share/deploy/predict.py"
        ),
        threads=1
    )

    # Load saved learned routing policy
    policy = LearnedPolicy.load(str(POLICY_PATH))

    # Load three-checkpoint Fog ensemble
    fog_backend = TorchFogBackend(
        [str(p) for p in FOG_CHECKPOINTS],
        device="cpu",
        tta="full",
        model_name="fog_ensemble",
        num_threads=2,
        warmup=False
    )

    # Start real TCP Fog server
    server = FogServer(
        "127.0.0.1",
        0,
        backend=fog_backend,
        timeout_s=180.0
    )

    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True
    )

    server_thread.start()

    host, port = server.server_address

    # Create TCP client
    fog_client = FogClient(
        host=host,
        port=port,
        timeout_s=180.0,
        connect_timeout_s=10.0
    )

    return {
        "edge": edge,
        "policy": policy,
        "fog_client": fog_client,
        "server": server,
        "server_thread": server_thread,
        "fog_lock": threading.Lock(),
        "fog_backend": fog_backend
    }




PROFILES = {"WiFi": "wifi", "5G": "5g", "Poor WiFi": "poor_wifi", "LPWAN": "lpwan"}
FEATURES = {
    "laplacian_variance": ("Laplacian variance", "Variance of the grayscale Laplacian."),
    "median_filter_residual": ("Median-filter residual", "Mean absolute change after a 3 × 3 median filter."),
    "brightness": ("Brightness", "Mean grayscale intensity."),
    "contrast": ("Contrast", "Standard deviation of grayscale intensity."),
    "extreme_pixel_percentage": ("Extreme pixels (%)", "Percentage of grayscale pixels at or below 5 or at or above 250."),
    "rgb_colour_variation": ("RGB colour variation", "Mean of the three colour-channel standard deviations."),
    "edge_density": ("Edge density (%)", "Percentage of pixels detected as edges by Canny at thresholds 100 and 200."),
}


def section(title):
    st.divider()
    st.subheader(title)


def milliseconds(value):
    return f"{value:,.2f} ms"


def show_top3(items):
    st.markdown("**Top-3 predictions**")
    for item in items:
        if isinstance(item, dict):
            label = item.get("label", item.get("class", item.get("predicted_class", "Unknown")))
            score = item.get("confidence", item.get("probability", item.get("score", 0)))
        else:
            label, score = item[:2]
        st.progress(float(score), text=f"{label} · {float(score):.2%}")


def classify_on_fog(pipeline, path, image_name):
    with st.spinner("Sending the image to Fog over localhost TCP..."):
        with pipeline["fog_lock"]:
            result = pipeline["fog_client"].classify(path, image_id=image_name)
        if not result.get("integrity_ok", False):
            raise RuntimeError("Image integrity verification failed.")
    return result


def run_analysis(pipeline, image_bytes, image_name, profile_name, suffix):
    started = perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / f"image{suffix}")
        Path(path).write_bytes(image_bytes)
        with st.spinner("Extracting image quality features..."):
            features = extract_image_features(path)
            quality = describe_quality(features)
        with st.spinner("Running the Edge INT8 model..."):
            edge = pipeline["edge"].predict(path)
            decision = pipeline["policy"].decide(features, edge, get(profile_name))

        action = decision.value.lower()
        fog = None
        fog_error = None
        if action == "offload":
            try:
                fog = classify_on_fog(pipeline, path, image_name)
            except Exception as error:
                fog_error = str(error)
        elif action != "local":
            raise RuntimeError(f"Unknown routing decision: {action}")

        pipeline_ms = (perf_counter() - started) * 1000.0

    return {
        "features": features,
        "quality": quality,
        "edge": edge,
        "action": action,
        "fog": fog,
        "fog_error": fog_error,
        "pipeline_ms": pipeline_ms,
    }


def show_fog_comparison(analysis, image_bytes, image_name, suffix, image_index):
    if st.button("Run Fog prediction", key=f"manual_fog_{image_index}"):
        analysis.pop("manual_fog", None)
        try:
            pipeline = load_pipeline()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"image{suffix}"
                path.write_bytes(image_bytes)
                analysis["manual_fog"] = classify_on_fog(pipeline, str(path), image_name)
        except Exception as error:
            st.error(f"On-demand Fog prediction failed. {error}")

    fog = analysis.get("manual_fog")
    if fog is not None:
        with st.container(border=True):
            st.markdown("**On-demand Fog prediction**")
            fog_class, confidence, exchange = st.columns(3)
            fog_class.metric("Fog class", fog["predicted_class"])
            confidence.metric("Fog confidence", f"{fog['confidence']:.2%}")
            exchange.metric("TCP/Fog exchange", milliseconds(fog["total_ms"]))
            show_top3(fog["top3"])


def show_quality(analysis, image_name):
    section("2. Image Quality Assessment")
    rows = [
        {"Quality feature": label, "Value": analysis["features"][key]}
        for key, (label, _) in FEATURES.items()
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={"Value": st.column_config.NumberColumn(format="%.6f")},
    )
    with st.expander("Feature definitions"):
        for label, definition in FEATURES.values():
            st.markdown(f"**{label}** · {definition}")
    quality = analysis["quality"]
    appearance, severity = st.columns(2)
    appearance.metric("Estimated appearance", quality["appearance"])
    severity.metric("Estimated severity band", quality["severity"])
    st.caption(f"{quality['summary']}. Estimated from image-quality features.")
    reference = load_demo_reference().get(Path(image_name).stem.zfill(8))
    if reference is not None:
        demo_class, demo_severity = reference
        st.info(
            f"Filename match in dataset manifest: class **{demo_class}**, "
            f"dataset severity **{demo_severity}**."
        )


def show_analysis(analysis, selected_profile, image_bytes, image_name, suffix, image_index):
    show_quality(analysis, image_name)

    edge = analysis["edge"]
    section("3. Learned Edge/Fog Routing")
    local = analysis["action"] == "local"
    source = "Edge INT8" if local else "Fog ensemble"
    route = "LOCAL" if local else "OFFLOAD"
    st.info(f"**{route} · {source}** · {selected_profile}")
    if local:
        st.caption("Image quality → Edge INT8 → Learned policy → Edge result")
    else:
        st.caption("Image quality → Edge INT8 → Learned policy → Localhost TCP → Fog ensemble")

    section("4. Final WBC Classification Result")
    fog = analysis["fog"]
    final = edge if local else fog
    if final is None:
        st.error(f"Fog classification failed on localhost TCP (127.0.0.1). {analysis['fog_error']}")
    else:
        with st.container(border=True):
            final_class, confidence, prediction_source = st.columns(3)
            final_class.metric("WBC class", final["predicted_class"])
            confidence.metric("Confidence", f"{final['confidence']:.2%}")
            prediction_source.metric("Prediction source", source)
            show_top3(final["top3"])
        st.caption(
            "Confidence is the model’s score for the selected class. "
            "Lower scores indicate more uncertainty."
        )

    if local:
        show_fog_comparison(analysis, image_bytes, image_name, suffix, image_index)

    with st.expander("Edge prediction used for routing"):
        st.caption("The learned policy uses the Edge INT8 prediction for every image.")
        edge_class, edge_score, edge_time = st.columns(3)
        edge_class.metric("Edge class", edge["predicted_class"])
        edge_score.metric("Edge confidence", f"{edge['confidence']:.2%}")
        edge_time.metric("Edge inference", milliseconds(edge["latency_ms"]))
        show_top3(edge["top3"])

    section("5. Performance and Communication")
    st.caption(f"Predefined network profile · {selected_profile}")
    edge_timing, fog_timing, pipeline_timing = st.columns(3)
    edge_timing.metric("Edge inference", milliseconds(edge["latency_ms"]))
    if fog is not None:
        fog_timing.metric("TCP/Fog exchange", milliseconds(fog["total_ms"]))
    if final is not None:
        pipeline_timing.metric("Analysis pipeline", milliseconds(analysis["pipeline_ms"]))
        st.caption(
            "Pipeline time is measured from preparing the validated upload for analysis "
            "through the final result. It includes quality extraction, Edge inference, "
            "routing, and any Fog call. Model startup, upload to Streamlit, "
            "image validation, and page rendering are outside this timer."
        )

    if local:
        st.info("The learned policy completed this analysis on Edge.")
    elif fog is not None:
        st.markdown("**TCP communication · Localhost (127.0.0.1)**")
        upload, inference, download = st.columns(3)
        upload.metric("Upload", milliseconds(fog["upload_ms"]))
        inference.metric("Fog inference", milliseconds(fog["latency_ms"]))
        download.metric("Download (derived)", milliseconds(fog["download_ms"]))
        st.caption(
            "The TCP client times the exchange from the file metadata request through "
            "the verified result. Download is calculated from the exchange time after "
            "subtracting upload and server processing."
        )
        sent, received, integrity = st.columns(3)
        sent.metric("Bytes sent", f"{fog['bytes_sent']:,d}")
        received.metric("Bytes received", f"{fog['bytes_received']:,d}")
        integrity.metric("TCP image integrity", "Verified")


def prepare_image(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as check:
        image_format = check.format
        width, height = check.size
        if image_format not in {"JPEG", "PNG"}:
            raise ValueError("Choose a JPEG or PNG image.")
        if min(width, height) < 10:
            raise ValueError("The image must be at least 10 × 10 pixels.")
        check.verify()
    with Image.open(io.BytesIO(image_bytes)) as original:
        preview = original.convert("RGB")
        preview.thumbnail((300, 240))
    suffix = ".png" if image_format == "PNG" else ".jpg"
    return preview, f"{width} × {height} px · {image_format}", suffix


def analyze_batch(images, profile_name):
    try:
        pipeline = load_pipeline()
    except Exception as error:
        st.error(f"Unable to initialize the Edge and Fog models or the TCP server. {error}")
        return {}

    results = {}
    valid_images = [(index, image) for index, image in enumerate(images) if "error" not in image]
    progress = st.progress(0, text=f"Analyzing {len(valid_images)} images…")
    for completed, (index, image) in enumerate(valid_images, start=1):
        try:
            analysis = run_analysis(
                pipeline, image["bytes"], image["name"], profile_name, image["suffix"],
            )
        except Exception as error:
            results[index] = {"error": f"Image analysis failed. {error}"}
        else:
            results[index] = {"analysis": analysis}
        progress.progress(completed / len(valid_images), text=f"Analyzed {completed} of {len(valid_images)}")
    progress.empty()
    return results


section("1. Network Configuration")
selected_profile = st.selectbox(
    "Network profile",
    list(PROFILES),
    help="Predefined inputs to the learned routing policy. These profiles do not measure your connection.",
)
profile_name = PROFILES[selected_profile]

section("Upload WBC Images")
max_images = 10
uploaded_files = st.file_uploader(
    f"Choose up to {max_images} WBC images", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
)
st.session_state.setdefault("wbc_batch", None)

if not uploaded_files:
    st.session_state.wbc_batch = None
elif len(uploaded_files) > max_images:
    st.session_state.wbc_batch = None
    st.error(f"You selected {len(uploaded_files)} images. Remove images until {max_images} or fewer remain.")
else:
    images = [{"name": upload.name, "bytes": upload.getvalue()} for upload in uploaded_files]
    batch_key = (profile_name, tuple(
        (image["name"], hashlib.sha256(image["bytes"]).hexdigest()) for image in images
    ))
    batch = st.session_state.wbc_batch
    if batch is None or batch["key"] != batch_key:
        for image in images:
            try:
                preview, dimensions, suffix = prepare_image(image["bytes"])
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
                image["error"] = f"Unable to read the uploaded image. {error}"
            else:
                image.update(preview=preview, dimensions=dimensions, suffix=suffix)
        previews = [{key: value for key, value in image.items() if key != "bytes"} for image in images]
        batch = {"key": batch_key, "previews": previews, "results": {}}
        st.session_state.wbc_batch = batch
    for image, details in zip(images, batch["previews"]):
        image.update(details)

    valid_count = sum("error" not in image for image in images)
    button_label = "Analyze image" if valid_count == 1 else f"Analyze {valid_count} images"
    if st.button(button_label, type="primary", disabled=valid_count == 0):
        batch["results"] = analyze_batch(images, profile_name)

    tabs = st.tabs([f"Image {index}" for index in range(1, len(images) + 1)])
    for index, (tab, image) in enumerate(zip(tabs, images)):
        with tab:
            st.text(image["name"])
            if "error" in image:
                st.error(image["error"])
                continue
            with st.container(border=True):
                preview_column, file_column = st.columns(2)
                preview_column.image(image["preview"])
                file_column.write(image["dimensions"])
                file_column.caption(f"Original upload · {len(image['bytes']):,d} bytes")
            result = batch["results"].get(index)
            if result is None:
                continue
            if "error" in result:
                st.error(result["error"])
            else:
                show_analysis(
                    result["analysis"], selected_profile, image["bytes"], image["name"],
                    image["suffix"], index,
                )

st.divider()
st.caption(
    f"Build `{GIT_COMMIT}` | Edge model SHA-256 `{EDGE_MODEL_SHA256}` | "
    f"onnxruntime {ort.__version__} | Pillow {PIL.__version__}"
)
