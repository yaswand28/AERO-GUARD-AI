
import csv
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import streamlit.components.v1 as components
from ultralytics import YOLO
from pathlib import Path
from services.crack_detector import analyze_surface_image
from datetime import datetime
HISTORY_FILE = (
    Path(__file__).resolve().parent
    / "reports"
    / "inspection_history.csv"
)
def load_inspection_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))
    except (OSError, csv.Error):
        return []

# ---------- MAINTENANCE STORAGE ----------
MAINTENANCE_FILE = (
    Path(__file__).resolve().parent
    / "reports"
    / "maintenance_history.csv"
)


def load_maintenance_history():
    if not MAINTENANCE_FILE.exists():
        return []

    try:
        with open(
            MAINTENANCE_FILE,
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            return list(csv.DictReader(file))
    except (OSError, csv.Error):
        return []


def save_maintenance_history(records):
    MAINTENANCE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "Time",
        "Asset",
        "Category",
        "Priority",
        "Notes",
    ]

    with open(
        MAINTENANCE_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(records)


def save_inspection_history(history):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["date", "defects", "confidence", "status"]

    with open(HISTORY_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
if "inspection_history" not in st.session_state:
    st.session_state.inspection_history = load_inspection_history()
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "runs"
    / "detect"
    / "aero_guard_experiment"
    / "weights"
    / "best.pt"
)

@st.cache_resource
def load_damage_model():
    if MODEL_PATH.exists():
        return YOLO(str(MODEL_PATH))
    return None

st.set_page_config(
    page_title="AERO GUARD AI | Aerospace Command",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- PREMIUM CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
 --bg:#070b14; --panel:#101827; --border:#24344b;
 --cyan:#55e6ff; --blue:#648bff; --muted:#91a3bd;
}
html,body,[class*="css"] {font-family:Inter,sans-serif;}
.stApp {
 background:radial-gradient(ellipse at 78% 0%,#172947 0%,transparent 38%),#070b14;
 color:#f3f7ff;
}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#0c1423,#080d17);
 border-right:1px solid #23324a;
}
[data-testid="stSidebar"] * {color:#dce8fa;}
.block-container {max-width:1550px;padding-top:2rem;padding-bottom:3rem;}
h1,h2,h3 {color:#f4f7ff!important;letter-spacing:-.7px;}
p,label {color:#b4c3d8;}
[data-testid="stMetric"] {
 background:linear-gradient(145deg,#142136,#0d1523);
 border:1px solid #293c55;
 padding:19px;border-radius:16px;
 box-shadow:0 10px 30px #0002;
 transition:transform .25s,border-color .25s;
}
[data-testid="stMetric"]:hover {
 transform:translateY(-4px);border-color:#55e6ff88;
}
[data-testid="stMetricLabel"] {color:#9caec8!important;}
[data-testid="stMetricValue"] {color:#f5f8ff!important;font-weight:800;}
.stButton>button {
 border:1px solid #50dff5;
 border-radius:10px;
 background:linear-gradient(110deg,#42d7ed,#6387ff);
 color:#06101b;font-weight:800;
 transition:all .25s;
}
.stButton>button:hover {transform:translateY(-2px);box-shadow:0 0 24px #40dff544;}
.stSelectbox div[data-baseweb="select"]>div,
.stTextInput input,.stTextArea textarea {
 background:#101b2b;color:#f4f8ff;border-color:#2c405a;
 border-radius:10px;
}
hr {border-color:#25344b;}
.ag-eyebrow {
 color:#5be7ff;font-size:10px;font-weight:800;letter-spacing:2.8px;
}
.ag-title {font-size:32px;font-weight:900;letter-spacing:-1.5px;color:#f5f8ff;}
.ag-sub {font-size:13px;color:#91a5c1;line-height:1.8;}
.ag-hero {
 background:linear-gradient(110deg,#142c46,#111e33 56%,#1a2040);
 border:1px solid #34516e;border-radius:22px;padding:26px;
 position:relative;overflow:hidden;margin-bottom:20px;
}
.ag-hero:after {
 content:"";position:absolute;width:220px;height:220px;right:-70px;top:-100px;
 border:1px solid #55e6ff33;border-radius:50%;
 box-shadow:0 0 0 24px #55e6ff08,0 0 0 50px #55e6ff05;
}
.ag-card {
 background:linear-gradient(145deg,#121e30,#0c1421);
 border:1px solid #273951;border-radius:16px;padding:19px;
 transition:all .25s;min-height:120px;
}
.ag-card:hover {border-color:#55e6ff88;transform:translateY(-3px);}
.ag-label {font-size:10px;letter-spacing:1.7px;color:#91a6c3;font-weight:700;}
.ag-number {font-size:27px;font-weight:900;color:#f2f7ff;margin-top:12px;}
.ag-caption {font-size:11px;color:#8298b6;margin-top:7px;}
.ag-pill {
 display:inline-block;padding:6px 10px;border-radius:30px;
 background:#10372e;color:#69e8b6;font-size:10px;font-weight:800;
 border:1px solid #28634f;
}
.ag-section {font-size:18px;font-weight:800;color:#f3f7ff;margin:22px 0 12px;}
.ag-panel {
 background:#101a29;border:1px solid #26374e;border-radius:16px;
 padding:18px;margin-bottom:12px;
}
.ag-alert {
 background:#301d27;border:1px solid #71404e;border-radius:12px;
 padding:13px;color:#ffc4ce;font-size:12px;
}
div[data-testid="stFileUploader"] {
 background:#101a29;border:1px dashed #45627e;border-radius:14px;padding:12px;
}
.stRadio label {font-size:13px;}

/* ---------- PREMIUM MOTION UPGRADE ---------- */
@keyframes agFadeUp {
    from {
        opacity: 0;
        transform: translateY(14px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes agGlow {
    0%, 100% {
        box-shadow: 0 0 12px #55e6ff0a;
    }
    50% {
        box-shadow: 0 0 24px #55e6ff20;
    }
}

[data-testid="stMainBlockContainer"] {
    animation: agFadeUp 0.55s ease-out both;
}

.ag-hero {
    animation: agFadeUp 0.65s ease-out both,
               agGlow 5s ease-in-out infinite;
}

.ag-card,
[data-testid="stMetric"] {
    will-change: transform;
}

.stButton > button:focus-visible {
    outline: 2px solid #55e6ff;
    outline-offset: 3px;
}

[data-testid="stFileUploader"]:hover {
    border-color: #55e6ff;
    box-shadow: 0 0 18px #55e6ff12;
    transition: all 0.25s ease;
}

@media (prefers-reduced-motion: reduce) {
    [data-testid="stMainBlockContainer"],
    .ag-hero {
        animation: none;
    }

    .ag-card,
    [data-testid="stMetric"] {
        transition: none;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------- STATE & SIMULATED TELEMETRY ----------
if "seed" not in st.session_state:
    st.session_state.seed = 21
if "maintenance" not in st.session_state:
    st.session_state.maintenance = load_maintenance_history()

rng = np.random.default_rng(st.session_state.seed)
now = datetime.now()
times = pd.date_range(end=now, periods=60, freq="min")
vibration = np.clip(rng.normal(2.6, .28, 60), 1.5, 4.0)
temperature = np.clip(rng.normal(67, 2.0, 60), 60, 77)
stress = np.clip(rng.normal(43, 4.5, 60), 25, 58)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("""
    <div style="padding:10px 0 25px">
      <div style="font-size:30px">✈</div>
      <div style="font-size:22px;font-weight:900;color:white">
      AERO<span style="color:#55e6ff">GUARD</span></div>
      <div style="font-size:9px;letter-spacing:2.4px;color:#829bb9">
      AEROSPACE INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### COMMAND NAVIGATION")
    page = st.radio(
        "Pages",
        ["Overview", "Aircraft Radar", "Damage Inspection","Inspection History",
         "Sensor Intelligence", "Risk & Maintenance"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("##### CONNECTION STATUS")
    st.markdown('<span class="ag-pill">● SIMULATION ACTIVE</span>',
                unsafe_allow_html=True)
    st.markdown("<p style='font-size:11px;color:#8298b6'>"
                "No live aircraft connection</p>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<p style='font-size:10px;color:#637b99'>"
                "AERO GUARD AI · BUILD 02.6<br>PROTOTYPE ENVIRONMENT</p>",
                unsafe_allow_html=True)

# ---------- TOP BAR ----------
left, right = st.columns([3, 1])
with left:
    st.markdown('<div class="ag-eyebrow">MISSION CONTROL / AEROSPACE SYSTEMS</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="ag-title">{page}</div>', unsafe_allow_html=True)
    st.markdown('<div class="ag-sub">Structural intelligence · '
                'Inspection operations · Sensor monitoring</div>',
                unsafe_allow_html=True)
with right:
    st.markdown(
        '<div style="text-align:right;padding-top:12px">'
        '<span class="ag-pill">● SYSTEM READY</span><br><br>'
        f'<span style="font-size:11px;color:#8da2be">{now.strftime("%d %b %Y · %H:%M:%S")}</span>'
        '</div>', unsafe_allow_html=True
    )

st.write("")

# ---------- OVERVIEW ----------
if page == "Overview":
    st.markdown("""
    <div class="ag-hero">
      <div class="ag-eyebrow">NEXT-GENERATION AIRCRAFT MONITORING</div>
      <div style="font-size:29px;font-weight:900;margin-top:12px;color:#f5f8ff">
      Precision in every signal.<br>Confidence in every inspection.</div>
      <div class="ag-sub" style="margin-top:12px;max-width:680px">
      A unified aerospace workspace for structural image review, sensor trends
      and maintenance records. Explore the system through this interactive demo.
      </div>
      <div style="margin-top:18px"><span class="ag-pill">✦ PROTOTYPE ONLINE</span></div>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)
    metrics = [
        ("AIRCRAFT PROFILE", "01", "Demo asset"),
        ("IMAGES REVIEWED", "00", "Awaiting upload"),
        ("SENSOR CHANNELS", "03", "Simulated telemetry"),
        ("MAINTENANCE LOGS", str(len(st.session_state.maintenance)),
         "This session"),
    ]
    for col, (label, value, caption) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="ag-card">
              <div class="ag-label">{label}</div>
              <div class="ag-number">{value}</div>
              <div class="ag-caption">◈ {caption}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="ag-section">◈ Live systems overview</div>',
                unsafe_allow_html=True)
    a, b = st.columns([1.45, 1])

    with a:
        st.markdown('<div class="ag-panel"><b>Telemetry waveform</b>'
                    '<div class="ag-caption">SIMULATED SENSOR HISTORY</div></div>',
                    unsafe_allow_html=True)
        chart = pd.DataFrame({
            "Vibration": vibration,
            "Temperature": temperature,
            "Stress indicator": stress,
        }, index=times)
        st.line_chart(chart, height=300)
        st.caption("Demonstration readings only. Units and limits are illustrative.")

    with b:
        st.markdown('<div class="ag-section">System modules</div>',
                    unsafe_allow_html=True)
        for icon, name, detail in [
            ("◉", "Aircraft radar", "Animated radar visualization"),
            ("⌕", "Damage inspection", "Upload a surface image"),
            ("⌁", "Sensor intelligence", "Explore generated telemetry"),
            ("◇", "Maintenance", "Record inspection observations"),
        ]:
            st.markdown(f"""
            <div class="ag-card" style="margin-bottom:10px;min-height:0">
              <div style="display:flex;gap:13px;align-items:center">
                <div style="font-size:24px;color:#55e6ff">{icon}</div>
                <div><div style="font-weight:750;color:#f2f6ff">{name}</div>
                <div class="ag-caption">{detail}</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="ag-section">Operational notice</div>',
                unsafe_allow_html=True)
    st.info("Prototype mode is active. No real aircraft, avionics, or live sensors are connected.")

# ---------- ANIMATED RADAR ----------
elif page == "Aircraft Radar":
    st.markdown("### Structural monitoring radar")
    st.markdown('<span class="ag-pill">SIMULATED RADAR DISPLAY</span>',
                unsafe_allow_html=True)
    components.html("""
    <!DOCTYPE html><html><head><style>
    *{box-sizing:border-box}
    body{margin:0;background:#080d17;color:#eaf5ff;font-family:Arial,sans-serif}
    .wrap{display:flex;flex-direction:column;align-items:center;padding:15px}
    .radar{position:relative;width:min(78vw,390px);height:min(78vw,390px);
      border-radius:50%;overflow:hidden;
      border:1px solid #39dafa88;
      background:repeating-radial-gradient(circle,transparent 0 42px,#36d8f733 43px 44px),
      linear-gradient(90deg,transparent 49.7%,#38d8f733 50%,transparent 50.3%),
      linear-gradient(transparent 49.7%,#38d8f733 50%,transparent 50.3%),#091824;
      box-shadow:0 0 35px #23bfea18,inset 0 0 30px #23bfea12}
    .sweep{position:absolute;inset:0;border-radius:50%;
      background:conic-gradient(from 0deg,transparent 0deg,transparent 295deg,#36e5ff09 320deg,#36e5ff99 359deg,#36e5ff22 360deg);
      animation:spin 4s linear infinite}
    .axis{position:absolute;background:#39dafa28}
    .axis.x{height:1px;width:100%;top:50%}
    .axis.y{width:1px;height:100%;left:50%}
    .dot{position:absolute;width:8px;height:8px;border-radius:50%;
      background:#5cf3ff;box-shadow:0 0 12px #52f0ff;animation:pulse 2s infinite}
    .d1{top:29%;left:62%}.d2{top:65%;left:34%;animation-delay:.6s}
    .d3{top:43%;left:76%;animation-delay:1s}
    .center{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
      color:#dffbff;font-size:12px;letter-spacing:2px;text-shadow:0 0 10px #42eaff}
    .legend{margin-top:20px;display:flex;gap:22px;color:#8fa8c3;font-size:11px}
    .green{color:#5df2ba}.cyan{color:#55e6ff}
    .readout{margin-top:18px;color:#7e9bb8;font-size:10px;letter-spacing:2px}
    @keyframes spin{to{transform:rotate(360deg)}}
    @keyframes pulse{0%,100%{opacity:.45;transform:scale(.8)}50%{opacity:1;transform:scale(1.5)}}
    </style></head><body>
    <div class="wrap">
      <div class="radar"><div class="sweep"></div><div class="axis x"></div>
        <div class="axis y"></div><div class="dot d1"></div>
        <div class="dot d2"></div><div class="dot d3"></div>
        <div class="center">A G / 01</div>
      </div>
      <div class="legend"><span class="cyan">● Simulated signal</span>
      <span class="green">● System ready</span></div>
      <div class="readout">RADAR SWEEP · DEMONSTRATION MODE</div>
    </div></body></html>
    """, height=500)

    st.info("The radar is a visual animation only. Dots do not represent real aircraft or detected defects.")

# ---------- DAMAGE INSPECTION ----------

# ---------- DAMAGE INSPECTION ----------
elif page == "Damage Inspection":
    st.markdown("### AI Damage Inspection")
    st.caption("Experimental YOLO model · Research prototype only")

    model = load_damage_model()

    if model is None:
        st.error("Trained model not found. Check MODEL_PATH.")
    else:
        uploaded = st.file_uploader(
            "Upload aircraft surface image",
            type=["jpg", "jpeg", "png", "webp"],
            key="ai_damage_upload",
        )

        if uploaded is not None:
            st.image(
                uploaded,
                caption="Uploaded surface image",
                use_container_width=True,
            )

            if st.button("Run AI Inspection", type="primary"):
                with st.spinner("Analyzing image..."):
                    image = Image.open(uploaded).convert("RGB")
                    image_array = np.array(image)
                    results = model.predict(
                        source=image_array,
                        conf=0.25,
                        verbose=False,
)

                

                    result = results[0]
                    annotated = result.plot()
                    st.markdown("""
                    <div class="ag-card">
                    <div class="ag-label">AERO GUARD AI</div>
                    <h3>Inspection Analysis</h3>
                    <p style="color:#94a3b8;">
                    AI-powered aircraft surface defect assessment
                    </p>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("#### AI Prediction")
                defect_count = len(result.boxes)
                if defect_count > 0:
                    confidences = [
                        float(box.conf[0].item())
                        for box in result.boxes
                    ]
                    highest_confidence = max(confidences)

                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("Total Defects", defect_count)
                    metric2.metric(
                            "Highest Confidence",
                            f"{highest_confidence:.1%}"
                    )
                    metric3.metric("Inspection Status", "Review Required")
                else:
                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("Total Defects", 0)
                    metric2.metric("Highest Confidence", "N/A")
                    metric3.metric("Inspection Status", "No Detection")
                st.session_state.inspection_history.append({
                    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "defects": defect_count,
                    "confidence": (
                        f"{highest_confidence:.1%}"
                        if defect_count > 0
                        else "N/A"
                    ),
                    "status": (
                        "Review Required"
                        if defect_count > 0
                        else "No Detection"
                    ),
                })
                save_inspection_history(
                    st.session_state.inspection_history
                )

                inspection_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                report_lines = [
                    "AERO GUARD AI",
                    "AIRCRAFT SURFACE INSPECTION REPORT",
                    "=" * 48,
                    f"Inspection Date & Time: {inspection_time}",
                    "Inspection Method: YOLO-based visual detection",
                    "",
                    "INSPECTION SUMMARY",
                    "-" * 48,
                    f"Total Detected Defects: {defect_count}",
                ]

                if defect_count > 0:
                    confidences = [
                        float(box.conf[0].item())
                        for box in result.boxes
                    ]

                    report_lines.extend([
                        f"Highest Confidence: {max(confidences):.1%}",
                        "Inspection Status: REVIEW REQUIRED",
                        "",
                        "DETECTED DEFECTS",
                        "-" * 48,
                    ])

                    for index, box in enumerate(
                        result.boxes, start=1
                    ):
                        class_id = int(box.cls[0].item())
                        confidence = float(box.conf[0].item())
                        class_name = model.names[class_id]

                        report_lines.append(
                            f"{index}. Defect: {class_name}"
                        )
                        report_lines.append(
                            f"   Confidence: {confidence:.1%}"
                        )
                else:
                    report_lines.extend([
                        "Highest Confidence: N/A",
                        "Inspection Status: NO DETECTIONS",
                        "",
                        "No trained defect classes were detected "
                        "above the configured confidence threshold.",
                    ])

                report_lines.extend([
                    "",
                    "SAFETY & LIMITATIONS",
                    "-" * 48,
                    "This report contains experimental AI predictions.",
                    "Confidence is not the same as model accuracy.",
                    "No detection does not prove the aircraft is defect-free.",
                    "This report does not certify airworthiness or estimate",
                    "remaining service life. Qualified inspection is required.",
                ])

                st.download_button(
                    label="Download Professional Inspection Report",
                    data="\n".join(report_lines),
                    file_name="aero_guard_inspection_report.txt",
                    mime="text/plain",
                    type="primary",
                )
                st.image(
                    annotated,
                    caption="Predicted bounding boxes",
                    channels="BGR",
                    use_container_width=True,
                )

                if len(result.boxes) == 0:
                    st.info("No trained defect classes detected.")
                else:
                    for box in result.boxes:
                        class_id = int(box.cls[0].item())
                        confidence = float(box.conf[0].item())
                        class_name = model.names[class_id]

                        st.write(
                            f"**{class_name}** — "
                            f"Confidence: {confidence:.1%}"
                        )

                st.warning(
                    "Experimental predictions only. "
                    "Detection and confidence do not establish defect "
                    "severity, airworthiness, or remaining aircraft life. "
                    "Qualified inspection is required."
                )
elif page == "Inspection History":
    st.markdown("## Inspection History")
    st.caption("Previous AI inspection results from this session")

    history = st.session_state.inspection_history

    if history:
        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True,
        )
        history_df = pd.DataFrame(history)
        st.download_button(
            label="Download Inspection History CSV",
            data=history_df.to_csv(index=False),
            file_name="aero_guard_inspection_history.csv",
            mime="text/csv",
            type="primary",
        )
# ---------- SENSOR INTELLIGENCE ----------
elif page == "Sensor Intelligence":
    st.markdown("### Telemetry intelligence")
    st.info("All readings below are randomly generated simulation data.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vibration", f"{vibration[-1]:.2f}", "Simulated units")
    c2.metric("Temperature", f"{temperature[-1]:.1f} °C", "Simulated")
    c3.metric("Stress indicator", f"{stress[-1]:.1f}", "Illustrative units")
    data = pd.DataFrame({
        "Vibration": vibration,
        "Temperature": temperature,
        "Stress indicator": stress,
    }, index=times)
    st.markdown('<div class="ag-section">Sensor timeline</div>',
                unsafe_allow_html=True)
    st.line_chart(data, height=380)
    st.markdown("#### Recent samples")
    st.dataframe(data.tail(10).round(2), use_container_width=True)
    if st.button("↻ Generate new simulation"):
        st.session_state.seed += 1
        st.rerun()

# ---------- RISK & MAINTENANCE ----------
elif page == "Risk & Maintenance":
        # ---------- AI INSPECTION ANALYTICS ----------
    st.markdown("## AI Inspection Analytics")
    st.caption("Aircraft surface inspection performance overview")

    history = st.session_state.get("inspection_history", [])

    total_inspections = len(history)
    total_defects = 0
    confidence_values = []

    for item in history:
        try:
            total_defects += int(item.get("defects", 0))
        except (ValueError, TypeError):
            pass

        confidence = str(item.get("confidence", "N/A")).replace("%", "")
        try:
            confidence_values.append(float(confidence))
        except (ValueError, TypeError):
            pass

    average_confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Inspections", total_inspections)
    col2.metric("Total Detected Defects", total_defects)
    col3.metric(
        "Average Confidence",
        f"{average_confidence:.1f}%"
        if confidence_values else "N/A"
    )

    st.markdown("---")
        # ---------- DEFECT ANALYTICS CHART ----------
    st.markdown("### Defect Distribution")

    if history:
        defect_counts = {}

        for item in history:
            try:
                count = int(item.get("defects", 0))
                status = item.get("status", "Unknown")
                defect_counts[status] = (
                    defect_counts.get(status, 0) + count
                )
            except (ValueError, TypeError):
                continue

        if any(defect_counts.values()):
            chart_df = pd.DataFrame(
                list(defect_counts.items()),
                columns=["Inspection Status", "Defect Count"],
            ).set_index("Inspection Status")

            st.bar_chart(chart_df)
        else:
            st.info("No defects recorded in inspection history.")
    else:
        st.info("Run an AI inspection to populate the chart.")
    st.markdown("### Engineering review workspace")
    st.warning("This is not a certified airworthiness or remaining-life calculator.")
    st.markdown("#### Create a review record")
    asset = st.text_input("Asset reference", "DEMO-AIRCRAFT-01")
    category = st.selectbox("Inspection category", [
        "Surface inspection", "Sensor review", "Follow-up inspection", "Other"
    ])
    priority = st.selectbox("Review priority", [
        "Routine", "Needs review", "Urgent review"
    ])
    note = st.text_area("Engineering notes",
                        placeholder="Describe observations and recommended follow-up...")
    if st.button("＋ Save maintenance record"):
        if note.strip():
            st.session_state.maintenance.append({
                "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Asset": asset,
                "Category": category,
                "Priority": priority,
                "Notes": note.strip(),
            })
            save_maintenance_history(st.session_state.maintenance)
            st.success("Record saved for this session.")
        else:
            st.error("Enter an observation before saving.")
    st.markdown('<div class="ag-section">Maintenance history</div>',
                unsafe_allow_html=True)
    if st.session_state.maintenance:
        maintenance_df = pd.DataFrame(st.session_state.maintenance)
        st.dataframe(maintenance_df,
                     use_container_width=True,
                     hide_index=True,
        )
        maintenance_csv = maintenance_df.to_csv(index=False)

        st.download_button(
            label="Download Maintenance Records CSV",
            data=maintenance_csv,
            file_name="aero_guard_maintenance_records.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.caption("No maintenance records added in this session.")


# ---------- FOOTER ----------
st.divider()
st.markdown(
    '<div style="text-align:center;color:#657c9b;font-size:10px;letter-spacing:1px">'
    'AERO GUARD AI · AEROSPACE INTELLIGENCE PLATFORM · PROTOTYPE ONLY<br><br>'
    'SIMULATED TELEMETRY IS NOT REAL FLIGHT DATA OR SAFETY EVIDENCE'
    '</div>', unsafe_allow_html=True
)
