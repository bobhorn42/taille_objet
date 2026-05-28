import math
import uuid
import numpy as np
import cv2
import streamlit as st

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from ultralytics import YOLO

# -----------------------------
# CONFIG STREAMLIT
# -----------------------------
st.set_page_config(page_title="Mesure d'objets via caméra", layout="wide")
st.title("📏 Mesure largeur/hauteur via caméra mobile (calibrable)")

st.markdown(
    """
Cette démo :
1. détecte objets/personnes (YOLO),
2. dessine des rectangles,
3. permet de sélectionner un rectangle,
4. estime largeur/hauteur à partir d'une calibration de référence.
"""
)

# -----------------------------
# ETAT SESSION
# -----------------------------
if "calibration_done" not in st.session_state:
    st.session_state.calibration_done = False
if "pixels_per_unit" not in st.session_state:
    st.session_state.pixels_per_unit = None  # px / cm (ou autre unité)
if "unit_name" not in st.session_state:
    st.session_state.unit_name = "cm"
if "selected_id" not in st.session_state:
    st.session_state.selected_id = None
if "last_detections" not in st.session_state:
    st.session_state.last_detections = []

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.header("⚙️ Paramètres")

    model_name = st.selectbox("Modèle YOLO", ["yolov8n.pt", "yolov8s.pt"], index=0)
    conf_thresh = st.slider("Seuil de confiance", 0.1, 0.95, 0.35, 0.05)

    st.subheader("Calibration")
    unit_name = st.text_input("Nom de l'unité", value=st.session_state.unit_name)
    st.session_state.unit_name = unit_name.strip() if unit_name.strip() else "cm"

    known_w = st.number_input(f"Largeur réelle de l'objet de référence ({st.session_state.unit_name})",
                              min_value=0.1, value=8.56, step=0.1)
    known_h = st.number_input(f"Hauteur réelle de l'objet de référence ({st.session_state.unit_name})",
                              min_value=0.1, value=5.40, step=0.1)

    st.caption("Exemple : carte bancaire ~ 8.56 x 5.40 cm")

    do_calibration = st.checkbox("Mode calibration (sélectionner l'objet de référence)", value=False)
    st.markdown("---")
    st.caption("Astuce : placez l'objet de référence dans le même plan que l'objet à mesurer.")

# -----------------------------
# CHARGEMENT MODELE
# -----------------------------
@st.cache_resource
def load_model(name):
    return YOLO(name)

model = load_model(model_name)

# -----------------------------
# OUTILS
# -----------------------------
def iou(boxA, boxB):
    # box: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    areaA = max(1, (boxA[2]-boxA[0]) * (boxA[3]-boxA[1]))
    areaB = max(1, (boxB[2]-boxB[0]) * (boxB[3]-boxB[1]))
    return inter / float(areaA + areaB - inter)

def color_for_class(cls_name: str):
    # Couleurs stables par classe
    seed = abs(hash(cls_name)) % 255
    return (int((seed * 53) % 255), int((seed * 97) % 255), int((seed * 193) % 255))

def estimate_size_from_bbox(bbox, px_per_unit):
    x1, y1, x2, y2 = bbox
    w_px = max(1.0, x2 - x1)
    h_px = max(1.0, y2 - y1)
    w_real = w_px / px_per_unit
    h_real = h_px / px_per_unit
    return w_real, h_real

# -----------------------------
# PROCESSEUR VIDEO
# -----------------------------
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.prev_tracks = []   # [{"id":..., "bbox":[...], "cls":"person"}]
        self.next_id = 1

    def assign_ids(self, detections):
        # Petit tracking par IoU (simple, non robuste)
        assigned = []
        used_prev = set()

        for det in detections:
            best_iou = 0
            best_j = -1
            for j, tr in enumerate(self.prev_tracks):
                if j in used_prev:
                    continue
                if tr["cls"] != det["cls"]:
                    continue
                val = iou(tr["bbox"], det["bbox"])
                if val > best_iou:
                    best_iou = val
                    best_j = j

            if best_j >= 0 and best_iou > 0.3:
                det_id = self.prev_tracks[best_j]["id"]
                used_prev.add(best_j)
            else:
                det_id = self.next_id
                self.next_id += 1

            det["id"] = det_id
            assigned.append(det)

        self.prev_tracks = [{"id":d["id"], "bbox":d["bbox"], "cls":d["cls"]} for d in assigned]
        return assigned

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # inférence YOLO
        results = model.predict(img, conf=conf_thresh, verbose=False)
        dets = []
        if len(results) > 0:
            r = results[0]
            names = r.names
            if r.boxes is not None and len(r.boxes) > 0:
                for b in r.boxes:
                    cls_id = int(b.cls[0].item())
                    conf = float(b.conf[0].item())
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    cls_name = names.get(cls_id, str(cls_id))
                    dets.append({
                        "cls": cls_name,
                        "conf": conf,
                        "bbox": [x1, y1, x2, y2]
                    })

        # assign IDs
        dets = self.assign_ids(dets)
        st.session_state.last_detections = dets

        selected_id = st.session_state.selected_id
        px_per_unit = st.session_state.pixels_per_unit
        unit = st.session_state.unit_name

        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            cls_name = d["cls"]
            did = d["id"]
            conf = d["conf"]

            col = color_for_class(cls_name)
            thickness = 2

            # Surbrillance si sélectionné
            if selected_id is not None and did == selected_id:
                col = (0, 255, 255)
                thickness = 3

            cv2.rectangle(img, (x1, y1), (x2, y2), col, thickness)

            label = f"{cls_name} #{did} ({conf:.2f})"

            # Si calibré, afficher dimensions estimées
            if px_per_unit is not None:
                w_real, h_real = estimate_size_from_bbox(d["bbox"], px_per_unit)
                label += f" | {w_real:.1f} x {h_real:.1f} {unit}"

            cv2.putText(img, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        return frame.from_ndarray(img, format="bgr24")

# -----------------------------
# WEBRTC (caméra mobile via navigateur)
# -----------------------------
rtc_configuration = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

ctx = webrtc_streamer(
    key="object-measure",
    video_processor_factory=VideoProcessor,
    rtc_configuration=rtc_configuration,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

# -----------------------------
# CONTROLES UI
# -----------------------------
st.subheader("🎯 Sélection d’un rectangle détecté")

detections = st.session_state.last_detections
if detections:
    options = [f'#{d["id"]} - {d["cls"]} ({d["conf"]:.2f})' for d in detections]
    id_map = {f'#{d["id"]} - {d["cls"]} ({d["conf"]:.2f})': d["id"] for d in detections}
    selected_label = st.selectbox("Choisissez l'objet/personne", options)
    st.session_state.selected_id = id_map[selected_label]
else:
    st.info("Aucune détection pour le moment.")

# Calibration action
st.subheader("🧪 Calibration")

if do_calibration:
    st.write("1) Placez l'objet de référence dans l'image.")
    st.write("2) Sélectionnez son rectangle dans la liste ci-dessus.")
    if st.button("Calibrer avec l'objet sélectionné"):
        sid = st.session_state.selected_id
        target = None
        for d in st.session_state.last_detections:
            if d["id"] == sid:
                target = d
                break

        if target is None:
            st.warning("Objet sélectionné introuvable dans la frame courante.")
        else:
            x1, y1, x2, y2 = target["bbox"]
            w_px = max(1.0, x2 - x1)
            h_px = max(1.0, y2 - y1)

            # On moyenne largeur et hauteur pour robustesse simple
            px_per_unit_w = w_px / known_w
            px_per_unit_h = h_px / known_h
            px_per_unit = (px_per_unit_w + px_per_unit_h) / 2.0

            st.session_state.pixels_per_unit = px_per_unit
            st.session_state.calibration_done = True

            st.success(
                f"Calibration faite : {px_per_unit:.3f} px/{st.session_state.unit_name}"
            )
else:
    st.caption("Activez 'Mode calibration' dans la barre latérale pour calibrer.")

if st.session_state.calibration_done:
    st.success(
        f"Calibration active : {st.session_state.pixels_per_unit:.3f} px/{st.session_state.unit_name}"
    )
    if st.button("Réinitialiser la calibration"):
        st.session_state.calibration_done = False
        st.session_state.pixels_per_unit = None
        st.info("Calibration réinitialisée.")
