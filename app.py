# streamlit run app.py
import av
import cv2
import time
import numpy as np
import pandas as pd
import streamlit as st
from collections import deque
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

st.set_page_config(page_title="Mesure d'objet V2.1 (robuste+)", layout="wide")
st.title("📏 Mesure d'objet V2.1 (OpenCV + Streamlit)")
st.write("V2.1 : sélection référence, correction perspective, anti-jitter, orientation, mode photo.")

# =============================
# Session state init
# =============================
defaults = {
    "reset_counter": 0,
    "objects_info": [],
    "selected_ref_id": None,
    "last_measures": [],
    "captured_image_bgr": None,
    "last_capture_ts": 0.0
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =============================
# Sidebar controls
# =============================
st.sidebar.header("⚙️ Paramètres")

ref_width_cm = st.sidebar.number_input("Référence largeur (cm)", 0.1, 300.0, 8.56, 0.01)
ref_height_cm = st.sidebar.number_input("Référence hauteur (cm)", 0.1, 300.0, 5.40, 0.01)

min_contour_area = st.sidebar.slider("Aire min contour", 200, 40000, 1800, 100)
canny_t1 = st.sidebar.slider("Canny seuil 1", 0, 255, 50, 1)
canny_t2 = st.sidebar.slider("Canny seuil 2", 0, 255, 130, 1)
blur_k = st.sidebar.selectbox("Flou gaussien", [3, 5, 7, 9], index=2)
epsilon_factor = st.sidebar.slider("Approx polygone (epsilon*perim)", 0.005, 0.08, 0.02, 0.001)

st.sidebar.markdown("### 🎛️ Robustesse")
smooth_window = st.sidebar.slider("Fenêtre lissage (frames)", 1, 30, 8, 1)
max_center_dist = st.sidebar.slider("Distance max association ID (px)", 10, 200, 60, 5)

st.sidebar.markdown("### 📱 Orientation")
orientation_mode = st.sidebar.selectbox("Mode orientation", ["auto", "portrait", "landscape"], index=0)

st.sidebar.markdown("### 📸 Mode capture")
freeze_on_capture = st.sidebar.checkbox("Mesurer sur image capturée (figée)", value=True)

if st.sidebar.button("🔄 Reset calibration + tracking"):
    st.session_state.reset_counter += 1
    st.session_state.selected_ref_id = None
    st.session_state.last_measures = []

st.sidebar.info("Conseil précision : même plan, caméra perpendiculaire, bonne lumière.")

# =============================
# Utility functions
# =============================
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # TL
    rect[2] = pts[np.argmax(s)]   # BR
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]   # TR
    rect[3] = pts[np.argmax(d)]   # BL
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts.astype(np.float32))
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxW = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxH = int(max(heightA, heightB))

    maxW = max(2, maxW)
    maxH = max(2, maxH)

    dst = np.array([[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxW, maxH))
    return warped, rect

def apply_orientation(img, mode):
    if mode == "auto":
        return img
    h, w = img.shape[:2]
    if mode == "portrait" and w > h:
        # rotate 90 CW
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if mode == "landscape" and h > w:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img

def detect_candidate_quads(frame_bgr, min_area, t1, t2, blur_kernel, eps_factor):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    edges = cv2.Canny(gray, t1, t2)
    edges = cv2.dilate(edges, None, iterations=1)
    edges = cv2.erode(edges, None, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps_factor * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
        else:
            rect = cv2.minAreaRect(c)
            quad = cv2.boxPoints(rect).astype(np.float32)

        quad = order_points(quad)
        cx = int(np.mean(quad[:, 0]))
        cy = int(np.mean(quad[:, 1]))
        cands.append({"quad": quad, "area": float(area), "center": (cx, cy)})
    return cands

# =============================
# Tracker + smoother (in processor)
# =============================
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.last_reset_counter = 0
        self.frame_idx = 0
        self.next_track_id = 1
        self.tracks = {}  # id -> {"center":(x,y), "last_seen":frame_idx, "w_hist":deque, "h_hist":deque}
        self.max_missed = 20

        self.last_frame_for_capture = None

    def _match_and_assign_ids(self, candidates, max_dist):
        # greedy nearest-neighbor matching
        assigned = []
        used_track_ids = set()

        for c in candidates:
            cx, cy = c["center"]
            best_id = None
            best_d = 1e9
            for tid, t in self.tracks.items():
                if tid in used_track_ids:
                    continue
                tx, ty = t["center"]
                d = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if d < best_d and d <= max_dist:
                    best_d = d
                    best_id = tid

            if best_id is None:
                best_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[best_id] = {
                    "center": (cx, cy),
                    "last_seen": self.frame_idx,
                    "w_hist": deque(maxlen=st.session_state.get("smooth_window_live", 8)),
                    "h_hist": deque(maxlen=st.session_state.get("smooth_window_live", 8)),
                }
            else:
                self.tracks[best_id]["center"] = (cx, cy)
                self.tracks[best_id]["last_seen"] = self.frame_idx

            used_track_ids.add(best_id)
            c["id"] = best_id
            assigned.append(c)

        # Cleanup old tracks
        to_del = []
        for tid, t in self.tracks.items():
            if self.frame_idx - t["last_seen"] > self.max_missed:
                to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]

        return assigned

    def _process_measurement(self, img, candidates, selected_ref_id, ref_w_cm, ref_h_cm, smooth_window):
        # Reconfigure deque size if changed
        for tid in list(self.tracks.keys()):
            tr = self.tracks[tid]
            if tr["w_hist"].maxlen != smooth_window:
                old_w = list(tr["w_hist"])
                old_h = list(tr["h_hist"])
                tr["w_hist"] = deque(old_w[-smooth_window:], maxlen=smooth_window)
                tr["h_hist"] = deque(old_h[-smooth_window:], maxlen=smooth_window)

        ref_candidate = next((c for c in candidates if c["id"] == selected_ref_id), None) if selected_ref_id else None
        px_per_cm_x, px_per_cm_y = None, None

        if ref_candidate is not None:
            warped_ref, _ = four_point_transform(img, ref_candidate["quad"])
            h_ref_px, w_ref_px = warped_ref.shape[:2]
            px_per_cm_x = w_ref_px / ref_w_cm if ref_w_cm > 0 else None
            px_per_cm_y = h_ref_px / ref_h_cm if ref_h_cm > 0 else None

            cv2.drawContours(img, [ref_candidate["quad"].astype(int)], -1, (0, 255, 255), 2)
            rcx, rcy = ref_candidate["center"]
            cv2.putText(img, f"REF id={selected_ref_id}", (rcx - 60, rcy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        measures = []
        if px_per_cm_x and px_per_cm_y:
            for c in candidates:
                if c["id"] == selected_ref_id:
                    continue
                warped_obj, _ = four_point_transform(img, c["quad"])
                h_px, w_px = warped_obj.shape[:2]
                w_cm = w_px / px_per_cm_x
                h_cm = h_px / px_per_cm_y

                tid = c["id"]
                self.tracks[tid]["w_hist"].append(float(w_cm))
                self.tracks[tid]["h_hist"].append(float(h_cm))

                w_s = float(np.mean(self.tracks[tid]["w_hist"]))
                h_s = float(np.mean(self.tracks[tid]["h_hist"]))

                cv2.drawContours(img, [c["quad"].astype(int)], -1, (0, 255, 0), 2)
                cx, cy = c["center"]
                cv2.putText(img, f"id={tid} W:{w_s:.2f}cm", (cx - 85, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (50, 220, 50), 2)
                cv2.putText(img, f"H:{h_s:.2f}cm", (cx - 85, cy + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (50, 220, 50), 2)

                measures.append({
                    "id": int(tid),
                    "width_cm": round(w_s, 3),
                    "height_cm": round(h_s, 3),
                    "center_x": int(cx),
                    "center_y": int(cy),
                    "samples": len(self.tracks[tid]["w_hist"])
                })
        return img, measures, (ref_candidate is not None)

    def recv(self, frame):
        self.frame_idx += 1
        img = frame.to_ndarray(format="bgr24")
        self.last_frame_for_capture = img.copy()

        # Read live params
        min_area = st.session_state.get("min_contour_area_live", 1800)
        t1 = st.session_state.get("canny_t1_live", 50)
        t2 = st.session_state.get("canny_t2_live", 130)
        bk = st.session_state.get("blur_k_live", 7)
        epsf = st.session_state.get("epsilon_factor_live", 0.02)
        selected_ref_id = st.session_state.get("selected_ref_id", None)
        ref_w_cm = st.session_state.get("ref_width_cm_live", 8.56)
        ref_h_cm = st.session_state.get("ref_height_cm_live", 5.40)
        max_dist = st.session_state.get("max_center_dist_live", 60)
        smooth_window = st.session_state.get("smooth_window_live", 8)
        orient_mode = st.session_state.get("orientation_mode_live", "auto")
        reset_counter = st.session_state.get("reset_counter", 0)

        if reset_counter != self.last_reset_counter:
            self.tracks = {}
            self.next_track_id = 1
            st.session_state["last_measures"] = []
            self.last_reset_counter = reset_counter

        # Orientation lock
        img = apply_orientation(img, orient_mode)

        # Detect + track IDs
        cands = detect_candidate_quads(img, min_area, t1, t2, bk, epsf)
        cands = self._match_and_assign_ids(cands, max_dist=max_dist)

        # Publish detected objects info periodically
        if self.frame_idx % 4 == 0:
            st.session_state["objects_info"] = [
                {"id": c["id"], "area": round(c["area"], 1), "center_x": c["center"][0], "center_y": c["center"][1]}
                for c in cands
            ]

        # Measurements
        img, measures, ref_ok = self._process_measurement(
            img, cands, selected_ref_id, ref_w_cm, ref_h_cm, smooth_window
        )
        st.session_state["last_measures"] = measures

        # Draw IDs always
        for c in cands:
            cx, cy = c["center"]
            cv2.putText(img, f"#{c['id']}", (cx + 6, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 140, 0), 2)

        # Status
        if not ref_ok:
            msg = "Sélectionnez un ID comme référence."
            color = (0, 0, 255)
        else:
            msg = f"Calibré | objets mesurés: {len(measures)} | lissage={smooth_window}"
            color = (255, 220, 0)
        cv2.putText(img, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# =============================
# Standalone photo-mode processor
# =============================
def process_single_image(image_bgr):
    img = image_bgr.copy()

    # Read params
    min_area = st.session_state.get("min_contour_area_live", 1800)
    t1 = st.session_state.get("canny_t1_live", 50)
    t2 = st.session_state.get("canny_t2_live", 130)
    bk = st.session_state.get("blur_k_live", 7)
    epsf = st.session_state.get("epsilon_factor_live", 0.02)
    selected_ref_id = st.session_state.get("selected_ref_id", None)
    ref_w_cm = st.session_state.get("ref_width_cm_live", 8.56)
    ref_h_cm = st.session_state.get("ref_height_cm_live", 5.40)
    orient_mode = st.session_state.get("orientation_mode_live", "auto")

    img = apply_orientation(img, orient_mode)
    cands = detect_candidate_quads(img, min_area, t1, t2, bk, epsf)

    # Assign deterministic IDs in photo mode by area order
    for i, c in enumerate(cands, start=1):
        c["id"] = i

    objects_info = [
        {"id": c["id"], "area": round(c["area"], 1), "center_x": c["center"][0], "center_y": c["center"][1]}
        for c in cands
    ]

    ref_candidate = next((c for c in cands if c["id"] == selected_ref_id), None) if selected_ref_id else None
    px_per_cm_x, px_per_cm_y = None, None

    if ref_candidate is not None:
        warped_ref, _ = four_point_transform(img, ref_candidate["quad"])
        h_ref_px, w_ref_px = warped_ref.shape[:2]
        px_per_cm_x = w_ref_px / ref_w_cm if ref_w_cm > 0 else None
        px_per_cm_y = h_ref_px / ref_h_cm if ref_h_cm > 0 else None
        cv2.drawContours(img, [ref_candidate["quad"].astype(int)], -1, (0, 255, 255), 2)

    measures = []
    if px_per_cm_x and px_per_cm_y:
        for c in cands:
            if c["id"] == selected_ref_id:
                continue
            warped_obj, _ = four_point_transform(img, c["quad"])
            h_px, w_px = warped_obj.shape[:2]
            w_cm = w_px / px_per_cm_x
            h_cm = h_px / px_per_cm_y
            cv2.drawContours(img, [c["quad"].astype(int)], -1, (0, 255, 0), 2)
            cx, cy = c["center"]
            cv2.putText(img, f"id={c['id']} W:{w_cm:.2f}cm", (cx - 80, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (50, 220, 50), 2)
            cv2.putText(img, f"H:{h_cm:.2f}cm", (cx - 80, cy + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (50, 220, 50), 2)
            measures.append({
                "id": c["id"], "width_cm": round(float(w_cm), 3), "height_cm": round(float(h_cm), 3),
                "center_x": c["center"][0], "center_y": c["center"][1]
            })

    # Draw IDs
    for c in cands:
        cx, cy = c["center"]
        cv2.putText(img, f"#{c['id']}", (cx + 6, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 140, 0), 2)

    return img, objects_info, measures

# =============================
# Save live params to session_state
# =============================
st.session_state["ref_width_cm_live"] = ref_width_cm
st.session_state["ref_height_cm_live"] = ref_height_cm
st.session_state["min_contour_area_live"] = min_contour_area
st.session_state["canny_t1_live"] = canny_t1
st.session_state["canny_t2_live"] = canny_t2
st.session_state["blur_k_live"] = blur_k
st.session_state["epsilon_factor_live"] = epsilon_factor
st.session_state["smooth_window_live"] = smooth_window
st.session_state["max_center_dist_live"] = max_center_dist
st.session_state["orientation_mode_live"] = orientation_mode

# =============================
# Layout
# =============================
col1, col2 = st.columns([2, 1], gap="large")

with col1:
    st.subheader("🎥 Flux webcam")
    rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

    ctx = webrtc_streamer(
        key="measure-v21",
        video_processor_factory=VideoProcessor,
        rtc_configuration=rtc_config,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    st.markdown("#### 📸 Capture")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📷 Capturer image"):
            if ctx and ctx.video_processor and ctx.video_processor.last_frame_for_capture is not None:
                st.session_state.captured_image_bgr = ctx.video_processor.last_frame_for_capture.copy()
                st.session_state.last_capture_ts = time.time()
                st.success("Image capturée.")
            else:
                st.warning("Capture indisponible pour le moment.")
    with c2:
        if st.button("🗑️ Effacer capture"):
            st.session_state.captured_image_bgr = None
            st.info("Capture effacée.")

    if st.session_state.captured_image_bgr is not None:
        st.caption(f"Dernière capture: {time.strftime('%H:%M:%S', time.localtime(st.session_state.last_capture_ts))}")
        st.image(cv2.cvtColor(st.session_state.captured_image_bgr, cv2.COLOR_BGR2RGB), channels="RGB")

with col2:
    st.subheader("🧩 Référence")
    objects_info = st.session_state.get("objects_info", [])

    st.caption("En live, choisissez l'ID de l'objet de référence.")
    if len(objects_info) > 0:
        df_obj = pd.DataFrame(objects_info)
        st.dataframe(df_obj, use_container_width=True, hide_index=True)

        ids = [int(x["id"]) for x in objects_info]
        if len(ids) > 0:
            default_idx = 0
            if st.session_state.selected_ref_id in ids:
                default_idx = ids.index(st.session_state.selected_ref_id)

            chosen = st.selectbox("ID référence (live)", options=ids, index=default_idx)
            if st.button("✅ Valider référence (live)"):
                st.session_state.selected_ref_id = int(chosen)
                st.success(f"Référence live: ID {chosen}")
    else:
        st.info("En attente de détection live...")

    st.markdown("---")
    st.subheader("📋 Mesures")
    measures = st.session_state.get("last_measures", [])
    if len(measures) > 0:
        dfm = pd.DataFrame(measures)
        st.dataframe(dfm, use_container_width=True, hide_index=True)
        st.text_area("CSV (copier-coller)", value=dfm.to_csv(index=False), height=140)
    else:
        st.info("Aucune mesure live.")

# =============================
# Photo mode panel
# =============================
st.markdown("---")
st.subheader("🖼️ Mode photo (plus précis)")

uploaded = st.file_uploader("Ou importer une photo", type=["jpg", "jpeg", "png"])

photo_source = None
if freeze_on_capture and st.session_state.captured_image_bgr is not None:
    photo_source = st.session_state.captured_image_bgr.copy()
elif uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    photo_source = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if photo_source is not None:
    proc_img, obj_info_photo, measures_photo = process_single_image(photo_source)

    colp1, colp2 = st.columns([2, 1], gap="large")
    with colp1:
        st.image(cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB), channels="RGB", caption="Photo analysée")
    with colp2:
        st.markdown("**Objets détectés (photo)**")
        if len(obj_info_photo) > 0:
            df_obj_p = pd.DataFrame(obj_info_photo)
            st.dataframe(df_obj_p, use_container_width=True, hide_index=True)

            ids_p = [int(x["id"]) for x in obj_info_photo]
            chosen_p = st.selectbox("ID référence (photo)", options=ids_p, key="photo_ref_select")
            if st.button("✅ Mesurer avec cet ID (photo)"):
                st.session_state.selected_ref_id = int(chosen_p)
                proc_img2, obj_info_photo2, measures_photo2 = process_single_image(photo_source)
                st.image(cv2.cvtColor(proc_img2, cv2.COLOR_BGR2RGB), channels="RGB", caption="Photo recalculée")
                if len(measures_photo2) > 0:
                    dfmp2 = pd.DataFrame(measures_photo2)
                    st.dataframe(dfmp2, use_container_width=True, hide_index=True)
                    st.text_area("CSV photo", value=dfmp2.to_csv(index=False), height=120, key="csv_photo_2")
                else:
                    st.info("Aucune mesure photo (vérifier la référence).")
        else:
            st.warning("Aucun objet détecté sur la photo.")

        st.markdown("**Mesures photo (courantes)**")
        if len(measures_photo) > 0:
            dfmp = pd.DataFrame(measures_photo)
            st.dataframe(dfmp, use_container_width=True, hide_index=True)
            st.text_area("CSV photo (copier-coller)", value=dfmp.to_csv(index=False), height=120)
        else:
            st.info("Pas encore de mesures photo. Sélectionnez la bonne référence.")
else:
    st.info("Capturez une image ou importez une photo pour utiliser le mode photo.")

st.markdown("---")
st.markdown(
    """
### Notes
- **Anti-jitter**: le lissage calcule une moyenne glissante des dimensions.
- **Orientation**: force portrait/paysage pour stabiliser l’usage mobile.
- **Mode photo**: recommandé quand vous voulez une mesure plus stable et reproductible.
"""
)
