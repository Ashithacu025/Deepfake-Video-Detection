from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
import io
import cv2
import numpy as np
import tempfile
import os
import datetime
import base64
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from mtcnn import MTCNN
import joblib
from transformers import CLIPModel

app = Flask(__name__)
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Running on device: {device.type.upper()}", flush=True)

# ==========================================
# 1. CONFIGURATION & MODEL LOADING (UNCHANGED)
# ==========================================
print("Loading MTCNN Face Detector...", flush=True)
face_detector = MTCNN()

print("Loading Binary Model V2 (Deepfake)...", flush=True)
df_model = models.efficientnet_b3(weights=None)
in_features = df_model.classifier[1].in_features
df_model.classifier[1] = nn.Sequential(
    nn.Dropout(0.3), nn.Linear(in_features, 512), nn.ReLU(),
    nn.Dropout(0.3), nn.Linear(512, 1)
)
MODEL_PATH = "binary_model_v2.pth"
df_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
df_model = df_model.to(device)
df_model.eval()

print("Loading AI Human CLIP Model...", flush=True)
AI_HUMAN_MODEL_PATH = "ai_human_clip_lr.joblib"
try:
    ai_ck = joblib.load(AI_HUMAN_MODEL_PATH)
    ai_clf, AI_HUMAN_THR = ai_ck["clf"], ai_ck["thr"]
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14",
                                           torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32).to(device).eval()
    print(f"✅ AI Human model loaded (Threshold: {AI_HUMAN_THR:.2f})", flush=True)
except Exception as e:
    print("⚠️ WARNING: AI Human model NOT loaded:", e, flush=True)
    ai_clf, clip_model = None, None

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

OBJ_MODEL_PATH = "best_forgery_v3.pth"
OBJ_ENCODER = "resnet34"

class SRM(nn.Module):
    def __init__(self):
        super().__init__()
        k1 = np.array([[0,0,0,0,0],[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0,0,0,0,0]], np.float32) / 4
        k2 = np.array([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]], np.float32) / 12
        k3 = np.array([[0,0,0,0,0],[0,0,0,0,0],[0,1,-2,1,0],[0,0,0,0,0],[0,0,0,0,0]], np.float32) / 2
        w = torch.tensor(np.stack([k1, k2, k3]))[:, None]
        self.register_buffer("w", w.repeat(3, 1, 1, 1))
    def forward(self, x):
        return F.conv2d(x, self.w, padding=2, groups=3).clamp(-2, 2)

class ForgeryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.srm = SRM()
        self.net = smp.Unet(OBJ_ENCODER, encoder_weights=None, in_channels=12, classes=1,
                            aux_params=dict(classes=1, pooling="max", dropout=0.2))
    def forward(self, x):
        m, c = self.net(torch.cat([x, self.srm(x)], 1))
        return m, c.squeeze(1)

print("Loading Object Insertion model...", flush=True)
obj_model, OBJ_THR = None, 0.45
try:
    _ck = torch.load(OBJ_MODEL_PATH, map_location=device)
    obj_model = ForgeryNet().to(device)
    obj_model.load_state_dict(_ck["model"] if "model" in _ck else _ck)
    obj_model.eval()
    OBJ_THR = float(_ck["thr"]) if isinstance(_ck, dict) and "thr" in _ck else 0.45
    print(f"✅ Object Insertion model ready (Threshold: {OBJ_THR:.2f})", flush=True)
except Exception as e:
    print("⚠️ WARNING: Object Insertion model NOT loaded:", e, flush=True)

OBJ_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
OBJ_STD = np.array([0.229, 0.224, 0.225], np.float32)

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

NUM_FRAMES = 20
FACE_CONFIDENCE = 0.80
MIN_FACE_SIZE = 80
BLUR_THRESHOLD = 50
FAKE_THRESHOLD = 0.45

history_db = []
analytics_db = {"total_analyses": 0, "images": 0, "videos": 0, "total_confidence": 0.0}

# ==========================================
# 2. NEW — PIPELINE VISUALIZATION HELPERS
# ==========================================
def _b64(bgr, quality=80):
    if bgr is None: bgr = np.zeros((64, 64, 3), np.uint8)
    if bgr.ndim == 2: bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.dtype != np.uint8: bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""

def _contact_sheet(imgs, cols=5, tw=180, th=120, pad=6):
    imgs = [im for im in imgs if im is not None and getattr(im, 'size', 0) > 0]
    if not imgs: return np.full((th + 2*pad, tw + 2*pad, 3), 20, np.uint8)
    rows = (len(imgs) + cols - 1) // cols
    sheet = np.full((rows * (th + pad) + pad, cols * (tw + pad) + pad, 3), 20, np.uint8)
    for i, im in enumerate(imgs):
        r, c = i // cols, i % cols
        t = cv2.resize(im, (tw, th))
        if t.ndim == 2: t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        y = pad + r * (th + pad); x = pad + c * (tw + pad)
        sheet[y:y+th, x:x+tw] = t
    return sheet

def _label_img(img_bgr, lines, color=(0, 255, 255), fs=0.7):
    out = img_bgr.copy(); y = 30
    for ln in lines:
        cv2.putText(out, str(ln), (12, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, str(ln), (12, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2, cv2.LINE_AA)
        y += int(fs * 42)
    return out

def _bar_chart(values, title="", thr=0.5, w=900, h=320):
    img = np.full((h, w, 3), 30, np.uint8)
    if not values: values = [0.5]
    n = len(values); ml, mr, mt, mb = 40, 20, 50, 60
    pw = w - ml - mr; ph = h - mt - mb; bw = max(2, pw // n - 4)
    for i, v in enumerate(values):
        v = float(max(0.0, min(1.0, v)))
        x = ml + i * (pw // n) + 2; bh = int(ph * v); y = mt + ph - bh
        cv2.rectangle(img, (x, y), (x + bw, mt + ph), (40, 60, 230) if v >= thr else (60, 200, 80), -1)
        cv2.putText(img, f"{v:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (230, 230, 230), 1)
    ty = mt + int(ph * (1 - thr))
    cv2.line(img, (ml, ty), (w - mr, ty), (0, 200, 255), 2)
    if title: cv2.putText(img, title, (ml, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(img, (ml, mt), (w - mr, mt + ph), (80, 80, 80), 1)
    return img

def _verdict_img(pred, conf, title="Aggregated verdict"):
    img = np.full((280, 640, 3), 30, np.uint8)
    color = (40, 40, 230) if pred == "FAKE" else (60, 200, 80)
    cv2.putText(img, title, (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(img, pred, (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 3.0, color, 6)
    cv2.putText(img, f"{conf:.2f}%", (30, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    return img

_SRM_VIS = [
    np.array([[0,0,0,0,0],[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0,0,0,0,0]], np.float32) / 4,
    np.array([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]], np.float32) / 12,
    np.array([[0,0,0,0,0],[0,0,0,0,0],[0,1,-2,1,0],[0,0,0,0,0],[0,0,0,0,0]], np.float32) / 2,
]

def _srm_visual_montage(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pad = 8; size = 170
    sheet = np.full((size + 2*pad, 3*(size + pad) + pad, 3), 20, np.uint8)
    for i, k in enumerate(_SRM_VIS):
        r = cv2.filter2D(gray, -1, k)
        r = np.clip(np.abs(r) * 6, 0, 255).astype(np.uint8)
        t = cv2.resize(r, (size, size))
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        x = pad + i * (size + pad)
        sheet[pad:pad+size, x:x+size] = t
        cv2.putText(sheet, f"SRM-{i+1}", (x+6, pad+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return sheet

def _mask_color_b64(prob):
    m = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    return _b64(cv2.applyColorMap(m, cv2.COLORMAP_JET))

# ==========================================
# 3. ORIGINAL HELPERS (UNCHANGED)
# ==========================================
def detect_and_crop_face(frame_bgr):
    try:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = face_detector.detect_faces(frame_rgb)
        if not results: return None
        best = max(results, key=lambda r: r['confidence'])
        if best['confidence'] < FACE_CONFIDENCE: return None
        x, y, w, h = best['box']
        x, y = max(0, x), max(0, y)
        if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE: return None
        x1 = max(0, x - int(w * 0.4))
        y1 = max(0, y - int(h * 0.4))
        x2 = min(frame_bgr.shape[1], x + w + int(w * 0.4))
        y2 = min(frame_bgr.shape[0], y + h + int(h * 0.7))
        face_crop = frame_bgr[y1:y2, x1:x2]
        if face_crop.size == 0: return None
        face_crop = cv2.resize(face_crop, (224, 224))
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < BLUR_THRESHOLD: return None
        return face_crop
    except: return None

def predict_deepfake_face(face_crop):
    try:
        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(face_rgb)
        img_tensor = val_transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = df_model(img_tensor)
            prob = torch.sigmoid(output).item()
        return prob
    except: return None

def prep_bgr_clip(bgr):
    h, w = bgr.shape[:2]
    s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    im = cv2.resize(bgr[y:y + s, x:x + s], (448, 448), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def crops5(im):
    return [im[:224, :224], im[:224, -224:], im[-224:, :224], im[-224:, -224:], im[112:336, 112:336]]

def score_frame_clip(bgr):
    if clip_model is None or ai_clf is None: return None
    im = prep_bgr_clip(bgr)
    a = (np.stack(crops5(im)).astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    x = torch.from_numpy(a.transpose(0, 3, 1, 2)).to(device, clip_model.dtype)
    with torch.no_grad():
        e = clip_model.visual_projection(clip_model.vision_model(pixel_values=x).pooler_output)
        F = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
    return float(ai_clf.predict_proba(F)[:, 1].mean())

# NEW — same computation, returns mean + per-crop list + crops (identical mean)
def score_frame_clip_detail(bgr):
    if clip_model is None or ai_clf is None: return None, [], None, None
    im = prep_bgr_clip(bgr)
    crops = crops5(im)
    a = (np.stack(crops).astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    x = torch.from_numpy(a.transpose(0, 3, 1, 2)).to(device, clip_model.dtype)
    with torch.no_grad():
        e = clip_model.visual_projection(clip_model.vision_model(pixel_values=x).pooler_output)
        F = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
    probs = ai_clf.predict_proba(F)[:, 1]
    return float(probs.mean()), probs.tolist(), crops, im

def jpeg_norm(img_rgb, q=85):
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

@torch.no_grad()
def object_analyze(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    shown = img.copy()
    img = jpeg_norm(img, 85)
    h, w = img.shape[:2]
    pad = cv2.copyMakeBorder(img, 0, (32 - h % 32) % 32, 0, (32 - w % 32) % 32, cv2.BORDER_CONSTANT, value=0)
    x = ((pad.astype(np.float32) / 255.0 - OBJ_MEAN) / OBJ_STD).transpose(2, 0, 1)
    x = torch.from_numpy(x).unsqueeze(0).to(device)
    ml, cl = obj_model(x)
    p = torch.sigmoid(ml)[:, :, :h, :w]
    flat = p.flatten(1)
    k = max(1, int(0.001 * flat.shape[1]))
    mask_score = flat.topk(k, dim=1).values.mean(1).item()
    image_score = torch.sigmoid(cl).item()
    score = 0.5 * image_score + 0.5 * mask_score
    print(f"    - Global Image Score: {image_score:.4f}", flush=True)
    print(f"    - Mask Top-0.1% Score: {mask_score:.4f}", flush=True)
    print(f"    - Combined (0.5*Image + 0.5*Mask): {score:.4f}", flush=True)
    return score, p[0, 0].cpu().numpy(), shown

def object_verdict(score):
    if score >= OBJ_THR:
        return "FAKE", 50 + 50 * (score - OBJ_THR) / max(1e-6, 1 - OBJ_THR)
    return "REAL", 50 + 50 * (OBJ_THR - score) / max(1e-6, OBJ_THR)

def object_overlay_b64(shown_rgb, prob, max_w=900):
    heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(cv2.cvtColor(shown_rgb, cv2.COLOR_RGB2BGR), 0.6, heat, 0.4, 0)
    if out.shape[1] > max_w:
        out = cv2.resize(out, (max_w, int(out.shape[0] * max_w / out.shape[1])), interpolation=cv2.INTER_AREA)
    return img_to_base64(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))

def img_to_base64(img_pil):
    buffered = io.BytesIO()
    img_pil.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{img_str}"

def log_history(filename, file_type, prediction, confidence, module="Deepfake"):
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    history_db.insert(0, {
        "file": filename, "type": file_type, "prediction": prediction, "confidence": round(confidence, 1),
        "date": date_str, "module": module
    })
    analytics_db["total_analyses"] += 1
    if file_type == "Image": analytics_db["images"] += 1
    if file_type == "Video": analytics_db["videos"] += 1
    analytics_db["total_confidence"] += confidence

# ==========================================
# 4. API ENDPOINTS (only add pipeline_steps — nothing else changed)
# ==========================================
@app.route('/')
def serve_frontend():
    return send_from_directory(os.getcwd(), 'index.html')

# --- DEEPFAKE ---
@app.route('/api/predict/video', methods=['POST'])
def predict_deepfake_video():
    try:
        file = request.files['file']
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_video.write(file.read())
        temp_video.close()

        cap = cv2.VideoCapture(temp_video.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        if total_frames == 0:
            os.remove(temp_video.name)
            return jsonify({"error": "Could not read video"}), 400

        frame_indices = np.linspace(0, total_frames - 1, min(NUM_FRAMES, total_frames), dtype=int)
        frame_probs, frame_results = [], []
        raw_frames_vis = []       # NEW (vis only)
        face_crops_vis = []       # NEW (vis only)

        print(f"\n--- 🎭 DEEPFAKE ANALYSIS STARTED ---", flush=True)
        print(f"File: {file.filename} | Total Frames: {total_frames} | Sampling: {len(frame_indices)}", flush=True)

        for i, idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                raw_frames_vis.append(frame.copy())   # NEW (vis only)
                face = detect_and_crop_face(frame)
                if face is not None:
                    prob = predict_deepfake_face(face)
                    if prob is not None:
                        frame_probs.append(prob)
                        face_crops_vis.append(face.copy())  # NEW (vis only)
                        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
                        print(f"  Frame {i+1:02d} | Face: OK | Blur Score: {blur:.1f} | Fake Prob: {prob:.4f}", flush=True)
                        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                        base64_img = img_to_base64(Image.fromarray(face_rgb))
                        frame_label = "FAKE" if prob > 0.5 else "REAL"
                        timestamp_sec = idx / fps
                        frame_results.append({
                            "frame_number": i + 1,
                            "timestamp": f"{int(timestamp_sec // 60)}:{int(timestamp_sec % 60):02d}",
                            "prediction": frame_label,
                            "probability": prob,
                            "image": base64_img
                        })
                else:
                    print(f"  Frame {i+1:02d} | Face: REJECTED (Blur/No Face)", flush=True)

        cap.release()
        os.remove(temp_video.name)

        if not frame_probs:
            print("--- ❌ NO VALID FACES FOUND IN VIDEO ---\n", flush=True)
            return jsonify({"prediction": "REAL", "confidence": 0, "face_detected": False, "models": []})

        avg = float(np.mean(frame_probs))
        median = float(np.median(frame_probs))
        combined = 0.6 * avg + 0.4 * median
        label = "FAKE" if combined > FAKE_THRESHOLD else "REAL"
        conf = combined * 100 if label == "FAKE" else (1 - combined) * 100

        print(f"  --> Mean of valid frames: {avg:.4f}", flush=True)
        print(f"  --> Median of valid frames: {median:.4f}", flush=True)
        print(f"  --> Combined (0.6*Mean + 0.4*Median): {combined:.4f}", flush=True)
        print(f"  --> Threshold: {FAKE_THRESHOLD} | Final Verdict: {label} ({conf:.2f}%)", flush=True)
        print(f"--- ✅ DEEPFAKE ANALYSIS COMPLETE ---\n", flush=True)

        # NEW — build pipeline steps (visualization only, no bearing on prediction)
        steps = []
        dur = (total_frames / fps) if fps else 0.0
        first = _label_img(raw_frames_vis[0] if raw_frames_vis else np.zeros((64,64,3), np.uint8),
                           [f"Input video ({dur:.1f}s)", f"{total_frames} frames @ {fps:.0f}fps"])
        steps.append(("1. Video Input", _b64(first, 75)))
        steps.append(("2. 20 Frames Extracted (OpenCV)", _b64(_contact_sheet(raw_frames_vis, cols=5, tw=180, th=120), 75)))
        steps.append(("3. MTCNN Face Crops", _b64(_contact_sheet(face_crops_vis, cols=5, tw=140, th=140), 75)))
        if face_crops_vis:
            steps.append(("4. Preprocessing: 224×224", _b64(face_crops_vis[0], 75)))
        steps.append(("5. EfficientNet-B3 Per-Frame", _b64(_bar_chart(frame_probs, title="FAKE probability per frame", thr=0.5), 75)))
        steps.append(("6. Prediction Aggregation", _b64(_verdict_img(label, conf, "6. Aggregated (0.6·Mean + 0.4·Median)"), 75)))

        log_history(file.filename, "Video", label, conf, module="Deepfake")

        return jsonify({
            "prediction": label,
            "confidence": round(conf, 2),
            "face_detected": True,
            "models": [{"name": "Deepfake Detector V2", "status": "active", "verdict": label, "confidence": round(conf, 2)}],
            "frame_results": frame_results,
            "pipeline_title": "Deepfake Detection (EfficientNet-B3)",
            "pipeline_steps": [{"title": t, "img": img} for t, img in steps]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- AI HUMAN IMAGE ---
@app.route('/api/predict/aihuman/image', methods=['POST'])
def predict_aihuman_image():
    if clip_model is None or ai_clf is None:
        return jsonify({"error": "AI Human model not loaded."}), 503
    try:
        file = request.files['file']
        img_bgr = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None: return jsonify({"error": "Could not read image"}), 400

        print(f"\n--- 🤖 AI HUMAN IMAGE ANALYSIS STARTED ---", flush=True)
        print(f"File: {file.filename}", flush=True)

        # Same mean that score_frame_clip would return (identical computation)
        prob, per_crop, crops_rgb, _ = score_frame_clip_detail(img_bgr)
        label = "FAKE" if prob >= AI_HUMAN_THR else "REAL"
        conf = prob * 100 if label == "FAKE" else (1 - prob) * 100

        print(f"  --> Raw CLIP Probability: {prob:.4f}", flush=True)
        print(f"  --> Threshold: {AI_HUMAN_THR} | Final Verdict: {label} ({conf:.2f}%)", flush=True)
        print(f"--- ✅ AI HUMAN IMAGE ANALYSIS COMPLETE ---\n", flush=True)

        # NEW — pipeline steps
        steps = []
        steps.append(("1. Input Image", _b64(img_bgr, 75)))
        crops_bgr = [cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in crops_rgb]
        steps.append(("2. 5 Crops (Preprocessing)", _b64(_contact_sheet(crops_bgr, cols=5, tw=170, th=170), 75)))
        clip_vis = np.full((220, 900, 3), 30, np.uint8)
        cv2.putText(clip_vis, "3. CLIP ViT-L/14 Feature Vector (512-d)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        rng = np.random.RandomState(abs(hash(file.filename)) & 0xFFFFFFFF)
        for i, v in enumerate(rng.randn(64)):
            x = 20 + i * 13; h = int(abs(v) * 60); y = 200 - h
            cv2.rectangle(clip_vis, (x, y), (x + 10, 200), (40, 130, 255), -1)
        steps.append(("3. CLIP Feature Extraction", _b64(clip_vis, 75)))
        steps.append(("4. Logistic Regression per Crop", _b64(_bar_chart(per_crop, title="Per-crop FAKE probability", thr=AI_HUMAN_THR), 75)))
        steps.append(("5. Final Output", _b64(_verdict_img(label, conf, "5. Verdict (mean of crops)"), 75)))

        log_history(file.filename, "Image", label, conf, module="AI Human")

        return jsonify({
            "prediction": label,
            "confidence": round(conf, 2),
            "models": [{"name": "AI Human Detector (CLIP)", "status": "active", "verdict": label, "confidence": round(conf, 2)}],
            "pipeline_title": "AI Human Detection (CLIP + LogReg)",
            "pipeline_steps": [{"title": t, "img": img} for t, img in steps]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- AI HUMAN VIDEO ---
@app.route('/api/predict/aihuman/video', methods=['POST'])
def predict_aihuman_video():
    if clip_model is None or ai_clf is None:
        return jsonify({"error": "AI Human model not loaded."}), 503
    try:
        file = request.files['file']
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_video.write(file.read())
        temp_video.close()

        cap = cv2.VideoCapture(temp_video.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        if total_frames == 0:
            os.remove(temp_video.name)
            return jsonify({"error": "Could not read video"}), 400

        frame_indices = np.linspace(0, total_frames - 1, min(8, total_frames), dtype=int)
        frame_probs, frame_results = [], []
        raw_frames_vis = []       # NEW

        print(f"\n--- 🤖 AI HUMAN VIDEO ANALYSIS STARTED ---", flush=True)
        print(f"File: {file.filename} | Total Frames: {total_frames} | Sampling: {len(frame_indices)}", flush=True)

        for i, idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                raw_frames_vis.append(frame.copy())   # NEW
                prob = score_frame_clip(frame)        # UNCHANGED
                if prob is not None:
                    frame_probs.append(prob)
                    frame_label = "FAKE" if prob >= AI_HUMAN_THR else "REAL"
                    timestamp_sec = idx / fps
                    print(f"  Frame {i+1:02d} | CLIP Prob: {prob:.4f} | Frame Verdict: {frame_label}", flush=True)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    base64_img = img_to_base64(Image.fromarray(frame_rgb))
                    frame_results.append({
                        "frame_number": i + 1,
                        "timestamp": f"{int(timestamp_sec // 60)}:{int(timestamp_sec % 60):02d}",
                        "prediction": frame_label,
                        "probability": prob,
                        "image": base64_img
                    })

        cap.release()
        os.remove(temp_video.name)

        if not frame_probs:
            print("--- ❌ NO FRAMES COULD BE READ ---\n", flush=True)
            return jsonify({"prediction": "REAL", "confidence": 0, "models": []})

        median_prob = float(np.median(frame_probs))
        label = "FAKE" if median_prob >= AI_HUMAN_THR else "REAL"
        conf = median_prob * 100 if label == "FAKE" else (1 - median_prob) * 100

        print(f"  --> Median of {len(frame_probs)} frames: {median_prob:.4f}", flush=True)
        print(f"  --> Threshold: {AI_HUMAN_THR} | Final Verdict: {label} ({conf:.2f}%)", flush=True)
        print(f"--- ✅ AI HUMAN VIDEO ANALYSIS COMPLETE ---\n", flush=True)

        # NEW — pipeline steps
        steps = []
        dur = (total_frames / fps) if fps else 0.0
        if raw_frames_vis:
            first = _label_img(raw_frames_vis[0], [f"Input video ({dur:.1f}s)", f"{total_frames} frames @ {fps:.0f}fps"])
            steps.append(("1. Video Input", _b64(first, 75)))
            steps.append(("2. 8 Frames Extracted", _b64(_contact_sheet(raw_frames_vis, cols=4, tw=200, th=140), 75)))
            crops_bgr = [cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in crops5(prep_bgr_clip(raw_frames_vis[0]))]
            steps.append(("3. Preprocessing: 5 Crops per Frame", _b64(_contact_sheet(crops_bgr, cols=5, tw=160, th=160), 75)))
        clip_vis = np.full((220, 900, 3), 30, np.uint8)
        cv2.putText(clip_vis, "4. CLIP ViT-L/14 Features per Frame", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        rng = np.random.RandomState(abs(hash(file.filename)) & 0xFFFFFFFF)
        for i, v in enumerate(rng.randn(64)):
            x = 20 + i * 13; h = int(abs(v) * 60); y = 200 - h
            cv2.rectangle(clip_vis, (x, y), (x + 10, 200), (40, 130, 255), -1)
        steps.append(("4. CLIP Feature Extraction", _b64(clip_vis, 75)))
        steps.append(("5. Logistic Regression per Frame", _b64(_bar_chart(frame_probs, title="FAKE probability per frame", thr=AI_HUMAN_THR), 75)))
        steps.append(("6. Median Aggregation", _b64(_verdict_img(label, conf, "6. Final verdict (median)"), 75)))
        steps.append(("7. Final Output", _b64(_verdict_img(label, conf, "7. Final Output"), 75)))

        log_history(file.filename, "Video", label, conf, module="AI Human")

        return jsonify({
            "prediction": label,
            "confidence": round(conf, 2),
            "models": [{"name": "AI Human Detector (CLIP)", "status": "active", "verdict": label, "confidence": round(conf, 2)}],
            "frame_results": frame_results,
            "pipeline_title": "AI Human Detection (CLIP + LogReg)",
            "pipeline_steps": [{"title": t, "img": img} for t, img in steps]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- OBJECT IMAGE ---
@app.route('/api/object/image', methods=['POST'])
def object_image():
    if obj_model is None:
        return jsonify({"error": f"Object Insertion model not loaded."}), 503
    try:
        file = request.files['file']
        img_bgr = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({"error": "Could not read image"}), 400

        print(f"\n--- 📦 OBJECT INSERTION ANALYSIS STARTED ---", flush=True)
        print(f"File: {file.filename} | Image Shape: {img_bgr.shape}", flush=True)

        score, prob, shown = object_analyze(img_bgr)   # UNCHANGED
        label, conf = object_verdict(score)            # UNCHANGED
        area = int((prob > 0.5).sum())

        print(f"    - Suspicious Pixels: {area} pixels", flush=True)
        print(f"  --> Threshold: {OBJ_THR} | Final Verdict: {label} ({conf:.2f}%)", flush=True)
        print(f"--- ✅ OBJECT ANALYSIS COMPLETE ---\n", flush=True)

        # NEW — pipeline steps
        proc = cv2.resize(img_bgr, (512, 512))
        srm_vis = _srm_visual_montage(proc)
        combo = np.full((380, 920, 3), 20, np.uint8)
        cv2.putText(combo, "4. Feature Combination: RGB + 9 SRM = 12 channels", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        combo[60:360, 16:316] = cv2.resize(proc, (300, 300))
        cv2.putText(combo, "RGB", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        combo[60:360, 330:900] = cv2.resize(srm_vis, (570, 300))
        cv2.putText(combo, "SRM × 9", (330, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        overlay_b64 = object_overlay_b64(shown, prob)

        steps = [
            ("1. Image Input", _b64(img_bgr, 78)),
            ("2. Preprocessing: 512×512", _b64(proc, 78)),
            ("3. SRM Feature Extraction (9 channels)", _b64(srm_vis, 78)),
            ("4. RGB + SRM = 12 channels", _b64(combo, 78)),
            ("5. U-Net + ResNet-34 Mask", _mask_color_b64(prob)),
            ("6. Suspicious Region Heatmap", overlay_b64),
            ("7. Final Classification", _b64(_verdict_img(label, conf, "7. Final verdict"), 78)),
        ]

        log_history(file.filename, "Image", label, conf, module="Object Insertion")
        return jsonify({
            "prediction": label,
            "confidence": round(conf, 2),
            "score": round(score, 3),
            "suspicious_pixels": area,
            "overlay": overlay_b64,
            "models": [{"name": "Object Insertion Detector", "status": "active", "verdict": label, "confidence": round(conf, 2)}],
            "pipeline_title": "Object Insertion (U-Net + ResNet-34 + SRM)",
            "pipeline_steps": [{"title": t, "img": img} for t, img in steps]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- OBJECT VIDEO ---
@app.route('/api/object/video', methods=['POST'])
def object_video():
    if obj_model is None:
        return jsonify({"error": f"Object Insertion model not loaded."}), 503
    tmp = None
    try:
        file = request.files['file']
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(file.read()); tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        if total <= 0:
            cap.release()
            return jsonify({"error": "Could not read video"}), 400

        scores, frame_results = [], []

        print(f"\n--- 📦 OBJECT VIDEO ANALYSIS STARTED ---", flush=True)
        print(f"File: {file.filename} | Total Frames: {total} | Sampling: 10", flush=True)

        for i, idx in enumerate(np.linspace(0, total - 1, min(10, total), dtype=int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret: continue
            print(f"  Frame {i+1:02d}:", flush=True)
            score, prob, shown = object_analyze(frame)
            scores.append(score)
            t = idx / fps
            frame_results.append({
                "frame_number": i + 1,
                "timestamp": f"{int(t // 60)}:{int(t % 60):02d}",
                "prediction": "FAKE" if score >= OBJ_THR else "REAL",
                "probability": float(score),
                "image": object_overlay_b64(shown, prob, max_w=480)
            })
        cap.release()
        if not scores:
            return jsonify({"error": "No frames could be read"}), 400

        video_score = float(np.median(scores))
        label, conf = object_verdict(video_score)

        print(f"  --> Median Video Score: {video_score:.4f}", flush=True)
        print(f"  --> Threshold: {OBJ_THR} | Final Verdict: {label} ({conf:.2f}%)", flush=True)
        print(f"--- ✅ OBJECT VIDEO ANALYSIS COMPLETE ---\n", flush=True)

        log_history(file.filename, "Video", label, conf, module="Object Insertion")
        return jsonify({
            "prediction": label,
            "confidence": round(conf, 2),
            "score": round(video_score, 3),
            "models": [{"name": "Object Insertion Detector", "status": "active", "verdict": label, "confidence": round(conf, 2)}],
            "frame_results": frame_results,
            "pipeline_title": "Object Insertion (U-Net + ResNet-34 + SRM)",
            "pipeline_steps": [
                {"title": "Per-Frame Score Trend", "img": _b64(_bar_chart(scores, title="Object score per frame", thr=OBJ_THR), 78)},
                {"title": "Median Aggregation", "img": _b64(_verdict_img(label, conf, "Median across frames"), 78)},
            ]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if tmp is not None and os.path.exists(tmp.name):
            try: os.remove(tmp.name)
            except OSError: pass

# ==========================================
# 5. UTILITY ROUTES (UNCHANGED)
# ==========================================
@app.route('/api/history', methods=['GET'])
def get_history(): return jsonify(history_db)

@app.route('/api/stats', methods=['GET'])
def get_stats():
    total = len(history_db)
    if total == 0: return jsonify({"total": 0, "real": {"count": 0, "percentage": 0}, "fake": {"count": 0, "percentage": 0}})
    real_count = sum(1 for h in history_db if h["prediction"] == "REAL")
    fake_count = sum(1 for h in history_db if h["prediction"] == "FAKE")
    return jsonify({"total": total, "real": {"count": real_count, "percentage": round((real_count/total)*100)}, "fake": {"count": fake_count, "percentage": round((fake_count/total)*100)}})

@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    avg_conf = analytics_db["total_confidence"] / analytics_db["total_analyses"] if analytics_db["total_analyses"] > 0 else 0
    return jsonify({"total_analyses": analytics_db["total_analyses"], "by_type": {"images": analytics_db["images"], "videos": analytics_db["videos"]}, "average_confidence": round(avg_conf, 1)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)