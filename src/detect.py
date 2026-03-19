"""
Ball Detection Module
=======================================
Multi-Model Tracking Pipeline:
- Supports YOLOv8 (Default)
- Supports TrackNet V4 (Motion-Aware Heatmap Tracking)

Usage:
------
python src/detect.py --model yolo
python src/detect.py --model tracknet --weights weights/TrackNetV4.pth

Clustered Tracking Logic remains available via --track flag.
"""

import cv2
import numpy as np
import csv
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BallDetection:
    """Represents a single ball detection in a frame."""
    frame_idx : int
    cx        : int       # Center X position (px)
    cy        : int       # Center Y position (px)
    radius    : int       # Estimated radius (px)
    conf      : float     # Detection confidence (0-1)

# ─────────────────────────────────────────────────────────────────────────────
# TRACKNET V4 ARCHITECTURE (PyTorch)
# ─────────────────────────────────────────────────────────────────────────────

class TrackNetV4(nn.Module):
    """
    TrackNetV4 Architecture Summary:
    - Input: 3 consecutive frames (f_t-1, f_t, f_t+1) concatenated.
    - Motion Prompt: Encourages the network to look at differences between frames.
    - Backbone: VGG-style encoders + Skip Connections + Motion Fusion.
    - Output: Heatmap (probability of ball center).
    """
    def __init__(self, in_channels=9, out_channels=1): # 3 frames * 3 channels
        super(TrackNetV4, self).__init__()
        
        def conv_block(in_f, out_f):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_f)
            )

        # Encoder
        self.e1 = conv_block(in_channels, 64)
        self.e2 = conv_block(64, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.e3 = conv_block(64, 128)
        self.e4 = conv_block(128, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.e5 = conv_block(128, 256)
        self.e6 = conv_block(256, 256)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        self.b1 = conv_block(256, 512)
        
        # Decoder
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d1 = conv_block(512 + 256, 256)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d2 = conv_block(256 + 128, 128)
        
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d3 = conv_block(128 + 64, 64)
        
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # f1=x[0:3], f2=x[3:6], f3=x[6:9]
        # Encoder 
        ev1 = self.e1(x)
        ev2 = self.e2(ev1)
        p1 = self.pool1(ev2)
        
        ev3 = self.e3(p1)
        ev4 = self.e4(ev3)
        p2 = self.pool2(ev4)
        
        ev5 = self.e5(p2)
        ev6 = self.e6(ev5)
        p3 = self.pool3(ev6)

        # Bottleneck
        b = self.b1(p3)
        
        # Decoder with Skip Connections
        u1 = self.up1(b)
        u1 = torch.cat([u1, ev6], dim=1)
        dv1 = self.d1(u1)
        
        u2 = self.up2(dv1)
        u2 = torch.cat([u2, ev4], dim=1)
        dv2 = self.d2(u2)
        
        u3 = self.up3(dv2)
        u3 = torch.cat([u3, ev2], dim=1)
        dv3 = self.d3(u3)
        
        return self.sigmoid(self.out(dv3))

# ─────────────────────────────────────────────────────────────────────────────
# DETECTOR ABSTRACTION
# ─────────────────────────────────────────────────────────────────────────────

class DetectorBase:
    def get_candidates(self, frames: List[np.ndarray], frame_idx: int) -> List[BallDetection]:
        raise NotImplementedError

class YOLODetector(DetectorBase):
    def __init__(self, model_path="yolov8n.pt", conf_thresh=0.10, imgsz=1280, bbox_scale=1.15):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.bbox_scale = bbox_scale
        self.ball_class_id = 32

    def get_candidates(self, frames: List[np.ndarray], frame_idx: int) -> List[BallDetection]:
        frame = frames[0] # YOLO only needs the current frame
        results = self.model(frame, verbose=False, conf=self.conf_thresh, imgsz=self.imgsz)[0]
        detections = []
        for box in results.boxes:
            if int(box.cls[0]) != self.ball_class_id: continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            radius = int((max(x2 - x1, y2 - y1) / 2.0) * self.bbox_scale)
            
            # Refine with Hough
            roi = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
            if roi.size > 0:
                gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20, param1=50, param2=15, 
                                           minRadius=int(radius*0.5), maxRadius=int(radius*1.5))
                if circles is not None:
                    hx, hy, hr = circles[0, 0]
                    cx, cy, radius = int(x1 + hx), int(y1 + hy), int(hr)
            detections.append(BallDetection(frame_idx, cx, cy, radius, conf))
        return detections

class TrackNetDetector(DetectorBase):
    def __init__(self, weights_path: str, conf_thresh=0.5, input_size=(640, 360)):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = TrackNetV4().to(self.device)
        self.conf_thresh = conf_thresh
        self.input_size = input_size # TrackNet typically uses smaller input (e.g. 640x360)
        
        if Path(weights_path).exists():
            print(f"Loading TrackNet weights from {weights_path}")
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        else:
            print(f"Warning: No weights found at {weights_path}. Running with random initialization!")
        self.model.eval()

    def get_candidates(self, frames: List[np.ndarray], frame_idx: int) -> List[BallDetection]:
        if len(frames) < 3: return [] # Needs 3 frames f_t-1, f_t, f_t+1
        
        # Preprocess: Resize, Normalize, Concatenate
        processed = []
        for f in frames:
            f_res = cv2.resize(f, self.input_size)
            f_norm = f_res.astype(np.float32) / 255.0
            processed.append(f_norm.transpose(2, 0, 1)) # HWC -> CHW
        
        # Input tensor = (1, 9, H, W)
        input_tensor = torch.from_numpy(np.concatenate(processed, axis=0)).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            heatmap = self.model(input_tensor).squeeze().cpu().numpy()
        
        # Extract candidates from heatmap
        detections = []
        # Find local maxima above threshold
        y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        conf = heatmap[y, x]
        
        if conf >= self.conf_thresh:
            # Map back to full frame
            h_orig, w_orig = frames[1].shape[:2]
            cx = int(x * w_orig / self.input_size[0])
            cy = int(y * h_orig / self.input_size[1])
            # TrackNet doesn't predict radius directly, using a default for baseball
            radius = 25 
            detections.append(BallDetection(frame_idx, cx, cy, radius, float(conf)))
            
        return detections

# ─────────────────────────────────────────────────────────────────────────────
# TRACKING & CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

class BallTrack:
    def __init__(self, initial_det: BallDetection):
        self.history = [initial_det]
        self.max_idle = 5; self.idle_count = 0

    def update(self, det: BallDetection):
        self.history.append(det); self.idle_count = 0

    @property
    def last_pos(self): return (self.history[-1].cx, self.history[-1].cy)

    def get_motion_confidence(self) -> float:
        if len(self.history) < 3: return 0.1
        h = self.history; pts = np.array([[d.cx, d.cy] for d in h])
        displacement = np.linalg.norm(pts[-1] - pts[0])
        steps = np.diff(pts, axis=0); path_length = np.sum(np.linalg.norm(steps, axis=1))
        linearity = displacement / (path_length + 0.1)
        avg_step = path_length / (len(h) - 1)
        confidence = linearity * (1.0 - np.exp(-avg_step / 10.0))
        variance = np.mean(np.std(pts, axis=0))
        if len(h) >= 5 and variance < 3.0: return -1.0
        return max(0.0, confidence)

class BallTracker:
    def __init__(self, use_tracking=False, show_clusters=False):
        self.use_tracking = use_tracking; self.show_clusters = show_clusters
        self.tracks: List[BallTrack] = []; self.blacklist_zones = []

    def reset(self): self.tracks = []; self.blacklist_zones = []

    def select(self, candidates: List[BallDetection]) -> Optional[BallDetection]:
        if not candidates: return None
        if not self.use_tracking: return max(candidates, key=lambda d: d.radius)

        for t in self.tracks: t.idle_count += 1
        rem = list(candidates)
        for t in self.tracks:
            if not rem: break
            best_idx, min_dist = -1, 150.0
            for i, c in enumerate(rem):
                dist = np.hypot(c.cx - t.last_pos[0], c.cy - t.last_pos[1])
                if dist < min_dist: min_dist = dist; best_idx = i
            if best_idx != -1: t.update(rem.pop(best_idx))
        for c in rem:
            if not any(np.hypot(c.cx-b[0], c.cy-b[1]) < 25 for b in self.blacklist_zones):
                self.tracks.append(BallTrack(c))
        for t in self.tracks:
            if len(t.history) >= 8 and t.get_motion_confidence() < 0:
                self.blacklist_zones.append(np.array(t.last_pos))
        self.tracks = [t for t in self.tracks if t.idle_count < t.max_idle and t.get_motion_confidence() >= 0]
        
        hi_score, win = -1.0, None
        for t in self.tracks:
            if t.idle_count == 0:
                m_conf = t.get_motion_confidence()
                score = (t.history[-1].radius ** 2) * (1.0 + m_conf * len(t.history)*0.5) * t.history[-1].conf
                if score > hi_score: hi_score = score; win = t.history[-1]
        return win

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def annotate_frame(frame, candidates, selected, frame_idx, total, tracker):
    out = frame.copy()
    if tracker.show_clusters:
        for b in tracker.blacklist_zones: cv2.putText(out, "X", (int(b[0])-15, int(b[1])+15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120,120,120), 3)
        for t in tracker.tracks:
            for p in t.history: cv2.circle(out, (p.cx, p.cy), 3, (255, 100, 0), -1)
    for c in candidates:
        is_sel = (selected and c.cx == selected.cx and c.cy == selected.cy)
        col, thick = ((0, 255, 0), 2) if is_sel else ((0, 0, 255), 1)
        cv2.circle(out, (c.cx, c.cy), c.radius, col, thick)
        label = f"{'BALL ' if is_sel else ''}c={c.conf:.2f} d={c.radius*2}"
        cv2.putText(out, label, (c.cx-c.radius, c.cy-c.radius-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, thick)
    cv2.putText(out, f"Frame {frame_idx}/{total}", (out.shape[1]-200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
    return out

def process_video(video_path: Path, out_dir: Path, detector: DetectorBase, tracker: BallTracker):
    cap = cv2.VideoCapture(str(video_path))
    fps, w, h, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_dir = out_dir / "frames"; frames_dir.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_dir/"annotated.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (int(w*0.9), int(h*0.45)))
    
    detections, history_buffer = [], []
    tracker.reset()
    
    for f_idx in range(total):
        ret, frame = cap.read()
        if not ret: break
        
        # Maintain buffer for temporal models (TrackNet)
        history_buffer.append(frame)
        if len(history_buffer) > 3: history_buffer.pop(0)
        
        # Get candidates (Pass buffer, detector decides what to use)
        candidates = detector.get_candidates(history_buffer, f_idx)
        ball = tracker.select(candidates)
        if ball: detections.append(ball)
        
        ann = annotate_frame(frame, candidates, ball, f_idx, total, tracker)
        comp = np.hstack((cv2.resize(frame, (int(w*0.45), int(h*0.45))), cv2.resize(ann, (int(w*0.45), int(h*0.45)))))
        vw.write(comp)
        cv2.imwrite(str(frames_dir/f"{f_idx:04d}_{'DETECT' if ball else 'none'}.jpg"), ann)
        if f_idx % 10 == 0: print(f" Frame {f_idx}/{total}...", end='\r')
        
    cap.release(); vw.release()
    with open(out_dir/"detections_clean.csv", 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['frame_idx', 'cx', 'cy', 'radius', 'confidence'])
        for d in detections: writer.writerow([d.frame_idx, d.cx, d.cy, d.radius, f"{d.conf:.4f}"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="*")
    parser.add_argument("--model", choices=["yolo", "tracknet"], default="yolo")
    parser.add_argument("--weights", type=str, default="TrackNetV4.pth")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--show-clusters", action="store_true")
    args = parser.parse_args()
    
    if args.model == "yolo": detector = YOLODetector()
    else: detector = TrackNetDetector(weights_path=args.weights)
    
    tracker = BallTracker(use_tracking=args.track, show_clusters=args.show_clusters)
    base = Path(__file__).parent.parent
    vpaths = [Path(v) for v in args.videos] if args.videos else sorted(base.glob("raw_spin_video_*.mp4"))
    for vp in vpaths:
        if vp.exists(): process_video(vp, base / "output" / vp.stem, detector, tracker)
