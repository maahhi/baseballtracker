# Ball Analysis & Seam Extraction Pipeline 🥎

A robust Computer Vision pipeline designed for high-resolution, high-speed sports videos. This system provides automated ball detection, tracking, and precise seam coordinate extraction through advanced image processing.

---

## 🚀 Key Features

- **Multi-Model Detection**: 
  - **YOLOv8 Support**: High-performance real-time object detection for rapid ball localization.
  - **TrackNet V4 Integration**: Specialized motion-aware heatmap tracking using temporal history (f_t-1, f_t, f_t+1) to ensure zero-dropout tracking in complex frames.
- **Advanced Seam Extraction**: 
  - **Hessian Ridge Detection**: Structural analysis of the ball's surface to isolate curvilinear features.
  - **Adaptive Contrast Enhancement**: Utilizes LAB color space transformation and CLAHE (Contrast Limited Adaptive Histogram Equalization) for extreme visibility.
  - **Automatic Denoising**: Multistage filtering (Bilateral + Median + Connected Component) to eliminate salt-and-pepper noise while preserving critical seam detail.
- **Professional Data Export**:
  - Detailed frame-by-frame JSON/CSV output with (x, y, radius) and seam segment coordinates.
  - Automated visualization crops and side-by-side performance overlays.

---

## 📂 Project Structure

```bash
├── src/
│   ├── detect.py               # Core detection and tracking logic (YOLO/TrackNet)
│   ├── seam_final_pipeline.py  # Final optimized ridge detection and extraction
│   ├── extract_seams.py        # Alternative seam analysis with adaptive blur handling
│   └── seam_test_advanced.py  # Diagnostic tool for shadow removal and denoising
├── output/                     # Generated results, crops, and annotated videos
├── requirements.txt            # Project dependencies
└── yolov8n.pt                  # Pre-trained model weights
```

---

## 🛠️ Installation

1. **Clone the repository** (or ensure all files are in the project folder).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Download Weights**: Ensure `yolov8n.pt` and your TrackNet weights are in the appropriate directory.

---

## 📖 Usage

### 1. Run Ball Detection
Perform detection on all raw spin videos in the root directory:
```bash
python src/detect.py --model yolo --track
```
*Options:*
- `--model`: `yolo` (default) or `tracknet`
- `--track`: Enable clustered tracking logic for smoother trajectories.
- `--show-clusters`: Display diagnostic tracking history.

### 2. Extract Seams
Once detection results are generated (saved in `output/[video_name]/`), run the final seam extraction pipeline:
```bash
python src/seam_final_pipeline.py
```

### 3. Advanced Diagnostic Tests
For fine-tuning on extremely noisy footage:
```bash
python src/seam_test_advanced.py
```

---

## 📊 Outputs & Insights

Each video processed creates a dedicated output folder containing:
- `annotated.mp4`: A dual-pane visualization showing the raw frame vs. the tracking overlay.
- `detections_clean.csv`: Refined historical record of the ball's path.
- `final_seams.json`: JSON structure containing precise seam pixel coordinates for physical analysis.
- `final_seam_output/`: Individual frame crops highlighting the detected seams in yellow.

---

## ⚖️ License
Proprietary and optimized for high-performance sports analytics.
