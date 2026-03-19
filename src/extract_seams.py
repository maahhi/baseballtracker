import cv2
import numpy as np
import csv
import json
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================
# Optional Roboflow Seam Classification
# Set your API Key here if you wish to enable feature detection.
ROBOFLOW_API_KEY = None # "YOUR_API_KEY"
ENABLE_CLASSIFICATION = False

# =============================================================================
# SEAM DETECTION LOGIC
# =============================================================================

def detect_seams(crop_img, cx_rel, cy_rel, r):
    """
    Detects clean curvilinear red seams with adaptive params for blurriness.
    """
    # 1. Preprocess: LAB and CLAHE
    lab = cv2.cvtColor(crop_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    # 2. Estimate Blur/Sharpness for adaptive parameter selection
    # Using variance of Laplacian as a proxy for sharpness
    laplacian_var = cv2.Laplacian(cl, cv2.CV_64F).var()
    # High variance = sharp (~300+), Low variance = blurry (<100)
    
    # Select Sigma (Scale of feature) and Threshold (Percentile) adaptively
    if laplacian_var < 120:     # Blurry (often further away)
        sigma = 1.8
        perc = 91
        dark_thresh = 13
    elif laplacian_var < 250:   # Moderate blur
        sigma = 1.5
        perc = 93
        dark_thresh = 15
    else:                       # Sharp (close to camera)
        sigma = 1.2
        perc = 95
        dark_thresh = 18
    
    # 3. DARKNESS ASPECT: Use Black Top-Hat transform
    kernel_size = int(r * 0.15) | 1
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    black_tophat = cv2.morphologyEx(cl, cv2.MORPH_BLACKHAT, tophat_kernel)
    _, dark_mask = cv2.threshold(black_tophat, dark_thresh, 255, cv2.THRESH_BINARY)
    
    # 4. RIDGE DETECTION: Hessian Eigenvalues (Structural Search)
    gray = cl.astype(float)
    ksize = int(6 * sigma) | 1
    blur = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    dxx = cv2.Sobel(blur, cv2.CV_64F, 2, 0, ksize=3)
    dyy = cv2.Sobel(blur, cv2.CV_64F, 0, 2, ksize=3)
    dxy = cv2.Sobel(blur, cv2.CV_64F, 1, 1, ksize=3)
    
    tr = dxx + dyy
    det = dxx * dyy - dxy**2
    delta = tr**2 - 4*det
    delta[delta < 0] = 0
    lambda1 = (tr + np.sqrt(delta)) / 2.0
    lambda1[lambda1 < 0] = 0
    
    # 5. Filter for Ridges using adaptive percentile
    ridge_mask = np.zeros_like(lambda1, dtype=np.uint8)
    if lambda1.max() > 0:
        ridge_mask[lambda1 > np.percentile(lambda1, perc)] = 255
    
    # 6. COLOR: Red bias
    red_mask = (a > 126).astype(np.uint8) * 255
    
    # Combine
    seam_features = cv2.bitwise_or(red_mask, dark_mask)
    mask = cv2.bitwise_and(ridge_mask, seam_features)
    
    # 7. REMOVE EDGE RING (88% radius)
    h, w = mask.shape
    circ_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circ_mask, (int(cx_rel), int(cy_rel)), int(r * 0.88), 255, -1)
    mask = cv2.bitwise_and(mask, circ_mask)
    
    # 8. SKELETONIZATION
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    
    # Iterative erosion skeletonizer
    skel = np.zeros(mask.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
    temp_mask = mask.copy()
    while True:
        eroded = cv2.erode(temp_mask, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(temp_mask, temp)
        skel = cv2.bitwise_or(skel, temp)
        temp_mask = eroded.copy()
        if cv2.countNonZero(temp_mask) == 0:
            break
    
    # Slightly thicken skeleton for visibility
    mask = cv2.dilate(skel, np.ones((2,2), np.uint8))

    # 8. EXTRACT SEGMENT COORDINATES
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seam_segments = []
    for cnt in contours:
        # Filter small noise spots
        if cv2.contourArea(cnt) < 10:
            continue
        segment = [[int(p[0][0]), int(p[0][1])] for p in cnt]
        seam_segments.append(segment)

    # 9. VISUAL HIGHLIGHT & PERIMETER
    highlight_img = crop_img.copy().astype(float)
    yellow = np.array([0, 255, 255], dtype=float) # BGR Yellow
    alpha = 0.5
    highlight_img[mask > 0] = (1.0 - alpha) * highlight_img[mask > 0] + alpha * yellow
    highlight_img = np.clip(highlight_img, 0, 255).astype(np.uint8)
    
    # Draw Ball Perimeter (Blue circle)
    cv2.circle(highlight_img, (int(cx_rel), int(cy_rel)), int(r), (255, 0, 0), 1)

    return highlight_img, seam_segments

# =============================================================================
# PIPELINE EXECUTION
# =============================================================================

def process_all_detections():
    base_dir = Path(__file__).resolve().parent.parent
    output_dir = base_dir / "output"
    
    # Roboflow initialization (optional)
    roboflow_model = None
    if ENABLE_CLASSIFICATION and ROBOFLOW_API_KEY:
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key=ROBOFLOW_API_KEY)
            project = rf.workspace().project("baseball-seam-classification")
            roboflow_model = project.version(1).model
            print("Roboflow Classification model initialized.")
        except Exception as e:
            print(f"Warning: Could not initialize Roboflow: {e}")

    # Iterate through each video output folder
    for video_folder in sorted(output_dir.iterdir()):
        if not video_folder.is_dir():
            continue
            
        csv_path = video_folder / "detections_clean.csv"
        if not csv_path.exists():
            continue

        # Find the source video file
        video_stem = video_folder.name
        video_path = base_dir / f"{video_stem}.mp4"
        if not video_path.exists():
             candidates = list(base_dir.glob(f"{video_stem}*.mp4"))
             if candidates:
                 video_path = candidates[0]
             else:
                 print(f"Source video for {video_folder.name} not found.")
                 continue

        print(f"Processing Seams: {video_folder.name}")
        
        # Setup folders
        seams_out_dir = video_folder / "crops_seams"
        seams_out_dir.mkdir(exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open video {video_path}")
            continue

        all_seam_data = {}

        # 1. Extract detections from cleaning CSV
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame_idx = int(row['frame_idx'])
                cx, cy, r = int(row['cx']), int(row['cy']), int(row['radius'])
                
                # Seek to video frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    continue
                
                # Crop with a small 10% margin to ensure the whole ball is visible
                margin = int(r * 0.1)
                x1, y1 = max(0, cx - r - margin), max(0, cy - r - margin)
                x2, y2 = min(frame.shape[1], cx + r + margin), min(frame.shape[0], cy + r + margin)
                
                crop = frame[y1:y2, x1:x2].copy()
                if crop.size == 0:
                    continue
                
                # Relative ball center within the crop
                cx_rel = cx - x1
                cy_rel = cy - y1
                
                # 2. RUN SEAM DETECTION
                highlighted, segments = detect_seams(crop, cx_rel, cy_rel, r)
                
                # 3. OPTIONAL ROBOFLOW CLASSIFICATION (Facet Identification)
                classification = "disabled"
                if roboflow_model:
                     try:
                         # Classification label of which side of the ball we see
                         # roboflow_model.predict(crop).save("prediction.jpg")
                         res = roboflow_model.predict(crop).json()
                         if 'predictions' in res and len(res['predictions']) > 0:
                             classification = res['predictions'][0]['class']
                     except Exception as e:
                         classification = f"error: {str(e)}"

                # 4. SAVE OUTPUTS
                cv2.imwrite(str(seams_out_dir / f"{frame_idx:04d}_seam.jpg"), highlighted)
                
                all_seam_data[frame_idx] = {
                    "cx": cx, "cy": cy, "radius": r,
                    "crop_bbox": [x1, y1, x2, y2],
                    "seam_segments": segments,
                    "facet_classification": classification
                }

        # Save all results to the JSON file
        with open(video_folder / "seams_coordinates.json", 'w') as f:
            json.dump(all_seam_data, f, indent=2)

        cap.release()
        print(f"Finished {video_folder.name}. Results in {seams_out_dir}")

if __name__ == "__main__":
    process_all_detections()
