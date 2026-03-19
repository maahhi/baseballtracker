import cv2
import numpy as np
import csv
import json
from pathlib import Path

# =============================================================================
# FINAL SEAM EXTRACTION PIPELINE: PRE-CLEANING + RIDGE DETECTION
# =============================================================================

def final_seam_pipeline(crop_img, cx_rel, cy_rel, r):
    """
    Combines advanced shadow removal and denoising with Hessian ridge detection.
    """
    h, w = crop_img.shape[:2]
    
    # ---------------------------------------------------------
    # PART 1: ADVANCED PRE-CLEANING (SHADOWS & NOISE)
    # ---------------------------------------------------------
    
    # 1. Bilateral to smooth leather while keeping edges
    denoised = cv2.bilateralFilter(crop_img, 7, 75, 75)
    
    # 2. LAB and CLAHE for Contrast
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b_chan = cv2.split(lab)
    
    # Lighting Gradient Removal (Subtract blurred background)
    bg_size = int(r * 0.8) | 1
    background = cv2.GaussianBlur(l, (bg_size, bg_size), 0)
    l_flat = cv2.addWeighted(l, 1, background, -1, 128)
    
    # High-gain CLAHE for extreme contrast
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    l_enhanced = clahe.apply(l_flat)
    
    # Median blur for salt & pepper noise
    l_clean = cv2.medianBlur(l_enhanced, 3)
    
    # 3. CONNECTED COMPONENT FILTERING
    # Delete isolated dark noise before ridge detection
    _, dark_cand = cv2.threshold(l_clean, 110, 255, cv2.THRESH_BINARY_INV)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_cand, connectivity=8)
    l_final = l_clean.copy().astype(float)
    min_area = int(r * 0.15) 
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            l_final[labels == i] = 160 
    l_final = np.clip(l_final, 0, 255).astype(np.uint8)
    
    # ---------------------------------------------------------
    # PART 2: HESSIAN RIDGE DETECTION & SKELETONIZATION
    # ---------------------------------------------------------
    
    # 4. Hessian ridge detection on CLEANED L-channel
    gray = l_final.astype(float)
    sigma = 1.3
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
    
    # Threshold for ridges (using cleaner data allows higher percentile)
    ridge_mask = np.zeros_like(lambda1, dtype=np.uint8)
    if lambda1.max() > 0:
        ridge_mask[lambda1 > np.percentile(lambda1, 95)] = 255
        
    # Boundary cleanup
    circ_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circ_mask, (int(cx_rel), int(cy_rel)), int(r * 0.90), 255, -1)
    mask = cv2.bitwise_and(ridge_mask, circ_mask)
    
    # 5. SKELETONIZATION
    skel = np.zeros(mask.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
    temp_mask = mask.copy()
    while True:
        eroded = cv2.erode(temp_mask, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(temp_mask, temp)
        skel = cv2.bitwise_or(skel, temp)
        temp_mask = eroded.copy()
        if cv2.countNonZero(temp_mask) == 0: break
    
    mask = cv2.dilate(skel, np.ones((2,2), np.uint8))
    
    # 6. EXTRACT FOR DATA
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seam_segments = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 5: continue
        seam_segments.append([[int(p[0][0]), int(p[0][1])] for p in cnt])

    # 7. VISUAL REPRESENTATION
    # Use the cleaned final L channel for the background to show the 'clean' ball
    # Reconstruct a cleaner BGR image for showing
    clean_lab = cv2.merge((l_final, a, b_chan))
    clean_bgr = cv2.cvtColor(clean_lab, cv2.COLOR_LAB2BGR)
    clean_bgr = cv2.bitwise_and(clean_bgr, clean_bgr, mask=circ_mask)
    
    highlight_img = clean_bgr.copy().astype(float)
    yellow = np.array([0, 255, 255], dtype=float)
    alpha = 0.5
    highlight_img[mask > 0] = (1.0 - alpha) * highlight_img[mask > 0] + alpha * yellow
    highlight_img = np.clip(highlight_img, 0, 255).astype(np.uint8)
    
    # Blue Perimeter
    cv2.circle(highlight_img, (int(cx_rel), int(cy_rel)), int(r), (255, 0, 0), 1)
    
    return highlight_img, seam_segments

def run_final_pipeline():
    base_dir = Path(__file__).resolve().parent.parent
    output_dir = base_dir / "output"
    
    for video_folder in sorted(output_dir.iterdir()):
        if not video_folder.is_dir(): continue
        csv_path = video_folder / "detections_clean.csv"
        if not csv_path.exists(): continue
        
        video_stem = video_folder.name
        video_path = base_dir / f"{video_stem}.mp4"
        if not video_path.exists():
            candidates = list(base_dir.glob(f"{video_stem}*.mp4"))
            if candidates:
                video_path = candidates[0]
            else:
                continue

        print(f"Running Final Pipeline: {video_folder.name}")
        final_out_dir = video_folder / "final_seam_output"
        final_out_dir.mkdir(exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        all_seam_data = {}
        
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame_idx = int(row['frame_idx'])
                cx, cy, r = int(row['cx']), int(row['cy']), int(row['radius'])
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret: continue
                
                margin = int(r * 0.2)
                x1, y1 = max(0, cx - r - margin), max(0, cy - r - margin)
                x2, y2 = min(frame.shape[1], cx + r + margin), min(frame.shape[0], cy + r + margin)
                crop = frame[y1:y2, x1:x2].copy()
                
                cx_rel, cy_rel = cx - x1, cy - y1
                highlighted, segments = final_seam_pipeline(crop, cx_rel, cy_rel, r)
                
                cv2.imwrite(str(final_out_dir / f"{frame_idx:04d}_seam_final.jpg"), highlighted)
                all_seam_data[frame_idx] = {"cx": cx, "cy": cy, "radius": r, "segments": segments}
                
        with open(video_folder / "final_seams.json", 'w') as f:
            json.dump(all_seam_data, f, indent=2)
        cap.release()

if __name__ == "__main__":
    run_final_pipeline()
