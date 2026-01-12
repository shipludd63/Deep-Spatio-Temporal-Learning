import os
import json
import cv2
import numpy as np
import subprocess
import matplotlib.pyplot as plt

def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
   
    img = bgr.astype(np.float32)
    mean_b = np.mean(img[:, :, 0]) + 1e-6
    mean_g = np.mean(img[:, :, 1]) + 1e-6
    mean_r = np.mean(img[:, :, 2]) + 1e-6
    mean_gray = (mean_b + mean_g + mean_r) / 3.0

    img[:, :, 0] *= (mean_gray / mean_b)
    img[:, :, 1] *= (mean_gray / mean_g)
    img[:, :, 2] *= (mean_gray / mean_r)

    return np.clip(img, 0, 255).astype(np.uint8)

def clahe_on_luminance(bgr: np.ndarray, clip_limit=2.0, tile=(8, 8)) -> np.ndarray:
    
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    L2 = clahe.apply(L)
    lab2 = cv2.merge([L2, A, B])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def skin_mask_heavy_light(bgr: np.ndarray) -> np.ndarray:
    
    wb = gray_world_white_balance(bgr)
    norm = clahe_on_luminance(wb, clip_limit=2.2, tile=(8, 8))

    blur = cv2.GaussianBlur(norm, (5, 5), 0)

    
    ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
    
    lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    # Tuned to be tolerant; adjust if too permissive/strict
    lower_hsv = np.array([0, 30, 40], dtype=np.uint8)
    upper_hsv = np.array([25, 190, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)

    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    
    mask = cv2.medianBlur(mask, 5)

    return mask

def apply_mask(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    
    return cv2.bitwise_and(bgr, bgr, mask=mask)


def process_video(input_path: str, output_path: str = "skin_segmented.mp4",
                  show_preview: bool = True, alpha_temporal: float = 0.75):
    

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    prev_mask_float = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        mask = skin_mask_heavy_light(frame)

        
        mask_f = mask.astype(np.float32) / 255.0
        if prev_mask_float is None:
            prev_mask_float = mask_f
        else:
            prev_mask_float = alpha_temporal * prev_mask_float + (1 - alpha_temporal) * mask_f

        mask_smooth = (prev_mask_float * 255.0).astype(np.uint8)
        _, mask_smooth = cv2.threshold(mask_smooth, 128, 255, cv2.THRESH_BINARY)

        segmented = apply_mask(frame, mask_smooth)

        out.write(segmented)

        if show_preview:
            # Visualize side-by-side (original | mask | segmented)
            mask_bgr = cv2.cvtColor(mask_smooth, cv2.COLOR_GRAY2BGR)
            preview = np.hstack([frame, mask_bgr, segmented])
            cv2.imshow("Original | Mask | Segmented", preview)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Saved segmented video to: {output_path}")


if __name__ == "__main__":
    # Example:
    # process_video("input.mp4", "skin_segmented.mp4", show_preview=True)
    process_video("input.mp4", "skin_segmented.mp4", show_preview=True, alpha_temporal=0.75)