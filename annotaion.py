import os
import json
import cv2
import numpy as np
import subprocess
import matplotlib.pyplot as plt

ROI_SPECS = [
    (1,  70,  80, 60),   
    (2,  9,   70, 60),   
    (3,  107, 70, 60),   
    (4,  336, 70, 60),   
    (5,  338, 70, 60),  

    (7,  33,  90, 70),   
    (8,  133, 90, 70),   
    (9,  168, 70, 60),   
    (10, 263, 90, 70),   
    (12, 61,  110, 70),  

    (13, 291, 110, 70),  
    (14, 13,  120, 70),  
    (15, 14,  120, 70),  
    (16, 78,  110, 70),  
    (17, 308, 110, 70),  

    (19, 234, 110, 70),  
    (20, 454, 110, 70),  
    (21, 152, 120, 70),  
    (22, 61,  110, 70),  
    (24, 291, 110, 70),  
]

def clamp_rect(x1, y1, x2, y2, w, h):
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1: x2 = min(w - 1, x1 + 1)
    if y2 <= y1: y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2

def make_montage(patches, labels, tile_size=(160, 120), cols=5, pad=18):
    tiles = []
    for p in patches:
        if p is None:
            blank = np.ones((tile_size[1], tile_size[0], 3), dtype=np.uint8) * 255
            tiles.append(blank)
        else:
            tiles.append(cv2.resize(p, tile_size))

    n = len(tiles)
    rows = int(np.ceil(n / cols))
    W = cols * tile_size[0] + (cols + 1) * pad
    H = rows * tile_size[1] + (rows + 1) * pad + rows * 30

    canvas = np.ones((H, W, 3), dtype=np.uint8) * 255

    idx = 0
    y = pad
    for r in range(rows):
        x = pad
        for c in range(cols):
            if idx >= n:
                break

            # label text
            cv2.putText(canvas, str(labels[idx]), (x, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2, cv2.LINE_AA)

            # tile
            tile_y = y + 30
            canvas[tile_y:tile_y + tile_size[1], x:x + tile_size[0]] = tiles[idx]

            x += tile_size[0] + pad
            idx += 1
        y += tile_size[1] + pad + 30

    return canvas

def extract_face_rois(image_path, out_face_with_boxes="face_rois.png", out_montage="roi_montage.png"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = img.shape[:2]

    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(static_image_mode=True,
                          refine_landmarks=True,
                          max_num_faces=1,
                          min_detection_confidence=0.5) as face_mesh:

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            raise RuntimeError("No face detected.")

        lm = res.multi_face_landmarks[0].landmark

        face_with_boxes = img.copy()
        patches = []
        labels = []

        for roi_id, lm_idx, bw, bh in ROI_SPECS:
            cx = int(lm[lm_idx].x * w)
            cy = int(lm[lm_idx].y * h)

            x1 = cx - bw // 2
            y1 = cy - bh // 2
            x2 = cx + bw // 2
            y2 = cy + bh // 2
            x1, y1, x2, y2 = clamp_rect(x1, y1, x2, y2, w, h)

            patch = img[y1:y2, x1:x2].copy()

            
            cv2.rectangle(face_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(face_with_boxes, str(roi_id), (x1 + 5, y1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            patches.append(patch)
            labels.append(roi_id)

        montage = make_montage(patches, labels, tile_size=(160, 120), cols=5, pad=18)

        cv2.imwrite(out_face_with_boxes, face_with_boxes)
        cv2.imwrite(out_montage, montage)

        print("Saved:", out_face_with_boxes)
        print("Saved:", out_montage)


if __name__ == "__main__":
    extract_face_rois("QQ.png",
                      out_face_with_boxes="face_rois.png",
                      out_montage="roi_montage.png")