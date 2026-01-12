import os
import json
import cv2
import numpy as np
import subprocess
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ultralytics import YOLO



def read_video_frames(video_path, max_frames=None, resize=None):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if resize is not None:
            frame = cv2.resize(frame, resize)
        frames.append(frame)
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    return frames

def save_frames_to_folder(frames, folder):
    os.makedirs(folder, exist_ok=True)
    paths = []
    for i, f in enumerate(frames):
        p = os.path.join(folder, f"{i:06d}.jpg")
        cv2.imwrite(p, f)
        paths.append(p)
    return paths

def plot_forecast(ax, real, pred, title, pred_name="Forecast"):
    x = np.arange(len(real))
    ax.plot(x, real, color="black", linewidth=1.2, label="Real Value")
    ax.plot(x, pred, color="blue", linewidth=1.0, label=pred_name)
    ax.set_title(title)
    ax.set_xlabel("Forecast Samples")
    ax.set_ylabel("Forecast Results")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

def plot_compare_three(real, pred_a, pred_b, name_a, name_b, title, save_path):
    plt.figure(figsize=(18, 6))
    x = np.arange(len(real))
    plt.plot(x, real, color="black", linewidth=1.2, label="Real Value")
    plt.plot(x, pred_a, color="blue", linewidth=1.0, label=name_a)
    plt.plot(x, pred_b, color="green", linewidth=1.0, label=name_b)
    plt.title(title)
    plt.xlabel("Forecast Samples")
    plt.ylabel("Forecast Results")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_error_highlight(real, pred, model_name, save_path):
    real = np.asarray(real, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    err = np.abs(real - pred)
    thr = np.quantile(err, 0.95)
    bad = err >= thr

    plt.figure(figsize=(14, 4))
    x = np.arange(len(real))
    plt.plot(x, real, color="black", linewidth=1.2, label="Real Value")
    plt.plot(x, pred, color="blue", linewidth=1.0, label=f"{model_name} Forecast")
    plt.scatter(x[bad], pred[bad], s=14, color="red", label="High Error")
    plt.title(f"Error Highlighted: {model_name} vs Real")
    plt.xlabel("Forecast Samples")
    plt.ylabel("Forecast Results")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def yolo_count(frames_bgr, weights, conf=0.25):
    model = YOLO(weights)
    out = []
    for fr in frames_bgr:
        res = model.predict(fr, conf=conf, verbose=False)
        n = 0 if res[0].boxes is None else len(res[0].boxes)
        out.append(n)
    return np.asarray(out, dtype=np.float32)

def run_external_detector(detector_name, command_list):
   
    print(f"[RUN] {detector_name}: {' '.join(command_list)}")
    r = subprocess.run(command_list, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise RuntimeError(f"{detector_name} inference failed.")
    return r.stdout

def parse_json_detections_to_counts(json_path):
   
    with open(json_path, "r") as f:
        data = json.load(f)
    counts = []
    for item in data:
        boxes = item.get("boxes", [])
        counts.append(len(boxes))
    return np.asarray(counts, dtype=np.float32)

def dsfd_count_direct(frames_dir, dsfd_infer_py, out_json):
   
    cmd = ["python", dsfd_infer_py, "--input_dir", frames_dir, "--out_json", out_json]
    run_external_detector("DSFD", cmd)
    return parse_json_detections_to_counts(out_json)

def retinaface_count_direct(frames_dir, retina_infer_py, out_json):
    
    cmd = ["python", retina_infer_py, "--input_dir", frames_dir, "--out_json", out_json]
    run_external_detector("RetinaFace", cmd)
    return parse_json_detections_to_counts(out_json)


class SequenceDataset(Dataset):
    def __init__(self, series, seq_len=16):
        self.series = np.asarray(series, dtype=np.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.series) - self.seq_len

    def __getitem__(self, idx):
        x = self.series[idx:idx+self.seq_len]
        y = self.series[idx+self.seq_len]
        return torch.tensor(x).unsqueeze(-1), torch.tensor(y).unsqueeze(-1)

class CNNBiLSTM(nn.Module):
    def __init__(self, cnn_ch=32, lstm_h=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, cnn_ch, 3, padding=1), nn.ReLU(),
            nn.Conv1d(cnn_ch, cnn_ch, 3, padding=1), nn.ReLU()
        )
        self.lstm = nn.LSTM(cnn_ch, lstm_h, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(2*lstm_h, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (B,T,1)
        x = x.transpose(1, 2)      # (B,1,T)
        f = self.cnn(x)            # (B,C,T)
        f = f.transpose(1, 2)      # (B,T,C)
        out, _ = self.lstm(f)      # (B,T,2H)
        return self.fc(out[:, -1, :])

def train_cnn_bilstm(series, seq_len=16, epochs=30, lr=1e-3, batch_size=64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SequenceDataset(series, seq_len)
    n = len(ds)
    n_train = int(0.8 * n)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n - n_train])
    tr = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    va = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = CNNBiLSTM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_ds)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in va:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                va_loss += loss.item() * xb.size(0)
        va_loss /= len(val_ds)

        if ep == 1 or ep % 5 == 0:
            print(f"Epoch {ep:02d}: train={tr_loss:.4f} val={va_loss:.4f}")

    return model

@torch.no_grad()
def forecast(model, series, seq_len=16):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)

    series = np.asarray(series, dtype=np.float32)
    preds = []
    for i in range(len(series) - seq_len):
        x = torch.tensor(series[i:i+seq_len]).view(1, seq_len, 1).to(device)
        yhat = model(x).cpu().numpy().ravel()[0]
        preds.append(yhat)
    real_aligned = series[seq_len:]
    return real_aligned, np.asarray(preds, dtype=np.float32)


# =========================================================
# D) MAIN
# =========================================================
def main():
    # ---------- USER SETTINGS ----------
    video_path = "input.mp4"
    max_frames = 1500
    resize = (640, 640)

    # YOLO face weights (must be face-detection models)
    yolov8_weights = "yolov8_face.pt"
    yolov9_weights = "yolov9_face.pt"

    # DSFD + RetinaFace inference entry scripts (YOU provide paths)
    dsfd_infer_py = "path/to/dsfd_infer.py"
    retina_infer_py = "path/to/retina_infer.py"

    work_dir = "work_frames"
    dsfd_json = "dsfd_out.json"
    retina_json = "retina_out.json"

    # If you have ground truth per frame, load it and replace `real`
    # Example: real = np.loadtxt("gt_counts.csv")
    real_source = "retinaface"  # choose: "dsfd" / "retinaface" / "yolov9" / "gt"

    # ---------- LOAD FRAMES ----------
    frames = read_video_frames(video_path, max_frames=max_frames, resize=resize)
    print("Frames loaded:", len(frames))

    # ---------- SAVE FRAMES (for external repos) ----------
    save_frames_to_folder(frames, work_dir)

    # ---------- RUN BASELINES ----------
    print("YOLOv8 running...")
    y8 = yolo_count(frames, yolov8_weights)

    print("YOLOv9 running...")
    y9 = yolo_count(frames, yolov9_weights)

    print("DSFD running (external)...")
    dsfd = dsfd_count_direct(work_dir, dsfd_infer_py, dsfd_json)

    print("RetinaFace running (external)...")
    retina = retinaface_count_direct(work_dir, retina_infer_py, retina_json)

    # ---------- DEFINE REAL SERIES ----------
    if real_source == "dsfd":
        real = dsfd
    elif real_source == "retinaface":
        real = retina
    elif real_source == "yolov9":
        real = y9
    else:
        raise ValueError("If you have GT, load it and set real_source='gt' (edit code).")

    # ---------- CNN-BiLSTM ----------
    seq_len = 16
    print("Training CNN-BiLSTM on REAL series...")
    model = train_cnn_bilstm(real, seq_len=seq_len, epochs=30)

    real_aligned, cnn_pred = forecast(model, real, seq_len=seq_len)

    # Align baselines
    y8a, y9a = y8[seq_len:], y9[seq_len:]
    dsfda, retinaa = dsfd[seq_len:], retina[seq_len:]

    # ---------- FIGURE: 2x2 like your baseline plot ----------
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    plot_forecast(axes[0, 0], real_aligned, y8a, "YOLO v8 Forecast vs Real (Noisy Images)", "YOLO v8 Forecast")
    plot_forecast(axes[0, 1], real_aligned, y9a, "YOLO v9 Forecast vs Real (Noisy Images)", "YOLO v9 Forecast")
    plot_forecast(axes[1, 0], real_aligned, dsfda, "DSFD Forecast vs Real (Noisy Images)", "DSFD Forecast")
    plot_forecast(axes[1, 1], real_aligned, retinaa, "RetinaFace Forecast vs Real (Noisy Images)", "RetinaFace Forecast")
    plt.tight_layout()
    plt.savefig("baseline_grid.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ---------- FIGURE: baseline vs CNN-BiLSTM vs real ----------
    plot_compare_three(
        real_aligned,
        pred_a=y9a,
        pred_b=cnn_pred,
        name_a="YOLO v9 Forecast",
        name_b="CNN-BiLSTM Forecast",
        title="YOLO v9 vs CNN-BiLSTM Forecast vs Real Values",
        save_path="yolov9_vs_cnn_bilstm.png"
    )

    # ---------- Error-highlight ----------
    plot_error_highlight(real_aligned, y9a, "YOLO v9", "error_yolov9.png")
    plot_error_highlight(real_aligned, cnn_pred, "CNN-BiLSTM", "error_cnn_bilstm.png")

    print("Saved: baseline_grid.png, yolov9_vs_cnn_bilstm.png, error_*.png")


if __name__ == "__main__":
    main()