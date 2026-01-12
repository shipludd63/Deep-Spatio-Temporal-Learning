import os
import json
import cv2
import numpy as np
import subprocess
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from ultralytics import YOLO



def add_gaussian_noise(img_bgr, sigma=15):
    noise = np.random.normal(0, sigma, img_bgr.shape).astype(np.float32)
    noisy = img_bgr.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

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

def plot_forecast(ax, real, pred, title, pred_name="Forecast"):
    x = np.arange(len(real))
    ax.plot(x, real, color="black", linewidth=1.2, label="Real Value")
    ax.plot(x, pred, color="blue", linewidth=1.0, label=pred_name)
    ax.set_title(title)
    ax.set_xlabel("Forecast Samples")
    ax.set_ylabel("Forecast Results")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

def plot_two_model_compare(real, pred_a, pred_b, name_a="YOLO v10 Forecast", name_b="CNN-BiLSTM Forecast",
                           title="YOLO v10 vs CNN-BiLSTM Forecast vs Real Values", save_path=None):
    plt.figure(figsize=(16, 6))
    x = np.arange(len(real))
    plt.plot(x, real, color="black", linewidth=1.2, label="Real Value")
    plt.plot(x, pred_a, color="blue", linewidth=1.0, label=name_a)
    plt.plot(x, pred_b, color="green", linewidth=1.0, label=name_b)
    plt.title(title)
    plt.xlabel("Forecast Samples")
    plt.ylabel("Forecast Results")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_error_highlight(real, pred, model_name="Model", save_path=None):
    err = np.abs(np.array(real) - np.array(pred))

    fig, ax = plt.subplots(1, 1, figsize=(12, 4))
    x = np.arange(len(real))
    ax.plot(x, real, color="black", linewidth=1.2, label="Real Value")
    ax.plot(x, pred, color="blue", linewidth=1.0, label=f"{model_name} Forecast")

    # highlight large errors (top 5% by default)
    thr = np.quantile(err, 0.95)
    bad = err >= thr
    ax.scatter(x[bad], np.array(pred)[bad], s=12, label="High Error", color="red")

    ax.set_title(f"Error Highlighted: {model_name} vs Real")
    ax.set_xlabel("Forecast Samples")
    ax.set_ylabel("Forecast Results")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=90)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def yolo_face_count(frames_bgr, yolo_weights, conf=0.25, noisy=False, noise_sigma=15):
    model = YOLO(yolo_weights)
    counts = []

    for frame in frames_bgr:
        img = add_gaussian_noise(frame, sigma=noise_sigma) if noisy else frame
        res = model.predict(img, conf=conf, verbose=False)
        # res[0].boxes contains detections; count boxes:
        n = 0 if res[0].boxes is None else len(res[0].boxes)
        counts.append(n)

    return np.array(counts, dtype=np.float32)

def dsfd_face_count_stub(frames_bgr, noisy=False, noise_sigma=15):
    
    raise NotImplementedError(
        
    )

def retinaface_face_count_stub(frames_bgr, noisy=False, noise_sigma=15):
  
    raise NotImplementedError(
        
    )

def load_counts_from_csv(csv_path):
    
    arr = np.loadtxt(csv_path, delimiter=",")
    
    if arr.ndim > 1:
        arr = arr[:, 0]
    return arr.astype(np.float32)



class SequenceDataset(Dataset):
   
   
    def __init__(self, series, seq_len=16):
        self.series = np.asarray(series, dtype=np.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.series) - self.seq_len

    def __getitem__(self, idx):
        x = self.series[idx:idx+self.seq_len]
        y = self.series[idx+self.seq_len]
        # shape: (seq_len, 1)
        return torch.tensor(x).unsqueeze(-1), torch.tensor(y).unsqueeze(-1)

class CNNBiLSTMForecaster(nn.Module):
    
    def __init__(self, in_ch=1, cnn_ch=32, lstm_h=64, num_layers=1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=in_ch, out_channels=cnn_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=cnn_ch, out_channels=cnn_ch, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.bilstm = nn.LSTM(
            input_size=cnn_ch,
            hidden_size=lstm_h,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Sequential(
            nn.Linear(2*lstm_h, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (B, T, 1)
        x = x.transpose(1, 2)            # (B, 1, T)
        f = self.cnn(x)                  # (B, cnn_ch, T)
        f = f.transpose(1, 2)            # (B, T, cnn_ch)
        out, _ = self.bilstm(f)          # (B, T, 2*lstm_h)
        y = self.fc(out[:, -1, :])       # last step
        return y

def train_forecaster(series, seq_len=16, epochs=30, lr=1e-3, batch_size=64, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    ds = SequenceDataset(series, seq_len=seq_len)
    n = len(ds)
    n_train = int(0.8 * n)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n - n_train])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = CNNBiLSTMForecaster().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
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
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                va_loss += loss.item() * xb.size(0)
        va_loss /= len(val_ds)

        if ep % 5 == 0 or ep == 1:
            print(f"Epoch {ep:02d}: train={tr_loss:.4f}, val={va_loss:.4f}")

    return model

@torch.no_grad()
def forecast_series(model, series, seq_len=16, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    series = np.asarray(series, dtype=np.float32)
    preds = []
    
    for i in range(len(series) - seq_len):
        x = torch.tensor(series[i:i+seq_len]).view(1, seq_len, 1).to(device)
        yhat = model(x).cpu().numpy().ravel()[0]
        preds.append(yhat)

    
    real_aligned = series[seq_len:]
    preds = np.array(preds, dtype=np.float32)
    return real_aligned, preds


def main():
  
    video_path = "input.mp4"
    YOLOV8_WEIGHTS = "yolov8_face.pt"
    YOLOV9_WEIGHTS = "yolov9_face.pt"

    # If you already have DSFD/RetinaFace counts in CSV:
    DSFD_CSV = None         # e.g. "dsfd_counts.csv"
    RETINAFACE_CSV = None   # e.g. "retinaface_counts.csv"

    noisy = True
    noise_sigma = 18

    
    frames = read_video_frames(video_path, max_frames=1600, resize=(640, 640))
    print("Frames:", len(frames))


    print("Running YOLOv8...")
    y8 = yolo_face_count(frames, YOLOV8_WEIGHTS, noisy=noisy, noise_sigma=noise_sigma)

    print("Running YOLOv9...")
    y9 = yolo_face_count(frames, YOLOV9_WEIGHTS, noisy=noisy, noise_sigma=noise_sigma)

    if DSFD_CSV:
        dsfd = load_counts_from_csv(DSFD_CSV)
    else:
        dsfd = None

    if RETINAFACE_CSV:
        retina = load_counts_from_csv(RETINAFACE_CSV)
    else:
        retina = None

    
    real = y9.copy()

    print("Training CNN-BiLSTM...")
    seq_len = 16
    model = train_forecaster(real, seq_len=seq_len, epochs=30, lr=1e-3, batch_size=64)

    real_aligned, cnn_bilstm_pred = forecast_series(model, real, seq_len=seq_len)

    
    y8_aligned = y8[seq_len:]
    y9_aligned = y9[seq_len:]

    
    dsfd_aligned = dsfd[seq_len:] if dsfd is not None else None
    retina_aligned = retina[seq_len:] if retina is not None else None

    
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    plot_forecast(axes[0, 0], real_aligned, y8_aligned, "YOLO v8 Forecast vs Real (Noisy Images)", "YOLO v8 Forecast")
    plot_forecast(axes[0, 1], real_aligned, y9_aligned, "YOLO v9 Forecast vs Real (Noisy Images)", "YOLO v9 Forecast")

    if dsfd_aligned is not None:
        plot_forecast(axes[1, 0], real_aligned, dsfd_aligned, "DSFD Forecast vs Real (Noisy Images)", "DSFD Forecast")
    else:
        axes[1, 0].set_title("DSFD Forecast vs Real (Noisy Images) [Not Provided]")
        axes[1, 0].axis("off")

    if retina_aligned is not None:
        plot_forecast(axes[1, 1], real_aligned, retina_aligned, "RetinaFace Forecast vs Real (Noisy Images)", "RetinaFace Forecast")
    else:
        axes[1, 1].set_title("RetinaFace Forecast vs Real (Noisy Images) [Not Provided]")
        axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig("baseline_forecast_grid.png", dpi=300, bbox_inches="tight")
    plt.show()


    plot_two_model_compare(
        real_aligned,
        pred_a=y8_aligned,
        pred_b=cnn_bilstm_pred,
        name_a="YOLO v8 Forecast",
        name_b="CNN-BiLSTM Forecast",
        title="YOLO v8 vs CNN-BiLSTM Forecast vs Real Values",
        save_path="yolov8_vs_cnn_bilstm.png"
    )


    plot_error_highlight(real_aligned, y8_aligned, model_name="YOLO v8", save_path="error_highlight_yolov8.png")
    plot_error_highlight(real_aligned, cnn_bilstm_pred, model_name="CNN-BiLSTM", save_path="error_highlight_cnn_bilstm.png")

    print("Saved figures: baseline_forecast_grid.png, yolov8_vs_cnn_bilstm.png, error_highlight_*.png")


if __name__ == "__main__":
    main()