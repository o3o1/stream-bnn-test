import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import wavfile
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from python.data.pre_iir_minimal import FILTER_WARMUP, LABEL_MAP, TARGET_SR
from python.train.main_bnn_minimal import ExpertBNN, clip_weights_, set_seed


SEGMENT_SIZE = 4096
HOP_SIZE = 2048
INT16_MAX = 32767.0
GATE_KEEP_RATIO = 0.75
GATE_EMA_ALPHA = 0.0625


@dataclass
class EvalResult:
    loss: float
    file_acc: float
    window_acc: float


def shift_round(x: int, shift: int) -> int:
    if shift == 0:
        return int(x)
    if x >= 0:
        return int((x + (1 << (shift - 1))) >> shift)
    return int((x - (1 << (shift - 1))) >> shift)


def clamp_int16(x: int) -> int:
    return max(-32768, min(32767, int(x)))


def abs_int16(x: int) -> int:
    if int(x) == -32768:
        return 32767
    return abs(int(x))


def resample_to_int16(path: Path) -> np.ndarray:
    sr, samples = wavfile.read(path)
    samples = samples.astype(np.float32, copy=False)
    if sr != TARGET_SR:
        gcd = math.gcd(sr, TARGET_SR)
        samples = resample_poly(samples, TARGET_SR // gcd, sr // gcd)
    return np.asarray(np.round(samples), dtype=np.int16)


def integer_highpass(samples: np.ndarray) -> np.ndarray:
    out = np.empty_like(samples, dtype=np.int16)
    prev_raw = 0
    prev_hp_state = 0
    for i, sample in enumerate(samples.tolist()):
        hp_state = int(sample) - prev_raw + shift_round(prev_hp_state * 31, 5)
        hp = clamp_int16(hp_state)
        out[i] = hp
        prev_raw = int(sample)
        prev_hp_state = int(hp_state)
    return out


def collect_kept_starts(hp_after_warmup: np.ndarray) -> np.ndarray:
    starts: list[int] = []
    ema: float | None = None
    for start in range(0, len(hp_after_warmup) - SEGMENT_SIZE + 1, HOP_SIZE):
        window = hp_after_warmup[start : start + SEGMENT_SIZE]
        mav = float(np.mean(np.abs(window.astype(np.float32))))
        threshold = -math.inf if ema is None else ema * GATE_KEEP_RATIO
        if mav >= threshold:
            starts.append(start)
        ema = mav if ema is None else ema + GATE_EMA_ALPHA * (mav - ema)
    return np.asarray(starts, dtype=np.int32)


class StreamingWindowDataset:
    def __init__(self, input_root: Path, split: str) -> None:
        self.file_arrays: list[np.ndarray] = []
        self.window_starts: list[np.ndarray] = []
        self.file_labels: list[int] = []
        self.files: list[str] = []

        total_windows = 0

        for class_name, label_idx in LABEL_MAP.items():
            wavs = sorted((input_root / split / class_name).glob("*.wav"))
            for wav_path in wavs:
                raw = resample_to_int16(wav_path)
                if len(raw) <= FILTER_WARMUP:
                    continue

                hp = integer_highpass(raw)
                hp = hp[FILTER_WARMUP:]
                if len(hp) < SEGMENT_SIZE:
                    continue

                starts = collect_kept_starts(hp)
                if len(starts) == 0:
                    continue

                array = np.clip(hp.astype(np.float32) / INT16_MAX, -1.0, 1.0)
                self.file_arrays.append(array)
                self.window_starts.append(starts)
                self.file_labels.append(label_idx)
                self.files.append(str(wav_path.relative_to(input_root)))
                total_windows += len(starts)

        self.num_files = len(self.file_labels)
        self.num_windows = total_windows
        self.num_classes = len(LABEL_MAP)

    def sample_windows(self, file_id: int, count: int, rng: np.random.Generator) -> np.ndarray:
        starts = self.window_starts[file_id]
        if len(starts) >= count:
            choice = rng.choice(len(starts), size=count, replace=False)
        else:
            choice = rng.choice(len(starts), size=count, replace=True)
        return np.stack([self.file_arrays[file_id][starts[i] : starts[i] + SEGMENT_SIZE] for i in choice])

    def all_windows(self, file_id: int) -> np.ndarray:
        starts = self.window_starts[file_id]
        return np.stack([self.file_arrays[file_id][start : start + SEGMENT_SIZE] for start in starts])


def train_epoch(
    model: nn.Module,
    dataset: StreamingWindowDataset,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    files_per_batch: int,
    windows_per_file: int,
    weight_clip: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    file_order = rng.permutation(dataset.num_files)

    for start in range(0, dataset.num_files, files_per_batch):
        batch_files = file_order[start : start + files_per_batch]
        batch_x: list[np.ndarray] = []
        batch_y: list[int] = []
        for file_id in batch_files.tolist():
            batch_x.append(dataset.sample_windows(file_id, windows_per_file, rng))
            batch_y.extend([dataset.file_labels[file_id]] * windows_per_file)

        x = torch.from_numpy(np.concatenate(batch_x, axis=0)).to(device)
        y = torch.tensor(batch_y, dtype=torch.long, device=device)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        clip_weights_(model, weight_clip)

        total_loss += loss.item() * y.size(0)
        total += y.size(0)
        correct += (logits.argmax(1) == y).sum().item()

    return total_loss / total, correct / total


def eval_epoch(
    model: nn.Module,
    dataset: StreamingWindowDataset,
    loss_fn: nn.Module,
    device: torch.device,
    batch_size: int,
) -> EvalResult:
    model.eval()
    total_loss = 0.0
    total_windows = 0
    correct_windows = 0
    correct_files = 0

    with torch.no_grad():
        for file_id in range(dataset.num_files):
            windows = dataset.all_windows(file_id)
            logits_sum = torch.zeros(dataset.num_classes, device=device)

            for start in range(0, len(windows), batch_size):
                x = torch.from_numpy(windows[start : start + batch_size]).to(device)
                y = torch.full((x.size(0),), dataset.file_labels[file_id], dtype=torch.long, device=device)
                logits = model(x)
                loss = loss_fn(logits, y)

                total_loss += loss.item() * y.size(0)
                total_windows += y.size(0)
                correct_windows += (logits.argmax(1) == y).sum().item()
                logits_sum += logits.sum(dim=0)

            pred = int(torch.argmax(logits_sum).item())
            correct_files += int(pred == dataset.file_labels[file_id])

    return EvalResult(
        loss=total_loss / total_windows,
        file_acc=correct_files / dataset.num_files,
        window_acc=correct_windows / total_windows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="部署一致前端的流式 BNN 训练脚本")
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--files-per-batch", type=int, default=16)
    parser.add_argument("--windows-per-file", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--bn-momentum", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--weight-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, default=Path("checkpoints/deploy_streaming_segment.pt"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/bnn-streaming-aligned.pt"))
    args = parser.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("building streaming-aligned datasets...")
    train_set = StreamingWindowDataset(args.input_root, "train")
    val_set = StreamingWindowDataset(args.input_root, "val")
    test_set = StreamingWindowDataset(args.input_root, "test")
    print(
        f"train files={train_set.num_files} windows={train_set.num_windows} | "
        f"val files={val_set.num_files} windows={val_set.num_windows} | "
        f"test files={test_set.num_files} windows={test_set.num_windows}"
    )

    model = ExpertBNN(num_classes=train_set.num_classes, dropout=args.dropout, bn_momentum=args.bn_momentum)
    if args.init_checkpoint.exists():
        state = torch.load(args.init_checkpoint, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=True)
        print(f"loaded init checkpoint: {args.init_checkpoint}")
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(
            model,
            train_set,
            optimizer,
            loss_fn,
            device,
            args.files_per_batch,
            args.windows_per_file,
            args.weight_clip,
            rng,
        )
        val_result = eval_epoch(model, val_set, loss_fn, device, args.batch_size)
        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_result.loss:.4f} file {val_result.file_acc:.4f} window {val_result.window_acc:.4f}"
        )
        if val_result.file_acc >= best_val:
            best_val = val_result.file_acc
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.output)

    best_state = torch.load(args.output, map_location=device)
    if isinstance(best_state, dict) and "model" in best_state:
        best_state = best_state["model"]
    model.load_state_dict(best_state, strict=True)
    test_result = eval_epoch(model, test_set, loss_fn, device, args.batch_size)
    print(
        f"best checkpoint: {args.output}\n"
        f"test loss {test_result.loss:.4f} file {test_result.file_acc:.4f} window {test_result.window_acc:.4f}"
    )


if __name__ == "__main__":
    main()
