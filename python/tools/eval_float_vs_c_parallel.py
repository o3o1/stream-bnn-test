#!/usr/bin/env python3
import argparse
import csv
import math
import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from python.data.pre_iir_minimal import FILTER_WARMUP, LABEL_MAP, TARGET_SR  # noqa: E402
from python.export.gen_model import clamp_int16, load_model, shift_round  # noqa: E402


RAW_WINDOW_SAMPLES = 4096
RAW_HOP_SAMPLES = 2048
GATE_KEEP_NUM = 3
GATE_KEEP_DEN = 4
GATE_EMA_SHIFT = 4
INT16_MAX = 32767.0
DECISION_SEGMENT_HOPS = 20
DECISION_SEGMENT_SAMPLES = RAW_HOP_SAMPLES * DECISION_SEGMENT_HOPS


@dataclass
class FileResult:
    path: Path
    label: int
    float_decisions: dict[int, int]
    float_windows: list[tuple[int, np.ndarray]]
    c_decisions: dict[int, int]
    c_logits: dict[int, np.ndarray]


def resample_to_int16(path: Path) -> np.ndarray:
    sr, samples = wavfile.read(path)
    samples = samples.astype(np.float32, copy=False)
    if sr != TARGET_SR:
        gcd = math.gcd(sr, TARGET_SR)
        samples = resample_poly(samples, TARGET_SR // gcd, sr // gcd)
    return np.asarray(np.round(samples), dtype=np.int16)


def collect_float_windows(samples: np.ndarray) -> tuple[dict[int, int], list[tuple[int, np.ndarray]]]:
    prev_raw = 0
    prev_hp_state = 0
    cur_half_abs_sum = 0
    prev_half_abs_sum = 0
    gate_ema = 0
    hop_count = 0
    half_windows_ready = 0
    hp_ring: deque[int] = deque(maxlen=RAW_WINDOW_SAMPLES)
    decisions: dict[int, int] = {}
    windows: list[tuple[int, np.ndarray]] = []

    for idx, sample in enumerate(samples.tolist()):
        hp_state = int(sample) - prev_raw + shift_round(prev_hp_state * 31, 5)
        hp = clamp_int16(hp_state)
        prev_raw = int(sample)
        prev_hp_state = int(hp_state)

        if idx < FILTER_WARMUP:
            continue

        hp_ring.append(hp)

        cur_half_abs_sum += 32767 if hp == -32768 else abs(hp)
        hop_count += 1
        if hop_count != RAW_HOP_SAMPLES:
            continue

        if half_windows_ready > 0:
            mav = (prev_half_abs_sum + cur_half_abs_sum + RAW_WINDOW_SAMPLES // 2) // RAW_WINDOW_SAMPLES
            if half_windows_ready == 1:
                keep = 1
                gate_ema = mav
            else:
                keep = int(mav * GATE_KEEP_DEN >= gate_ema * GATE_KEEP_NUM)
                gate_ema += shift_round(int(mav) - int(gate_ema), GATE_EMA_SHIFT)
            decisions[idx] = keep
            if keep and len(hp_ring) == RAW_WINDOW_SAMPLES:
                window = np.asarray(hp_ring, dtype=np.float32) / INT16_MAX
                windows.append((idx, window))

        prev_half_abs_sum = cur_half_abs_sum
        cur_half_abs_sum = 0
        hop_count = 0
        half_windows_ready += 1

    return decisions, windows


def parse_c_csv(stdout: str) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    decisions: dict[int, int] = {}
    logits: dict[int, np.ndarray] = {}
    reader = csv.DictReader(stdout.splitlines())
    for row in reader:
        sample_idx = int(row["sample_idx"])
        kept = int(row["kept"])
        decisions[sample_idx] = kept
        if int(row["pred"]) >= 0:
            logits[sample_idx] = np.array([float(row["logit0"]), float(row["logit1"])], dtype=np.float32)
    return decisions, logits


def parse_c_segment_csv(stdout: str) -> list[tuple[int, int, np.ndarray]]:
    segments: list[tuple[int, int, np.ndarray]] = []
    reader = csv.DictReader(stdout.splitlines())
    for row in reader:
        sample_idx = int(row["sample_idx"])
        valid_windows = int(row["valid_windows"])
        pred = int(row["pred"])
        logits = np.array([float(row["logit0"]), float(row["logit1"])], dtype=np.float32)
        segments.append((sample_idx, valid_windows if pred >= 0 else 0, logits))
    return segments


def run_c_on_samples(samples: np.ndarray, bnn_path: Path, temp_dir: Path) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".bin", delete=False) as fp:
        temp_path = Path(fp.name)
        fp.write(samples.astype("<i2", copy=False).tobytes())

    try:
        proc = subprocess.run(
            [str(bnn_path), "--input-bin", str(temp_path)],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    return parse_c_csv(proc.stdout)


def run_c_segment_on_samples(samples: np.ndarray, bnn_path: Path, temp_dir: Path) -> list[tuple[int, int, np.ndarray]]:
    with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".bin", delete=False) as fp:
        temp_path = Path(fp.name)
        fp.write(samples.astype("<i2", copy=False).tobytes())

    try:
        proc = subprocess.run(
            [str(bnn_path), "--segment-bin", str(temp_path)],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    return parse_c_segment_csv(proc.stdout)


def process_file(path: Path, label: int, bnn_path: Path, temp_dir: Path) -> FileResult:
    samples = resample_to_int16(path)
    float_decisions, float_windows = collect_float_windows(samples)
    c_decisions, c_logits = run_c_on_samples(samples, bnn_path, temp_dir)
    return FileResult(
        path=path,
        label=label,
        float_decisions=float_decisions,
        float_windows=float_windows,
        c_decisions=c_decisions,
        c_logits=c_logits,
    )


def aggregate_segments_from_window_logits(
    decisions: dict[int, int],
    logits: dict[int, np.ndarray],
) -> list[tuple[int, int, np.ndarray]]:
    segments: list[tuple[int, int, np.ndarray]] = []
    seg_start = FILTER_WARMUP
    seg_end = FILTER_WARMUP + DECISION_SEGMENT_SAMPLES - 1
    seg_logits = np.zeros(2, dtype=np.float64)
    valid_windows = 0

    for sample_idx in sorted(decisions):
        while sample_idx > seg_end:
            segments.append((seg_end, valid_windows, seg_logits.astype(np.float32)))
            seg_start += DECISION_SEGMENT_SAMPLES
            seg_end += DECISION_SEGMENT_SAMPLES
            seg_logits[:] = 0
            valid_windows = 0

        if decisions[sample_idx] == 1 and sample_idx in logits:
            seg_logits += logits[sample_idx]
            valid_windows += 1

    segments.append((seg_end, valid_windows, seg_logits.astype(np.float32)))
    return segments


def batched_float_logits(
    model: torch.nn.Module,
    windows: list[np.ndarray],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if not windows:
        return np.zeros((0, 2), dtype=np.float32)

    xs = torch.from_numpy(np.stack(windows)).to(device)
    logits_out: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, xs.size(0), batch_size):
            logits = model(xs[start : start + batch_size])
            logits_out.append(logits.cpu().numpy())
    return np.concatenate(logits_out, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="并行比较浮点 Python 模型和 C 定点实现")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/deploy_streaming_segment.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/test"))
    parser.add_argument("--bnn", type=Path, default=Path("build/bnn"))
    parser.add_argument("--decision-mode", choices=["window", "segment"], default="segment")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit-per-class", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint).to(device).eval()

    files: list[tuple[Path, int]] = []
    for class_name, label in LABEL_MAP.items():
        wavs = sorted((args.data_root / class_name).glob("*.wav"))
        if args.limit_per_class > 0:
            wavs = wavs[: args.limit_per_class]
        files.extend((wav, label) for wav in wavs)

    if not files:
        raise RuntimeError(f"no test wav files found under {args.data_root}")

    results: list[FileResult] = []
    with tempfile.TemporaryDirectory(prefix="bnn_eval_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(process_file, path, label, args.bnn, temp_dir)
                for path, label in files
            ]
            for future in as_completed(futures):
                results.append(future.result())

    results.sort(key=lambda item: item.path.as_posix())

    all_windows: list[np.ndarray] = []
    window_refs: list[tuple[int, int]] = []
    for file_idx, result in enumerate(results):
        for sample_idx, window in result.float_windows:
            all_windows.append(window)
            window_refs.append((file_idx, sample_idx))

    all_float_logits = batched_float_logits(model, all_windows, device, args.batch_size)
    float_logits_by_file: list[dict[int, np.ndarray]] = [dict() for _ in results]
    for i, (file_idx, sample_idx) in enumerate(window_refs):
        float_logits_by_file[file_idx][sample_idx] = all_float_logits[i]

    files_evaluated = 0
    float_file_correct = 0
    c_file_correct = 0
    file_pred_agree = 0
    windows_compared = 0
    window_pred_agree = 0
    gate_mismatch = 0
    logit_abs_sum = np.zeros(2, dtype=np.float64)
    logit_abs_max = np.zeros(2, dtype=np.float64)
    margin_abs_sum = 0.0
    margin_abs_max = 0.0
    worst_files: list[tuple[float, str, int, int, int, int]] = []

    for file_idx, result in enumerate(results):
        float_logits = float_logits_by_file[file_idx]
        if args.decision_mode == "segment":
            c_segments = run_c_segment_on_samples(resample_to_int16(result.path), args.bnn, Path(tempfile.gettempdir()))
            float_segments = aggregate_segments_from_window_logits(result.float_decisions, float_logits)

            file_float_sum = np.zeros(2, dtype=np.float64)
            file_c_sum = np.zeros(2, dtype=np.float64)
            seg_count = min(len(float_segments), len(c_segments))
            for seg_idx in range(seg_count):
                _, float_valid, float_logit = float_segments[seg_idx]
                _, c_valid, c_logit = c_segments[seg_idx]
                if float_valid != c_valid:
                    gate_mismatch += 1
                    continue
                if float_valid == 0:
                    continue
                diff = np.abs(float_logit - c_logit)
                logit_abs_sum += diff
                logit_abs_max = np.maximum(logit_abs_max, diff)
                margin_diff = abs(float(float_logit[1] - float_logit[0]) - float(c_logit[1] - c_logit[0]))
                margin_abs_sum += margin_diff
                margin_abs_max = max(margin_abs_max, margin_diff)
                windows_compared += 1
                window_pred_agree += int(int(np.argmax(float_logit)) == int(np.argmax(c_logit)))
                file_float_sum += float_logit
                file_c_sum += c_logit

            if np.any(file_float_sum) or np.any(file_c_sum):
                float_pred = int(np.argmax(file_float_sum))
                c_pred = int(np.argmax(file_c_sum))
                files_evaluated += 1
                float_file_correct += int(float_pred == result.label)
                c_file_correct += int(c_pred == result.label)
                file_pred_agree += int(float_pred == c_pred)
            continue

        float_sum = np.zeros(2, dtype=np.float64)
        c_sum = np.zeros(2, dtype=np.float64)
        file_errors: list[float] = []
        file_kept = 0

        for sample_idx in sorted(set(result.float_decisions) | set(result.c_decisions)):
            float_keep = result.float_decisions.get(sample_idx)
            c_keep = result.c_decisions.get(sample_idx)
            if float_keep != c_keep:
                gate_mismatch += 1
                continue
            if float_keep != 1:
                continue

            float_logit = float_logits[sample_idx]
            c_logit = result.c_logits[sample_idx]
            diff = np.abs(float_logit - c_logit)
            logit_abs_sum += diff
            logit_abs_max = np.maximum(logit_abs_max, diff)
            margin_diff = abs(
                float(float_logit[1] - float_logit[0]) - float(c_logit[1] - c_logit[0])
            )
            margin_abs_sum += margin_diff
            margin_abs_max = max(margin_abs_max, margin_diff)

            float_sum += float_logit
            c_sum += c_logit
            file_errors.append(float(diff.mean()))
            file_kept += 1
            windows_compared += 1
            window_pred_agree += int(int(np.argmax(float_logit)) == int(np.argmax(c_logit)))

        if file_kept == 0:
            continue

        float_pred = int(np.argmax(float_sum))
        c_pred = int(np.argmax(c_sum))
        files_evaluated += 1
        float_file_correct += int(float_pred == result.label)
        c_file_correct += int(c_pred == result.label)
        file_pred_agree += int(float_pred == c_pred)
        worst_files.append(
            (
                float(np.mean(file_errors)) if file_errors else 0.0,
                result.path.as_posix(),
                result.label,
                float_pred,
                c_pred,
                file_kept,
            )
        )

    worst_files.sort(reverse=True)

    unit_name = "segments" if args.decision_mode == "segment" else "windows"

    print(f"files_total: {len(results)}")
    print(f"files_evaluated: {files_evaluated}")
    print(f"{unit_name}_compared: {windows_compared}")
    print(f"gate_mismatch: {gate_mismatch}")
    if windows_compared > 0:
        print(f"{unit_name[:-1]}_pred_agreement: {window_pred_agree / windows_compared:.6f}")
        print(f"logit_mae: {(logit_abs_sum / windows_compared).tolist()}")
        print(f"logit_max_abs: {logit_abs_max.tolist()}")
        print(f"margin_mae: {margin_abs_sum / windows_compared:.6f}")
        print(f"margin_max_abs: {margin_abs_max:.6f}")
    if files_evaluated > 0:
        print(f"file_pred_agreement: {file_pred_agree / files_evaluated:.6f}")
        print(f"float_file_acc: {float_file_correct / files_evaluated:.6f}")
        print(f"c_file_acc: {c_file_correct / files_evaluated:.6f}")

    print("worst_files:")
    for row in worst_files[:10]:
        print(row)


if __name__ == "__main__":
    main()
