#!/usr/bin/env python3
import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from python.data.pre_iir_minimal import (  # noqa: E402
    FILTER_WARMUP,
    IIR_A,
    IIR_B,
    INT16_MAX,
    LABEL_MAP,
    TARGET_SR,
)
from python.train.main_bnn_minimal import ExpertBNN  # noqa: E402
from python.train.main_bnn_streaming import StreamingWindowDataset  # noqa: E402


NUM_CLASSES = 2
RAW_WINDOW_SAMPLES = 4096
RAW_HOP_SAMPLES = 2048
NORM_WINDOW_SAMPLES = 128
NORM_OUTPUT_SCALE = 128

L1_OUT_CH = 32
L1_KERNEL_SIZE = 17
L2_IN_CH = 32
L2_OUT_CH = 64
L2_KERNEL_SIZE = 9
L2_TIME_WORDS = 9
L3_IN_CH = 64
L3_IN_WORDS = 2
L3_OUT_CH = 128
L3_OUT_WORDS = 4
L3_KERNEL_SIZE = 5
L3_TIME_WORDS = 10
L3_WINDOW_TICKS = 128
L3_HOP_TICKS = 64
GAP_CHANNELS = L3_OUT_CH
FC_INPUT_DIM = 128
FC_HIDDEN_DIM = 64
DECISION_SEGMENT_HOPS = 20
DECISION_SEGMENT_SAMPLES = RAW_HOP_SAMPLES * DECISION_SEGMENT_HOPS

GATE_KEEP_NUM = 3
GATE_KEEP_DEN = 4
GATE_EMA_SHIFT = 4


def lcg_samples(count: int, seed: int) -> list[int]:
    out = []
    state = seed & 0xFFFFFFFF
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        value = (state >> 16) & 0xFFFF
        if value & 0x8000:
            value -= 0x10000
        out.append(value)
    return out


def choose_multiplier_shift(ratio: float, max_shift: int = 24) -> tuple[int, int]:
    if ratio == 0.0:
        return 0, 0
    for shift in range(max_shift, -1, -1):
        mult = int(round(ratio * (1 << shift)))
        if mult != 0 and -(1 << 31) < mult < (1 << 31):
            return mult, shift
    raise RuntimeError(f"failed to quantize ratio: {ratio}")


def clamp_int16(x: int) -> int:
    return max(-32768, min(32767, int(x)))


def clamp_int8(x: int) -> int:
    return max(-128, min(127, int(x)))


def abs_int16(x: int) -> int:
    if int(x) == -32768:
        return 32767
    return abs(int(x))


def shift_round(x: int, shift: int) -> int:
    if shift == 0:
        return int(x)
    if x >= 0:
        return int((x + (1 << (shift - 1))) >> shift)
    return int((x - (1 << (shift - 1))) >> shift)


def mul_shift_round(x: int, mult: int, shift: int) -> int:
    return shift_round(x * mult, shift)


def avg_div2_round(a: int, b: int) -> int:
    return shift_round(a + b, 1)


def trunc_div(num: int, den: int) -> int:
    if den <= 0:
        raise ValueError("denominator must be positive")
    if num >= 0:
        return num // den
    return -((-num) // den)


def pack_bits_time_major(bits: np.ndarray) -> list[int]:
    words = [0] * math.ceil(bits.size / 32)
    flat = bits.reshape(-1)
    for i, bit in enumerate(flat):
        if bit > 0:
            words[i >> 5] |= 1 << (i & 31)
    return words


def pack_l3_filter(bits: np.ndarray) -> list[int]:
    words: list[int] = []
    for t in range(bits.shape[0]):
        lo = 0
        hi = 0
        for c in range(32):
            if bits[t, c] > 0:
                lo |= 1 << c
            if bits[t, c + 32] > 0:
                hi |= 1 << c
        words.extend([lo, hi])
    return words


def write_c_array(f: Any, ctype: str, name: str, values: list[int], columns: int = 8, hex_fmt: bool = False) -> None:
    f.write(f"const {ctype} {name}[{len(values)}] = {{\n")
    for i, value in enumerate(values):
        if i % columns == 0:
            f.write("    ")
        if hex_fmt:
            f.write(f"0x{value & 0xFFFFFFFF:08X}u")
        else:
            f.write(str(int(value)))
        if i != len(values) - 1:
            f.write(", ")
        if (i + 1) % columns == 0:
            f.write("\n")
    if len(values) % columns != 0:
        f.write("\n")
    f.write("};\n\n")


def write_c_scalar(f: Any, ctype: str, name: str, value: int) -> None:
    f.write(f"const {ctype} {name} = {int(value)};\n\n")


def load_model(checkpoint_path: Path) -> ExpertBNN:
    model = ExpertBNN(num_classes=NUM_CLASSES, dropout=0.1, bn_momentum=0.01)
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    return model


def collect_calibration(model: ExpertBNN, dataset_path: Path, max_windows: int) -> dict[str, float]:
    data = np.load(dataset_path)
    x = torch.from_numpy(data["x"][:max_windows]).float().unsqueeze(1)
    return collect_calibration_from_tensor(model, x)


def collect_streaming_calibration(model: ExpertBNN, input_root: Path, max_windows: int) -> dict[str, float]:
    dataset = StreamingWindowDataset(input_root, "train")
    windows: list[np.ndarray] = []
    for file_id in range(dataset.num_files):
        file_windows = dataset.all_windows(file_id)
        remaining = max_windows - len(windows)
        if remaining <= 0:
            break
        take = min(len(file_windows), remaining)
        windows.extend(file_windows[:take])
    if not windows:
        raise RuntimeError(f"no calibration windows built from {input_root}")
    x = torch.from_numpy(np.stack(windows)).float().unsqueeze(1)
    return collect_calibration_from_tensor(model, x)


def collect_calibration_from_tensor(model: ExpertBNN, x: torch.Tensor) -> dict[str, float]:

    with torch.no_grad():
        norm = model.normalize_input(x)
        l1 = model.l1(norm)
        l2 = model.l2(l1)
        l2_bin = torch.where(l2 >= 0, torch.ones_like(l2), -torch.ones_like(l2))
        l3 = model.l3_conv(l2_bin)
        l3 = model.l3_bn(l3)
        l3 = F.hardtanh(l3)
        l3_bin = torch.where(l3 >= 0, torch.ones_like(l3), -torch.ones_like(l3))
        gap = model.l3_pool(l3_bin).view(x.size(0), -1)
        fc1 = model.fc[0](gap)
        fc1_relu = F.relu(fc1)
        logits = model.fc[3](fc1_relu)

    l1_vals = l1.detach().cpu().numpy().reshape(-1)
    fc1_vals = fc1_relu.detach().cpu().numpy().reshape(-1)
    logit_vals = np.abs(logits.detach().cpu().numpy().reshape(-1))

    l1_target = float(np.percentile(l1_vals, 99.5))
    fc1_target = float(np.percentile(fc1_vals, 99.5))
    logit_target = float(np.percentile(logit_vals, 99.5))

    return {
        "l1_target": max(l1_target, 1e-6),
        "fc1_target": max(fc1_target, 1e-6),
        "logit_target": max(logit_target, 1e-6),
    }


def export_params(model: ExpertBNN, calib: dict[str, float]) -> dict[str, Any]:
    state = model.state_dict()
    params: dict[str, Any] = {}

    l1_w = state["l1.0.weight"].cpu().numpy().squeeze(1)
    bn1_w = state["l1.1.weight"].cpu().numpy()
    bn1_b = state["l1.1.bias"].cpu().numpy()
    bn1_mean = state["l1.1.running_mean"].cpu().numpy()
    bn1_var = state["l1.1.running_var"].cpu().numpy()
    bn1_eps = model.l1[1].eps

    l1_scale = bn1_w / np.sqrt(bn1_var + bn1_eps)
    l1_w_fused = l1_w * l1_scale[:, None]
    l1_b_fused = (-bn1_mean * l1_scale) + bn1_b
    l1_w_fused = np.flip(l1_w_fused, axis=1).copy()

    l1_weight_scale = 127.0 / max(np.max(np.abs(l1_w_fused)), 1e-6)
    l1_weights_q = np.clip(np.round(l1_w_fused * l1_weight_scale), -127, 127).astype(np.int8)
    l1_act_scale = 127.0 / calib["l1_target"]
    l1_mult, l1_shift = choose_multiplier_shift(l1_act_scale / (NORM_OUTPUT_SCALE * l1_weight_scale))
    l1_bias_q = np.round(l1_b_fused * l1_act_scale).astype(np.int32)

    params["L1_WEIGHTS"] = l1_weights_q.reshape(-1).tolist()
    params["L1_BIAS"] = l1_bias_q.tolist()
    params["L1_OUT_MULT"] = l1_mult
    params["L1_OUT_SHIFT"] = l1_shift

    l2_w = state["l2.0.weight"].cpu().numpy()
    l2_bn_w = state["l2.1.weight"].cpu().numpy()
    l2_bn_b = state["l2.1.bias"].cpu().numpy()
    l2_bn_mean = state["l2.1.running_mean"].cpu().numpy()
    l2_bn_var = state["l2.1.running_var"].cpu().numpy()
    l2_eps = model.l2[1].eps
    l2_scale = float(np.mean(np.abs(l2_w)))
    l2_sign = np.where(l2_w >= 0, 1, -1).astype(np.int8)
    l2_sign = np.flip(np.transpose(l2_sign, (0, 2, 1)), axis=1).copy()

    l2_a = l2_bn_w / np.sqrt(l2_bn_var + l2_eps)
    l2_b = l2_bn_b - l2_bn_mean * l2_a
    l2_out_scale = 127.0
    l2_shift = 20
    l2_mult = np.round(l2_a * l2_scale * l2_out_scale / l1_act_scale * (1 << l2_shift)).astype(np.int32)
    l2_bias_q = np.round(l2_b * l2_out_scale).astype(np.int32)

    l2_packed: list[int] = []
    for oc in range(L2_OUT_CH):
        l2_packed.extend(pack_bits_time_major(l2_sign[oc]))

    params["L2_WEIGHTS_PACKED"] = l2_packed
    params["L2_MULT"] = l2_mult.tolist()
    params["L2_BIAS"] = l2_bias_q.tolist()
    params["L2_OUT_SHIFT"] = l2_shift

    l3_w = state["l3_conv.weight"].cpu().numpy()
    l3_bn_w = state["l3_bn.weight"].cpu().numpy()
    l3_bn_b = state["l3_bn.bias"].cpu().numpy()
    l3_bn_mean = state["l3_bn.running_mean"].cpu().numpy()
    l3_bn_var = state["l3_bn.running_var"].cpu().numpy()
    l3_eps = model.l3_bn.eps
    l3_scale = float(np.mean(np.abs(l3_w)))
    l3_sign = np.where(l3_w >= 0, 1, -1).astype(np.int8)
    l3_sign = np.flip(np.transpose(l3_sign, (0, 2, 1)), axis=1).copy()

    l3_a = l3_bn_w / np.sqrt(l3_bn_var + l3_eps)
    l3_b = l3_bn_b - l3_bn_mean * l3_a
    l3_packed: list[int] = []
    l3_thr: list[int] = []
    for oc in range(L3_OUT_CH):
        coeff = float(l3_a[oc] * l3_scale)
        bias = float(l3_b[oc])
        sign_bits = l3_sign[oc].copy()
        if coeff < 0.0:
            coeff = -coeff
            sign_bits = -sign_bits
        bound = -bias / coeff if coeff != 0.0 else (1e9 if bias < 0.0 else -1e9)
        thr = int(math.ceil(bound) - 1)
        l3_packed.extend(pack_l3_filter(sign_bits))
        l3_thr.append(thr)

    params["L3_WEIGHTS_PACKED"] = l3_packed
    params["L3_THRESHOLDS"] = l3_thr

    fc1_w = state["fc.0.weight"].cpu().numpy()
    fc1_b = state["fc.0.bias"].cpu().numpy()
    fc1_weight_scale = 127.0 / max(np.max(np.abs(fc1_w)), 1e-6)
    fc1_weights_q = np.clip(np.round(fc1_w * fc1_weight_scale), -127, 127).astype(np.int8)
    fc1_act_scale = 127.0 / calib["fc1_target"]
    fc1_mult, fc1_shift = choose_multiplier_shift(fc1_act_scale / (128.0 * fc1_weight_scale))
    fc1_bias_q = np.round(fc1_b * fc1_act_scale).astype(np.int32)

    params["FC1_WEIGHTS"] = fc1_weights_q.reshape(-1).tolist()
    params["FC1_BIAS"] = fc1_bias_q.tolist()
    params["FC1_OUT_MULT"] = fc1_mult
    params["FC1_OUT_SHIFT"] = fc1_shift

    fc2_w = state["fc.3.weight"].cpu().numpy()
    fc2_b = state["fc.3.bias"].cpu().numpy()
    fc2_weight_scale = 127.0 / max(np.max(np.abs(fc2_w)), 1e-6)
    fc2_weights_q = np.clip(np.round(fc2_w * fc2_weight_scale), -127, 127).astype(np.int8)
    fc2_logit_scale = 256.0 / calib["logit_target"]
    fc2_mult, fc2_shift = choose_multiplier_shift(fc2_logit_scale / (fc1_act_scale * fc2_weight_scale))
    fc2_bias_q = np.round(fc2_b * fc2_logit_scale).astype(np.int32)

    params["FC2_WEIGHTS"] = fc2_weights_q.reshape(-1).tolist()
    params["FC2_BIAS"] = fc2_bias_q.tolist()
    params["FC2_OUT_MULT"] = fc2_mult
    params["FC2_OUT_SHIFT"] = fc2_shift

    params["meta"] = {
        "norm_output_scale": NORM_OUTPUT_SCALE,
        "l1_weight_scale": l1_weight_scale,
        "l1_act_scale": l1_act_scale,
        "l2_binary_scale": l2_scale,
        "l2_out_scale": l2_out_scale,
        "l3_binary_scale": l3_scale,
        "fc1_weight_scale": fc1_weight_scale,
        "fc1_act_scale": fc1_act_scale,
        "fc2_weight_scale": fc2_weight_scale,
        "fc2_logit_scale": fc2_logit_scale,
        "calibration": calib,
    }
    return params


@dataclass
class RefState:
    prev_raw_sample: int = 0
    prev_hp_sample: int = 0
    warmup_seen: int = 0
    cur_half_abs_sum: int = 0
    prev_half_abs_sum: int = 0
    gate_ema: int = 0
    hop_sample_count: int = 0
    half_windows_ready: int = 0
    decision_ready: int = 0
    last_window_kept: int = 0
    norm_buf: np.ndarray | None = None
    norm_sum: int = 0
    norm_abs_sum: int = 0
    norm_head: int = 0
    norm_count: int = 0
    l1_buf: np.ndarray | None = None
    l1_pool_temp: np.ndarray | None = None
    l1_head: int = L1_KERNEL_SIZE - 1
    l1_out_count: int = 0
    l2_buf: np.ndarray | None = None
    l2_pool_temp: np.ndarray | None = None
    l2_head: int = L2_KERNEL_SIZE - 1
    l2_out_count: int = 0
    l3_buf: np.ndarray | None = None
    l3_head: int = L3_KERNEL_SIZE - 1
    gap_hist: np.ndarray | None = None
    gap_acc: np.ndarray | None = None
    gap_head: int = 0
    l3_outputs_seen: int = 0
    sample_count: int = 0


class QuantRefModel:
    def __init__(self, params: dict[str, Any]) -> None:
        self.p = params

    def new_state(self) -> RefState:
        return RefState(
            norm_buf=np.zeros(NORM_WINDOW_SAMPLES, dtype=np.int16),
            l1_buf=np.zeros(L1_KERNEL_SIZE, dtype=np.int16),
            l1_pool_temp=np.zeros(L1_OUT_CH, dtype=np.int16),
            l2_buf=np.zeros((L2_KERNEL_SIZE, L2_IN_CH), dtype=np.int16),
            l2_pool_temp=np.zeros(L2_OUT_CH, dtype=np.int16),
            l3_buf=np.zeros((L3_KERNEL_SIZE, L3_IN_WORDS), dtype=np.uint32),
            gap_hist=np.zeros((L3_WINDOW_TICKS, L3_OUT_WORDS), dtype=np.uint32),
            gap_acc=np.zeros(GAP_CHANNELS, dtype=np.int16),
        )

    def _get_bit(self, words: np.ndarray | list[int], index: int) -> int:
        return int((int(words[index >> 5]) >> (index & 31)) & 1)

    def _set_bit(self, words: list[int], index: int) -> None:
        words[index >> 5] |= 1 << (index & 31)

    def process_sample(self, st: RefState, sample: int) -> tuple[bool, bool, list[int]]:
        st.decision_ready = 0
        logits = [0, 0]

        diff = int(sample) - int(st.prev_raw_sample)
        hp_state = diff + shift_round(st.prev_hp_sample * 31, 5)
        hp = clamp_int16(hp_state)
        st.prev_raw_sample = int(sample)
        st.prev_hp_sample = int(hp_state)

        if st.warmup_seen < FILTER_WARMUP:
            st.warmup_seen += 1
            return False, False, logits

        st.cur_half_abs_sum += abs_int16(hp)
        st.hop_sample_count += 1
        if st.hop_sample_count == RAW_HOP_SAMPLES:
            if st.half_windows_ready > 0:
                mav = (st.prev_half_abs_sum + st.cur_half_abs_sum + RAW_WINDOW_SAMPLES // 2) // RAW_WINDOW_SAMPLES
                if st.half_windows_ready == 1:
                    st.last_window_kept = 1
                    st.gate_ema = mav
                else:
                    st.last_window_kept = int(mav * GATE_KEEP_DEN >= st.gate_ema * GATE_KEEP_NUM)
                    st.gate_ema += shift_round(int(mav) - int(st.gate_ema), GATE_EMA_SHIFT)
                st.decision_ready = 1
            st.prev_half_abs_sum = st.cur_half_abs_sum
            st.cur_half_abs_sum = 0
            st.hop_sample_count = 0
            st.half_windows_ready += 1

        old = int(st.norm_buf[st.norm_head])
        if st.norm_count < NORM_WINDOW_SAMPLES:
            old = 0
            st.norm_count += 1
        st.norm_buf[st.norm_head] = hp
        st.norm_head = (st.norm_head + 1) % NORM_WINDOW_SAMPLES
        st.norm_sum += int(hp) - old
        st.norm_abs_sum += abs_int16(hp) - abs_int16(old)
        mean = trunc_div(st.norm_sum, st.norm_count)
        mav = max(1, st.norm_abs_sum // st.norm_count)
        centered = int(hp) - mean
        num = centered * NORM_OUTPUT_SCALE
        if num >= 0:
            norm = trunc_div(num + mav // 2, mav)
        else:
            norm = trunc_div(num - mav // 2, mav)
        norm = clamp_int16(norm)

        st.l1_head = (st.l1_head + 1) % L1_KERNEL_SIZE
        st.l1_buf[st.l1_head] = norm

        if (st.sample_count & 1) == 1:
            conv_out = np.zeros(L1_OUT_CH, dtype=np.int16)
            for oc in range(L1_OUT_CH):
                acc = 0
                idx = st.l1_head
                base = oc * L1_KERNEL_SIZE
                for k in range(L1_KERNEL_SIZE):
                    acc += int(st.l1_buf[idx]) * int(self.p["L1_WEIGHTS"][base + k])
                    idx = (idx - 1) % L1_KERNEL_SIZE
                acc = mul_shift_round(acc, self.p["L1_OUT_MULT"], self.p["L1_OUT_SHIFT"])
                acc += int(self.p["L1_BIAS"][oc])
                acc = max(0, min(127, acc))
                conv_out[oc] = acc

            if (st.sample_count & 3) == 1:
                st.l1_pool_temp[:] = conv_out
            else:
                pooled = np.zeros(L1_OUT_CH, dtype=np.int16)
                for i in range(L1_OUT_CH):
                    pooled[i] = avg_div2_round(int(st.l1_pool_temp[i]), int(conv_out[i]))
                st.l1_out_count += 1

                st.l2_head = (st.l2_head + 1) % L2_KERNEL_SIZE
                st.l2_buf[st.l2_head, :] = pooled
                l1_idx = st.l1_out_count - 1
                if (l1_idx & 1) == 1:
                    conv2 = np.zeros(L2_OUT_CH, dtype=np.int16)
                    for oc in range(L2_OUT_CH):
                        acc = 0
                        bit = 0
                        idx = st.l2_head
                        for t in range(L2_KERNEL_SIZE):
                            row = st.l2_buf[idx]
                            for c in range(L2_IN_CH):
                                word = int(self.p["L2_WEIGHTS_PACKED"][oc * L2_TIME_WORDS + (bit >> 5)])
                                sign = 1 if ((word >> (bit & 31)) & 1) else -1
                                acc += sign * int(row[c])
                                bit += 1
                            idx = (idx - 1) % L2_KERNEL_SIZE
                        acc = mul_shift_round(acc, int(self.p["L2_MULT"][oc]), int(self.p["L2_OUT_SHIFT"]))
                        acc += int(self.p["L2_BIAS"][oc])
                        acc = max(-127, min(127, acc))
                        conv2[oc] = acc

                    conv2_idx = l1_idx >> 1
                    if (conv2_idx & 1) == 0:
                        st.l2_pool_temp[:] = conv2
                    else:
                        pooled2 = np.zeros(L2_OUT_CH, dtype=np.int16)
                        packed2 = [0, 0]
                        for i in range(L2_OUT_CH):
                            pooled2[i] = avg_div2_round(int(st.l2_pool_temp[i]), int(conv2[i]))
                            if pooled2[i] >= 0:
                                self._set_bit(packed2, i)
                        st.l2_out_count += 1
                        if (st.l2_out_count & 1) == 0:
                            st.l3_head = (st.l3_head + 1) % L3_KERNEL_SIZE
                            st.l3_buf[st.l3_head, 0] = np.uint32(packed2[0])
                            st.l3_buf[st.l3_head, 1] = np.uint32(packed2[1])

                            l3_out = [0, 0, 0, 0]
                            for oc in range(L3_OUT_CH):
                                acc = 0
                                idx = st.l3_head
                                woff = oc * L3_TIME_WORDS
                                for t in range(L3_KERNEL_SIZE):
                                    xnor0 = ~(int(st.l3_buf[idx, 0]) ^ int(self.p["L3_WEIGHTS_PACKED"][woff + t * 2]))
                                    xnor1 = ~(int(st.l3_buf[idx, 1]) ^ int(self.p["L3_WEIGHTS_PACKED"][woff + t * 2 + 1]))
                                    xnor0 &= 0xFFFFFFFF
                                    xnor1 &= 0xFFFFFFFF
                                    ones = xnor0.bit_count() + xnor1.bit_count()
                                    acc += (ones * 2) - L3_IN_CH
                                    idx = (idx - 1) % L3_KERNEL_SIZE
                                if acc > int(self.p["L3_THRESHOLDS"][oc]):
                                    self._set_bit(l3_out, oc)

                            have_old = st.l3_outputs_seen >= L3_WINDOW_TICKS
                            old_words = st.gap_hist[st.gap_head] if have_old else None
                            for c in range(GAP_CHANNELS):
                                delta = 1 if self._get_bit(l3_out, c) else -1
                                if have_old:
                                    delta -= 1 if self._get_bit(old_words, c) else -1
                                st.gap_acc[c] = clamp_int16(int(st.gap_acc[c]) + delta)

                            st.gap_hist[st.gap_head, :] = np.array(l3_out, dtype=np.uint32)
                            st.gap_head = (st.gap_head + 1) % L3_WINDOW_TICKS
                            st.l3_outputs_seen += 1

        has_logits = False
        if st.decision_ready and st.last_window_kept and st.l3_outputs_seen >= L3_WINDOW_TICKS:
            fc1_out = np.zeros(FC_HIDDEN_DIM, dtype=np.int16)
            for h in range(FC_HIDDEN_DIM):
                acc = 0
                base = h * FC_INPUT_DIM
                for i in range(FC_INPUT_DIM):
                    acc += int(st.gap_acc[i]) * int(self.p["FC1_WEIGHTS"][base + i])
                acc = mul_shift_round(acc, int(self.p["FC1_OUT_MULT"]), int(self.p["FC1_OUT_SHIFT"]))
                acc += int(self.p["FC1_BIAS"][h])
                acc = max(0, min(127, acc))
                fc1_out[h] = acc
            for c in range(NUM_CLASSES):
                acc = 0
                base = c * FC_HIDDEN_DIM
                for i in range(FC_HIDDEN_DIM):
                    acc += int(fc1_out[i]) * int(self.p["FC2_WEIGHTS"][base + i])
                acc = mul_shift_round(acc, int(self.p["FC2_OUT_MULT"]), int(self.p["FC2_OUT_SHIFT"]))
                acc += int(self.p["FC2_BIAS"][c])
                logits[c] = int(acc)
            has_logits = True

        st.sample_count += 1
        return bool(st.decision_ready), bool(has_logits), logits


def write_model_weights(out_dir: Path, params: dict[str, Any]) -> None:
    with (out_dir / "model_weights.c").open("w", encoding="utf-8") as f:
        f.write('#include "model.h"\n\n')
        write_c_array(f, "int8_t", "L1_WEIGHTS", params["L1_WEIGHTS"])
        write_c_array(f, "int32_t", "L1_BIAS", params["L1_BIAS"])
        write_c_scalar(f, "int32_t", "L1_OUT_MULT", params["L1_OUT_MULT"])
        write_c_scalar(f, "uint8_t", "L1_OUT_SHIFT", params["L1_OUT_SHIFT"])

        write_c_array(f, "uint32_t", "L2_WEIGHTS_PACKED", params["L2_WEIGHTS_PACKED"], columns=6, hex_fmt=True)
        write_c_array(f, "int32_t", "L2_MULT", params["L2_MULT"])
        write_c_array(f, "int32_t", "L2_BIAS", params["L2_BIAS"])
        write_c_scalar(f, "uint8_t", "L2_OUT_SHIFT", params["L2_OUT_SHIFT"])

        write_c_array(f, "uint32_t", "L3_WEIGHTS_PACKED", params["L3_WEIGHTS_PACKED"], columns=6, hex_fmt=True)
        write_c_array(f, "int16_t", "L3_THRESHOLDS", params["L3_THRESHOLDS"])

        write_c_array(f, "int8_t", "FC1_WEIGHTS", params["FC1_WEIGHTS"])
        write_c_array(f, "int32_t", "FC1_BIAS", params["FC1_BIAS"])
        write_c_scalar(f, "int32_t", "FC1_OUT_MULT", params["FC1_OUT_MULT"])
        write_c_scalar(f, "uint8_t", "FC1_OUT_SHIFT", params["FC1_OUT_SHIFT"])

        write_c_array(f, "int8_t", "FC2_WEIGHTS", params["FC2_WEIGHTS"])
        write_c_array(f, "int32_t", "FC2_BIAS", params["FC2_BIAS"])
        write_c_scalar(f, "int32_t", "FC2_OUT_MULT", params["FC2_OUT_MULT"])
        write_c_scalar(f, "uint8_t", "FC2_OUT_SHIFT", params["FC2_OUT_SHIFT"])


def write_reference_csv(path: Path, samples: list[int], ref: QuantRefModel) -> None:
    st = ref.new_state()
    with path.open("w", encoding="utf-8") as f:
        f.write("sample_idx,kept,logit0,logit1,pred\n")
        for idx, sample in enumerate(samples):
            decision_ready, has_logits, logits = ref.process_sample(st, sample)
            if not decision_ready:
                continue
            pred = -1
            logit0 = 0
            logit1 = 0
            if has_logits:
                logit0, logit1 = logits
                pred = 1 if logit1 > logit0 else 0
            f.write(f"{idx},{st.last_window_kept},{logit0},{logit1},{pred}\n")


def write_segment_reference_csv(path: Path, samples: list[int], ref: QuantRefModel) -> None:
    st = ref.new_state()
    segment_sample_count = 0
    valid_windows = 0
    sum_logits = [0, 0]

    with path.open("w", encoding="utf-8") as f:
        f.write("sample_idx,valid_windows,logit0,logit1,pred\n")
        for idx, sample in enumerate(samples):
            active = st.warmup_seen >= FILTER_WARMUP
            _, has_logits, logits = ref.process_sample(st, sample)
            if active:
                segment_sample_count += 1
                if has_logits:
                    sum_logits[0] += int(logits[0])
                    sum_logits[1] += int(logits[1])
                    valid_windows += 1
            if active and segment_sample_count == DECISION_SEGMENT_SAMPLES:
                pred = -1 if valid_windows == 0 else (1 if sum_logits[1] > sum_logits[0] else 0)
                f.write(f"{idx},{valid_windows},{sum_logits[0]},{sum_logits[1]},{pred}\n")
                segment_sample_count = 0
                valid_windows = 0
                sum_logits = [0, 0]


def load_real_input(input_root: Path, max_samples: int | None) -> tuple[Path, list[int]]:
    wav_candidates = sorted(input_root.glob("test/*/*.wav"))
    if not wav_candidates:
        raise RuntimeError(f"no wav files found under {input_root}")
    wav_path = wav_candidates[0]
    sr, samples = wavfile.read(wav_path)
    samples = samples.astype(np.float32, copy=False)
    if sr != TARGET_SR:
        gcd = math.gcd(sr, TARGET_SR)
        samples = resample_poly(samples, TARGET_SR // gcd, sr // gcd)
    samples = np.asarray(np.round(samples), dtype=np.int16)
    if max_samples is not None:
        samples = samples[:max_samples]
    return wav_path, samples.astype(np.int16).tolist()


def write_text_samples(path: Path, samples: list[int]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(f"{int(sample)}\n")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Export quantized weights and Python reference outputs")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/deploy_streaming_segment.pt"))
    parser.add_argument("--calibration-mode", choices=["npz", "streaming"], default="npz")
    parser.add_argument("--calibration-dataset", type=Path, default=Path("dataset/train.npz"))
    parser.add_argument("--calibration-input-root", type=Path, default=Path("data"))
    parser.add_argument("--calibration-windows", type=int, default=512)
    parser.add_argument("--input-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "c" / "generated")
    parser.add_argument("--reference-samples", type=int, default=20000)
    parser.add_argument("--reference-seed", type=int, default=38)
    parser.add_argument("--real-reference-samples", type=int, default=32768)
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    if args.calibration_mode == "streaming":
        calib = collect_streaming_calibration(model, args.calibration_input_root, args.calibration_windows)
    else:
        calib = collect_calibration(model, args.calibration_dataset, args.calibration_windows)
    params = export_params(model, calib)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_model_weights(args.out_dir, params)

    ref = QuantRefModel(params)
    random_samples = lcg_samples(args.reference_samples, args.reference_seed)
    write_segment_reference_csv(args.out_dir / "reference_output.txt", random_samples, ref)
    write_reference_csv(args.out_dir / "reference_window_output.txt", random_samples, ref)

    real_path, real_samples = load_real_input(args.input_root, args.real_reference_samples)
    write_text_samples(args.out_dir / "reference_real_input.txt", real_samples)
    write_segment_reference_csv(args.out_dir / "reference_real_output.txt", real_samples, ref)
    write_reference_csv(args.out_dir / "reference_real_window_output.txt", real_samples, ref)

    meta = {
        "checkpoint": str(args.checkpoint),
        "calibration_mode": args.calibration_mode,
        "calibration_dataset": str(args.calibration_dataset),
        "calibration_input_root": str(args.calibration_input_root),
        "calibration_windows": args.calibration_windows,
        "reference_seed": args.reference_seed,
        "reference_samples": args.reference_samples,
        "real_reference_samples": args.real_reference_samples,
        "reference_real_source": str(real_path),
        **params["meta"],
    }
    with (args.out_dir / "model_export_meta.json").open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(meta), f, indent=2, ensure_ascii=False)

    print(f"wrote: {args.out_dir / 'model_weights.c'}")
    print(f"wrote: {args.out_dir / 'reference_output.txt'}")
    print(f"wrote: {args.out_dir / 'reference_window_output.txt'}")
    print(f"wrote: {args.out_dir / 'reference_real_input.txt'}")
    print(f"wrote: {args.out_dir / 'reference_real_output.txt'}")
    print(f"wrote: {args.out_dir / 'reference_real_window_output.txt'}")
    print(f"wrote: {args.out_dir / 'model_export_meta.json'}")


if __name__ == "__main__":
    main()
