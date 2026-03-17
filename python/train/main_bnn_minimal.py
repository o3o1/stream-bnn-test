import argparse
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# 整体流程：
# 1. 从 npz 中读取窗口级训练数据，并保留文件分组信息。
# 2. 输入先做因果 mean/MAV 归一化，使行为更接近流式实现。
# 3. 经过 1 层普通卷积和 2 层二值卷积提取特征。
# 4. 用全局平均池化和全连接层输出分类结果。
# 5. 训练时按“文件采样 -> 文件内采样窗口”的方式组成 batch。
# 6. 评估时对同一文件的所有窗口 logits 求和，再做最终投票。

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clip_weights_(model: nn.Module, clip_value: float) -> None:
    if clip_value <= 0:
        return
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                module.weight.clamp_(-clip_value, clip_value)


@dataclass
class EvalResult:
    loss: float
    file_acc: float
    window_acc: float


class Binarize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(input)
        return torch.where(input >= 0, torch.ones_like(input), -torch.ones_like(input))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (input,) = ctx.saved_tensors
        mask = (input.abs() <= 1).to(grad_output.dtype)
        return grad_output * mask


class BinarizedConv1d(nn.Conv1d):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            scale = torch.mean(torch.abs(self.weight))
        weight = Binarize.apply(self.weight) * scale
        return F.conv1d(input, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def causal_moving_average(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    # 因果滑动平均：每个时刻只依赖当前及历史样本。
    if kernel_size <= 1:
        return x

    left_pad = kernel_size - 1
    x_padded = F.pad(x, (left_pad, 0))
    cumsum = torch.cumsum(x_padded, dim=-1)
    cumsum = F.pad(cumsum, (1, 0))
    window_sum = cumsum[..., kernel_size:] - cumsum[..., :-kernel_size]
    counts = torch.arange(1, x.size(-1) + 1, device=x.device, dtype=x.dtype).clamp(max=kernel_size)
    return window_sum / counts.view(1, 1, -1)


class ExpertBNN(nn.Module):
    """使用当前部署导向默认配置的 BNN。

    固定选择：
    - 输入使用 128 点历史的因果归一化
    - 第一层激活使用 ReLU，而不是 PReLU
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.1, bn_momentum: float = 0.01) -> None:
        super().__init__()
        self.norm_kernel = 128
        self.l1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=17, stride=2, padding=8, bias=False),
            nn.BatchNorm1d(32, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(2),
        )
        self.l2 = nn.Sequential(
            BinarizedConv1d(32, 64, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64, momentum=bn_momentum),
            nn.Hardtanh(),
            nn.AvgPool1d(2),
        )
        self.l3_conv = BinarizedConv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False)
        self.l3_bn = nn.BatchNorm1d(128, momentum=bn_momentum)
        self.l3_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        # 这里使用 mean + MAV 的因果版本，避免依赖整窗未来信息。
        mean = causal_moving_average(x, self.norm_kernel)
        mav = causal_moving_average(x.abs(), self.norm_kernel)
        return (x - mean) / (mav + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.normalize_input(x)

        feat = self.l1(x)
        feat = self.l2(feat)
        feat = Binarize.apply(feat)
        feat = self.l3_conv(feat)
        feat = self.l3_bn(feat)
        feat = F.hardtanh(feat)
        feat = Binarize.apply(feat)
        feat = self.l3_pool(feat).view(x.size(0), -1)
        return self.fc(feat)


class WindowDataset:
    def __init__(self, npz_path: str) -> None:
        data = np.load(npz_path)
        self.x = torch.from_numpy(data["x"]).float()
        self.y = torch.from_numpy(data["y"]).long()
        self.file_ids = torch.from_numpy(data["file_ids"]).long()
        self.files = data["files"].astype(str).tolist()
        self.file_labels = torch.from_numpy(data["file_labels"]).long()
        self.num_files = len(self.file_labels)
        self.indices_by_file = self._build_indices()
        self.num_classes = int(torch.max(self.y).item() + 1) if len(self.y) > 0 else 0

    def _build_indices(self) -> list[torch.Tensor]:
        indices_by_file: list[list[int]] = [[] for _ in range(self.num_files)]
        for idx, file_id in enumerate(self.file_ids.tolist()):
            indices_by_file[file_id].append(idx)
        return [
            torch.tensor(indices, dtype=torch.long) if indices else torch.empty(0, dtype=torch.long)
            for indices in indices_by_file
        ]


def sample_indices(indices: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    if indices.numel() >= k:
        perm = torch.randperm(indices.numel(), generator=generator)[:k]
        return indices[perm]
    rand_idx = torch.randint(0, indices.numel(), (k,), generator=generator)
    return indices[rand_idx]


def train_epoch(
    model: nn.Module,
    dataset: WindowDataset,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    files_per_batch: int,
    windows_per_file: int,
    weight_clip: float,
    generator: torch.Generator,
) -> tuple[float, float]:
    # 一个 batch 先抽文件，再从每个文件抽若干窗口，减轻文件间不均衡。
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    file_order = torch.randperm(dataset.num_files, generator=generator)

    for start in range(0, dataset.num_files, files_per_batch):
        batch_files = file_order[start : start + files_per_batch].tolist()
        batch_indices: list[torch.Tensor] = []
        for file_id in batch_files:
            indices = dataset.indices_by_file[file_id]
            if indices.numel() == 0:
                continue
            batch_indices.append(sample_indices(indices, windows_per_file, generator))
        if not batch_indices:
            continue

        batch_idx = torch.cat(batch_indices, dim=0)
        x = dataset.x[batch_idx].unsqueeze(1).to(device)
        y = dataset.y[batch_idx].to(device)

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
    dataset: WindowDataset,
    loss_fn: nn.Module,
    device: torch.device,
    batch_size: int,
    num_classes: int,
) -> EvalResult:
    # 文件级评估：先算窗口 logits，再对同一文件的窗口做求和投票。
    model.eval()
    total_loss = 0.0
    total_windows = 0
    correct_files = 0
    total_files = 0
    correct_windows = 0

    with torch.no_grad():
        for file_id, indices in enumerate(dataset.indices_by_file):
            if indices.numel() == 0:
                continue

            logits_sum = torch.zeros(num_classes, device=device)
            for start in range(0, indices.numel(), batch_size):
                batch_idx = indices[start : start + batch_size]
                x = dataset.x[batch_idx].unsqueeze(1).to(device)
                y = dataset.y[batch_idx].to(device)
                logits = model(x)
                loss = loss_fn(logits, y)

                total_loss += loss.item() * y.size(0)
                total_windows += y.size(0)
                correct_windows += (logits.argmax(1) == y).sum().item()
                logits_sum += logits.sum(dim=0)

            pred_label = int(torch.argmax(logits_sum).item())
            true_label = int(dataset.file_labels[file_id].item())
            correct_files += int(pred_label == true_label)
            total_files += 1

    return EvalResult(
        loss=total_loss / total_windows,
        file_acc=correct_files / total_files,
        window_acc=correct_windows / total_windows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="最小版 BNN 训练脚本")
    parser.add_argument("--data-dir", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--files-per-batch", type=int, default=16)
    parser.add_argument("--windows-per-file", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--weight-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--bn-momentum", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(args.seed)

    train_ds = WindowDataset(os.path.join(args.data_dir, "train.npz"))
    val_ds = WindowDataset(os.path.join(args.data_dir, "val.npz"))
    test_ds = WindowDataset(os.path.join(args.data_dir, "test.npz"))
    num_classes = max(train_ds.num_classes, val_ds.num_classes, test_ds.num_classes)

    model = ExpertBNN(num_classes=num_classes, dropout=args.dropout, bn_momentum=args.bn_momentum).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val_acc = 0.0
    best_path = os.path.join(args.save_dir, "best.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(
            model=model,
            dataset=train_ds,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            files_per_batch=args.files_per_batch,
            windows_per_file=args.windows_per_file,
            weight_clip=args.weight_clip,
            generator=generator,
        )
        val_result = eval_epoch(
            model=model,
            dataset=val_ds,
            loss_fn=loss_fn,
            device=device,
            batch_size=args.eval_batch_size,
            num_classes=num_classes,
        )
        scheduler.step()

        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_result.loss:.4f} acc {val_result.file_acc:.4f} "
            f"window {val_result.window_acc:.4f}"
        )

        if val_result.file_acc > best_val_acc:
            best_val_acc = val_result.file_acc
            torch.save({"model": model.state_dict(), "epoch": epoch}, best_path)

    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state["model"])
    test_result = eval_epoch(
        model=model,
        dataset=test_ds,
        loss_fn=loss_fn,
        device=device,
        batch_size=args.eval_batch_size,
        num_classes=num_classes,
    )
    print(
        f"test loss {test_result.loss:.4f} acc {test_result.file_acc:.4f} "
        f"window {test_result.window_acc:.4f}"
    )


if __name__ == "__main__":
    main()
