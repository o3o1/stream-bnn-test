import argparse
import shutil
from pathlib import Path


CLASS_NAMES = ("mild obstructed", "severe obstruct", "unobstructed")


def evenly_spaced_indices(n: int, k: int) -> list[int]:
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    step = (n - 1) / (k - 1)
    indices = sorted({int(round(i * step)) for i in range(k)})
    if len(indices) < k:
        # Fill remaining with earliest unused indices.
        for idx in range(n):
            if idx not in indices:
                indices.append(idx)
                if len(indices) == k:
                    break
    return sorted(indices)


def sort_files(files: list[Path], sort_by: str) -> list[Path]:
    if sort_by == "mtime":
        return sorted(files, key=lambda p: p.stat().st_mtime)
    return sorted(files, key=lambda p: p.name)


def split_class(
    files: list[Path],
    val_count: int,
    test_count: int,
    sort_by: str,
) -> tuple[list[Path], list[Path], list[Path]]:
    ordered = sort_files(files, sort_by)
    test_idx = evenly_spaced_indices(len(ordered), test_count)
    test_set = [ordered[i] for i in test_idx]
    remaining = [p for i, p in enumerate(ordered) if i not in set(test_idx)]
    val_idx = evenly_spaced_indices(len(remaining), val_count)
    val_set = [remaining[i] for i in val_idx]
    train_set = [p for i, p in enumerate(remaining) if i not in set(val_idx)]
    return train_set, val_set, test_set


def copy_split(
    files: list[Path],
    out_dir: Path,
    class_name: str,
    dry_run: bool,
) -> None:
    target_dir = out_dir / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        dst = target_dir / src.name
        if dry_run:
            continue
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split dataset by time order into train/val/test.")
    parser.add_argument("--input-root", type=str, default=".", help="Root with class directories.")
    parser.add_argument("--output-root", type=str, default="data", help="Output root directory.")
    parser.add_argument("--pattern", type=str, default="*.wav", help="File glob pattern.")
    parser.add_argument("--val-count", type=int, default=50)
    parser.add_argument("--test-count", type=int, default=25)
    parser.add_argument("--sort-by", type=str, default="mtime", choices=["mtime", "name"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    splits = {
        "train": {},
        "val": {},
        "test": {},
    }

    for class_name in CLASS_NAMES:
        class_dir = input_root / class_name
        if not class_dir.exists():
            print(f"missing class dir: {class_dir}")
            continue
        files = list(class_dir.glob(args.pattern))
        if not files:
            print(f"no files for class: {class_name}")
            continue
        train_set, val_set, test_set = split_class(
            files, val_count=args.val_count, test_count=args.test_count, sort_by=args.sort_by
        )
        splits["train"][class_name] = train_set
        splits["val"][class_name] = val_set
        splits["test"][class_name] = test_set

    if args.dry_run:
        for split_name, mapping in splits.items():
            for class_name, files in mapping.items():
                print(f"{split_name}/{class_name}: {len(files)}")
        return

    for split_name, mapping in splits.items():
        for class_name, files in mapping.items():
            out_dir = output_root / split_name
            copy_split(files, out_dir, class_name, dry_run=False)

    for split_name, mapping in splits.items():
        for class_name, files in mapping.items():
            print(f"{split_name}/{class_name}: {len(files)}")


if __name__ == "__main__":
    main()
