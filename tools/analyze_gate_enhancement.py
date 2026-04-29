from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from transformers import Wav2Vec2Config
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.noise import ManifestNoisyPairDataset, NoiseAdder, NoisyPairDataset, noisy_collate_fn
from src.models.ser_models import Wav2Vec2SERStudent


def _install_audio_load_fallback() -> None:
    original_load = torchaudio.load

    def _load(path: str, *args: Any, **kwargs: Any):
        try:
            return original_load(path, *args, **kwargs)
        except ImportError as exc:
            if "TorchCodec" not in str(exc):
                raise
            wav_np, sr = sf.read(path, always_2d=True, dtype="float32")
            wav = torch.from_numpy(np.asarray(wav_np).T.copy())
            return wav, int(sr)

    torchaudio.load = _load


_install_audio_load_fallback()


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value)).strip("_")


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _to_float(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def _to_int(value: torch.Tensor) -> int:
    return int(value.detach().cpu().item())


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    den = den_x * den_y
    if den <= 0.0:
        return None
    return num / den


def _snr_db(clean: torch.Tensor, estimate: torch.Tensor) -> float:
    noise = estimate - clean
    sig_power = clean.pow(2).mean().clamp_min(1e-12)
    noise_power = noise.pow(2).mean().clamp_min(1e-12)
    return float((10.0 * torch.log10(sig_power / noise_power)).item())


def _si_sdr_db(clean: torch.Tensor, estimate: torch.Tensor) -> float:
    estimate_zm = estimate - estimate.mean()
    target_zm = clean - clean.mean()
    denom = target_zm.pow(2).sum().clamp_min(1e-12)
    alpha = torch.dot(estimate_zm, target_zm) / denom
    projection = alpha * target_zm
    noise = estimate_zm - projection
    proj_power = projection.pow(2).sum().clamp_min(1e-12)
    noise_power = noise.pow(2).sum().clamp_min(1e-12)
    return float((10.0 * torch.log10(proj_power / noise_power)).item())


def _cosine_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    sim = F.cosine_similarity(x.unsqueeze(0), y.unsqueeze(0), dim=-1).clamp(-1.0, 1.0)
    return float((1.0 - sim).item())


def _resolve_manifest_path(path: str, *, repo_root: Path, noise_root: str) -> str:
    if os.path.isfile(path):
        return path
    candidates: List[Path] = []
    raw_path = Path(path)
    if not raw_path.is_absolute():
        candidates.append((repo_root / raw_path).resolve())

    basename = raw_path.name
    parent_name = raw_path.parent.name
    if parent_name:
        candidates.append((Path(noise_root) / parent_name / basename).resolve())
    candidates.append((Path(noise_root) / basename).resolve())
    if basename:
        candidates.extend(Path(noise_root).rglob(basename))

    for candidate in candidates:
        if Path(candidate).is_file():
            return str(candidate)
    return path


def _resolve_existing_dir(path: str, *, repo_root: Path, fallback_rel: str) -> str:
    if path and os.path.isdir(path):
        return path
    fallback = (repo_root / fallback_rel).resolve()
    if fallback.is_dir():
        return str(fallback)
    return path


def _resolve_audio_path(path: str, *, repo_root: Path, audio_root: Optional[str]) -> str:
    if os.path.isfile(path):
        return path
    raw_path = Path(path)
    if not raw_path.is_absolute():
        candidate = (repo_root / raw_path).resolve()
        if candidate.is_file():
            return str(candidate)
    if audio_root:
        parts = list(raw_path.parts)
        if "IEMOCAP_full_release" in parts:
            idx = parts.index("IEMOCAP_full_release")
            tail = parts[idx + 1 :]
            candidate = (Path(audio_root) / Path(*tail)).resolve()
            if candidate.is_file():
                return str(candidate)
    return path


def _prepare_manifest_entries(
    manifest_entries: Sequence[Dict[str, Any]],
    *,
    repo_root: Path,
    noise_root: str,
) -> List[Dict[str, Any]]:
    prepared: List[Dict[str, Any]] = []
    for entry in manifest_entries:
        item = dict(entry)
        if "utterance_path" in item:
            item["utterance_path"] = _resolve_manifest_path(
                str(item["utterance_path"]),
                repo_root=repo_root,
                noise_root=noise_root,
            )
        if "noise_source_path" in item:
            item["noise_source_path"] = _resolve_manifest_path(
                str(item["noise_source_path"]),
                repo_root=repo_root,
                noise_root=noise_root,
            )
        prepared.append(item)
    return prepared


class SimpleIemocapDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        sample_rate: int,
        max_seconds: Optional[float],
        eval_clip: bool,
    ) -> None:
        self.records = list(records)
        self.sample_rate = int(sample_rate)
        self.max_seconds = max_seconds
        self.eval_clip = bool(eval_clip)

    def __len__(self) -> int:
        return len(self.records)

    def _load_wav(self, path: str) -> torch.Tensor:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"audio file not found: {path}")
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav.contiguous()

    def __getitem__(self, idx: int):
        row = self.records[idx]
        wav = self._load_wav(str(row["path"])).float()
        if self.max_seconds is not None:
            max_len = int(self.sample_rate * float(self.max_seconds))
            if wav.numel() > max_len and self.eval_clip:
                wav = wav[:max_len]
        attention_mask = torch.ones(wav.shape[0], dtype=torch.long)
        return wav, attention_mask, int(row["label_id"]), str(row["speaker_id"]), str(row["utt_id"])


def _load_yaml_local(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_metadata_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["label_id"] = int(row["label_id"])
    return rows


def _split_loso(records: Sequence[Dict[str, Any]], fold_speaker: Optional[str]) -> List[Dict[str, Any]]:
    if not fold_speaker:
        raise ValueError("fold_speaker is required for LOSO analysis.")
    return [row for row in records if str(row["speaker_id"]) == str(fold_speaker)]


def _get_device_local() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_clean_records_from_manifest(
    entries: Sequence[Dict[str, Any]],
    *,
    repo_root: Path,
    audio_root: Optional[str],
) -> List[Dict[str, Any]]:
    by_index: Dict[int, Dict[str, Any]] = {}
    for entry in entries:
        clean_index = int(entry["clean_index"])
        if clean_index not in by_index:
            by_index[clean_index] = {
                "path": _resolve_audio_path(
                    str(entry["utterance_path"]),
                    repo_root=repo_root,
                    audio_root=audio_root,
                ),
                "label_id": int(entry["label_id"]),
                "speaker_id": str(entry["speaker_id"]),
                "utt_id": str(entry["utt_id"]),
            }
    return [by_index[idx] for idx in sorted(by_index)]


def _build_test_df(
    config: Dict[str, Any],
    metadata_csv: str,
    fold_speaker: Optional[str],
) -> Any:
    records = _load_metadata_records(metadata_csv)
    data_cfg = dict(config.get("data", {}))
    split_mode = str(data_cfg.get("split_mode", "loso")).strip().lower()
    if split_mode not in {"loso", "speaker", "leave_one_speaker_out"}:
        raise ValueError(
            "This local analysis script currently supports LOSO splits only because the current "
            "environment lacks pandas/sklearn."
        )
    return _split_loso(records, fold_speaker=fold_speaker)


def _build_clean_dataset(test_df: Any, audio_cfg: Dict[str, Any]) -> SimpleIemocapDataset:
    return SimpleIemocapDataset(
        test_df,
        sample_rate=int(audio_cfg["sample_rate"]),
        max_seconds=audio_cfg.get("max_seconds"),
        eval_clip=bool(audio_cfg.get("eval_clip", True)),
    )


def _load_student(checkpoint_path: Path, device: torch.device) -> Wav2Vec2SERStudent:
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    model_cfg = Wav2Vec2Config(**ckpt["model_config"])
    model_meta = ckpt.get("model_meta", {})
    if not isinstance(model_meta, dict):
        model_meta = {}
    model = Wav2Vec2SERStudent(config=model_cfg, num_classes=4, model_args=model_meta)
    load_result = model.load_state_dict(ckpt["model_state"], strict=False)
    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    if missing or unexpected:
        print(
            f"Checkpoint load_state_dict(non-strict) | missing={len(missing)} "
            f"unexpected={len(unexpected)}"
        )
    model.eval()
    model.to(device)
    return model


def _build_dataset(
    *,
    test_df: Optional[Any],
    config: Dict[str, Any],
    manifest_path: Optional[Path],
    eval_seed: int,
    audio_root: Optional[str],
) -> Tuple[Any, str]:
    audio_cfg = config["audio"]
    noise_root = _resolve_existing_dir(
        str(config["paths"]["noise_root"]),
        repo_root=ROOT,
        fallback_rel=os.path.join("data", "noise_root"),
    )
    noise_adder = NoiseAdder(
        noise_root=noise_root,
        noise_types=config["noise"]["types"],
        snr_levels=config["noise"]["snrs"],
        sample_rate=int(audio_cfg["sample_rate"]),
    )
    if manifest_path is not None and manifest_path.is_file():
        manifest = _read_json(manifest_path)
        entries = _prepare_manifest_entries(
            manifest.get("entries", []),
            repo_root=ROOT,
            noise_root=noise_root,
        )
        clean_ds = _build_clean_dataset(
            _build_clean_records_from_manifest(entries, repo_root=ROOT, audio_root=audio_root),
            audio_cfg,
        )
        return ManifestNoisyPairDataset(clean_ds, noise_adder, entries), "manifest"

    if test_df is None:
        raise ValueError("test_df is required when no manifest is provided.")
    clean_ds = _build_clean_dataset(test_df, audio_cfg)
    subsets = []
    for noise_type in config["noise"]["types"]:
        for snr_db in config["noise"]["snrs"]:
            subsets.append(
                NoisyPairDataset(
                    clean_ds,
                    noise_adder,
                    is_train=False,
                    fixed_noise_type=noise_type,
                    fixed_snr=snr_db,
                    deterministic_eval=True,
                    eval_seed=eval_seed,
                )
            )
    return torch.utils.data.ConcatDataset(subsets), "all_conditions"


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _svg_wrap(width: int, height: int, body: Sequence[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            *body,
            "</svg>",
        ]
    )


def _draw_axes(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    body.append(
        f'<text x="{x}" y="{y - 18}" font-size="22" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>'
    )
    body.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')
    body.append(f'<line x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')
    body.append(
        f'<text x="{x + w / 2}" y="{y + h + 34}" text-anchor="middle" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{x_label}</text>'
    )
    body.append(
        f'<text x="{x - 52}" y="{y + h / 2}" text-anchor="middle" transform="rotate(-90 {x - 52} {y + h / 2})" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{y_label}</text>'
    )


def _draw_hist_panel(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    values: Sequence[float],
    color: str,
    x_label: str,
) -> None:
    _draw_axes(body, x=x, y=y, w=w, h=h, title=title, x_label=x_label, y_label="Count")
    if not values:
        return
    v_min = min(values)
    v_max = max(values)
    if v_max <= v_min:
        v_max = v_min + 1.0
    bins = 24
    counts = [0] * bins
    for value in values:
        frac = (value - v_min) / (v_max - v_min)
        idx = min(bins - 1, max(0, int(frac * bins)))
        counts[idx] += 1
    max_count = max(counts) or 1
    for grid_idx in range(6):
        gy = y + h - grid_idx / 5 * h
        body.append(f'<line x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}" stroke="#f3f4f6"/>')
        body.append(
            f'<text x="{x - 10}" y="{gy + 5:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{(max_count * grid_idx / 5):.0f}</text>'
        )
    for idx, count in enumerate(counts):
        bar_w = w / bins
        bar_h = count / max_count * h
        px = x + idx * bar_w + 1
        py = y + h - bar_h
        body.append(
            f'<rect x="{px:.1f}" y="{py:.1f}" width="{max(1.0, bar_w - 2):.1f}" height="{bar_h:.1f}" fill="{color}" fill-opacity="0.78"/>'
        )
    for tick_idx in range(6):
        frac = tick_idx / 5
        value = v_min + frac * (v_max - v_min)
        px = x + frac * w
        body.append(
            f'<text x="{px:.1f}" y="{y + h + 18}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value:.2f}</text>'
        )


def _draw_scatter_panel(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    points: Sequence[Tuple[float, float]],
    color: str,
    x_label: str,
    y_label: str,
    note: str,
) -> None:
    _draw_axes(body, x=x, y=y, w=w, h=h, title=title, x_label=x_label, y_label=y_label)
    if not points:
        return
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    for grid_idx in range(6):
        frac = grid_idx / 5
        gx = x + frac * w
        gy = y + h - frac * h
        xv = x_min + frac * (x_max - x_min)
        yv = y_min + frac * (y_max - y_min)
        body.append(f'<line x1="{gx:.1f}" y1="{y}" x2="{gx:.1f}" y2="{y + h}" stroke="#f3f4f6"/>')
        body.append(f'<line x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}" stroke="#f3f4f6"/>')
        body.append(
            f'<text x="{gx:.1f}" y="{y + h + 18}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{xv:.2f}</text>'
        )
        body.append(
            f'<text x="{x - 10}" y="{gy + 5:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{yv:.2f}</text>'
        )
    for x_val, y_val in points:
        px = x + (x_val - x_min) / (x_max - x_min) * w
        py = y + h - (y_val - y_min) / (y_max - y_min) * h
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.3" fill="{color}" fill-opacity="0.35"/>')
    body.append(
        f'<text x="{x + 8}" y="{y + 18}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#374151">{note}</text>'
    )


def _draw_bar_panel(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    categories: Sequence[str],
    series: Sequence[Tuple[str, Sequence[float], str]],
    y_label: str,
) -> None:
    _draw_axes(body, x=x, y=y, w=w, h=h, title=title, x_label="", y_label=y_label)
    if not categories or not series:
        return
    max_value = max(max(values) for _, values, _ in series)
    max_value = max(1e-6, max_value)
    group_w = w / max(1, len(categories))
    bar_w = group_w / max(1, len(series) + 1)
    for grid_idx in range(6):
        frac = grid_idx / 5
        gy = y + h - frac * h
        value = frac * max_value
        body.append(f'<line x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}" stroke="#f3f4f6"/>')
        body.append(
            f'<text x="{x - 10}" y="{gy + 5:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value:.2f}</text>'
        )
    for cat_idx, category in enumerate(categories):
        base_x = x + cat_idx * group_w
        for ser_idx, (_, values, color) in enumerate(series):
            value = values[cat_idx]
            bar_h = value / max_value * h
            px = base_x + ser_idx * bar_w + 8
            py = y + h - bar_h
            body.append(
                f'<rect x="{px:.1f}" y="{py:.1f}" width="{max(6.0, bar_w - 10):.1f}" height="{bar_h:.1f}" fill="{color}" fill-opacity="0.82"/>'
            )
        body.append(
            f'<text x="{base_x + group_w / 2:.1f}" y="{y + h + 18}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{category}</text>'
        )
    legend_y = y - 40
    for idx, (label, _, color) in enumerate(series):
        lx = x + idx * 160
        body.append(f'<rect x="{lx}" y="{legend_y}" width="18" height="10" fill="{color}"/>')
        body.append(
            f'<text x="{lx + 26}" y="{legend_y + 10}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#374151">{label}</text>'
        )


def _draw_heatmap(
    body: List[str],
    *,
    x: int,
    y: int,
    cell_w: int,
    cell_h: int,
    title: str,
    rows: Sequence[str],
    cols: Sequence[str],
    values: Sequence[Sequence[float]],
    low_color: Tuple[int, int, int],
    high_color: Tuple[int, int, int],
) -> None:
    body.append(
        f'<text x="{x}" y="{y - 18}" font-size="22" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>'
    )
    flat = [value for row in values for value in row]
    v_min = min(flat) if flat else 0.0
    v_max = max(flat) if flat else 1.0
    if v_max <= v_min:
        v_max = v_min + 1.0

    def color_for(value: float) -> str:
        frac = (value - v_min) / (v_max - v_min)
        r = round(low_color[0] + frac * (high_color[0] - low_color[0]))
        g = round(low_color[1] + frac * (high_color[1] - low_color[1]))
        b = round(low_color[2] + frac * (high_color[2] - low_color[2]))
        return f"rgb({r},{g},{b})"

    for col_idx, col in enumerate(cols):
        px = x + (col_idx + 1) * cell_w
        body.append(
            f'<text x="{px + cell_w / 2:.1f}" y="{y + 18}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{col}</text>'
        )
    for row_idx, row_label in enumerate(rows):
        py = y + (row_idx + 1) * cell_h
        body.append(
            f'<text x="{x + cell_w - 6}" y="{py + cell_h / 2 + 4:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{row_label}</text>'
        )
        for col_idx, value in enumerate(values[row_idx]):
            px = x + (col_idx + 1) * cell_w
            fill = color_for(value)
            body.append(
                f'<rect x="{px}" y="{py}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="#ffffff" stroke-width="1"/>'
            )
            body.append(
                f'<text x="{px + cell_w / 2:.1f}" y="{py + cell_h / 2 + 4:.1f}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#111827">{value:.2f}</text>'
            )


def _sample_points(
    points: Sequence[Tuple[float, float]],
    *,
    max_points: int,
    seed: int,
) -> List[Tuple[float, float]]:
    if len(points) <= max_points:
        return list(points)
    rng = random.Random(seed)
    indices = list(range(len(points)))
    rng.shuffle(indices)
    chosen = set(indices[:max_points])
    return [point for idx, point in enumerate(points) if idx in chosen]


def _aggregate_accuracy(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    count = max(1, len(records))
    return {
        "raw_acc": sum(float(item["raw_correct"]) for item in records) / count,
        "enh_acc": sum(float(item["enh_correct"]) for item in records) / count,
        "fused_acc": sum(float(item["fused_correct"]) for item in records) / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--metadata_csv", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--fold_speaker", type=str, default=None)
    parser.add_argument("--audio_root", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--eval_seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--eval_condition_mode", choices=["deploy", "oracle"], default="deploy")
    parser.add_argument("--max_samples_per_condition", type=int, default=0)
    parser.add_argument("--scatter_max_points", type=int, default=2500)
    args = parser.parse_args()

    config = _load_yaml_local(args.config)
    metadata_csv = args.metadata_csv or config["paths"]["metadata_csv"]
    checkpoint_path = Path(args.checkpoint).resolve()
    label = args.label or _safe_name(checkpoint_path.parent.name)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (ROOT / "analysis" / "gate_enhancement_diagnostics" / label).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device) if args.device else _get_device_local()
    model = _load_student(checkpoint_path, device=device)

    manifest_path: Optional[Path] = None
    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
    else:
        candidate = checkpoint_path.parent / "full_val_manifest.json"
        if candidate.is_file():
            manifest_path = candidate
        else:
            repo_candidate = ROOT / "exp" / "fold_Ses01F" / checkpoint_path.parent.name / "full_val_manifest.json"
            if repo_candidate.is_file():
                manifest_path = repo_candidate

    test_df = None
    if manifest_path is None:
        test_df = _build_test_df(config, metadata_csv=metadata_csv, fold_speaker=args.fold_speaker)
    dataset, dataset_mode = _build_dataset(
        test_df=test_df,
        config=config,
        manifest_path=manifest_path,
        eval_seed=int(args.eval_seed),
        audio_root=args.audio_root,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        collate_fn=noisy_collate_fn,
    )

    condition_source = "oracle" if args.eval_condition_mode == "oracle" else "predicted"
    pass_condition_labels = args.eval_condition_mode == "oracle"
    per_condition_seen: Dict[Tuple[str, float], int] = {}
    records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            if args.max_samples_per_condition > 0:
                keep_indices = []
                for idx, (noise_type, snr_db) in enumerate(zip(batch["noise_types"], batch["snr_db"])):
                    key = (str(noise_type), float(snr_db))
                    seen = per_condition_seen.get(key, 0)
                    if seen < args.max_samples_per_condition:
                        keep_indices.append(idx)
                        per_condition_seen[key] = seen + 1
                if not keep_indices:
                    continue
                index_tensor = torch.tensor(keep_indices, dtype=torch.long)
                for tensor_key in [
                    "clean_input_values",
                    "noisy_input_values",
                    "attention_mask",
                    "labels",
                    "noise_type_ids",
                    "snr_ids",
                    "snr_values",
                ]:
                    batch[tensor_key] = batch[tensor_key].index_select(0, index_tensor)
                for list_key in ["speaker_ids", "utt_ids", "noise_types", "snr_db"]:
                    batch[list_key] = [batch[list_key][i] for i in keep_indices]

            inputs = batch["noisy_input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            forward_kwargs: Dict[str, Any] = {"condition_source": condition_source}
            if pass_condition_labels:
                forward_kwargs["snr_values"] = batch["snr_values"].to(device)
                forward_kwargs["snr_ids"] = batch["snr_ids"].to(device)
                forward_kwargs["noise_ids"] = batch["noise_type_ids"].to(device)

            outputs = model(inputs, attention_mask=attention_mask, **forward_kwargs)
            raw_logits = model.classifier(outputs["raw_pooled"])
            enh_logits = model.classifier(outputs["enh_pooled"])
            fused_logits = outputs["logits"]

            raw_preds = raw_logits.argmax(dim=-1)
            enh_preds = enh_logits.argmax(dim=-1)
            fused_preds = fused_logits.argmax(dim=-1)
            raw_conf = raw_logits.softmax(dim=-1).max(dim=-1).values
            enh_conf = enh_logits.softmax(dim=-1).max(dim=-1).values
            fused_conf = fused_logits.softmax(dim=-1).max(dim=-1).values
            gates = outputs["gate"].view(-1)

            for idx in range(labels.size(0)):
                length = int(attention_mask[idx].sum().item())
                clean = batch["clean_input_values"][idx, :length].float().cpu()
                noisy = batch["noisy_input_values"][idx, :length].float().cpu()
                enhanced = outputs["enhanced_wav"][idx, :length].detach().cpu().float()
                input_snr_db = _snr_db(clean, noisy)
                enhanced_snr_db = _snr_db(clean, enhanced)
                input_si_sdr_db = _si_sdr_db(clean, noisy)
                enhanced_si_sdr_db = _si_sdr_db(clean, enhanced)
                raw_pooled = outputs["raw_pooled"][idx].detach().cpu()
                enh_pooled = outputs["enh_pooled"][idx].detach().cpu()
                records.append(
                    {
                        "speaker_id": batch["speaker_ids"][idx],
                        "utt_id": batch["utt_ids"][idx],
                        "noise_type": str(batch["noise_types"][idx]),
                        "snr_db": float(batch["snr_db"][idx]),
                        "label_id": _to_int(labels[idx]),
                        "gate": _to_float(gates[idx]),
                        "input_snr_db": input_snr_db,
                        "enhanced_snr_db": enhanced_snr_db,
                        "delta_snr_db": enhanced_snr_db - input_snr_db,
                        "input_si_sdr_db": input_si_sdr_db,
                        "enhanced_si_sdr_db": enhanced_si_sdr_db,
                        "delta_si_sdr_db": enhanced_si_sdr_db - input_si_sdr_db,
                        "pooled_l2": float(torch.norm(raw_pooled - enh_pooled, p=2).item()),
                        "pooled_cosine_distance": _cosine_distance(raw_pooled, enh_pooled),
                        "raw_pred": _to_int(raw_preds[idx]),
                        "enh_pred": _to_int(enh_preds[idx]),
                        "fused_pred": _to_int(fused_preds[idx]),
                        "raw_conf": _to_float(raw_conf[idx]),
                        "enh_conf": _to_float(enh_conf[idx]),
                        "fused_conf": _to_float(fused_conf[idx]),
                        "raw_correct": int(raw_preds[idx].item() == labels[idx].item()),
                        "enh_correct": int(enh_preds[idx].item() == labels[idx].item()),
                        "fused_correct": int(fused_preds[idx].item() == labels[idx].item()),
                    }
                )

    if not records:
        raise RuntimeError("No records were collected; check the manifest, dataset split, and sample limits.")

    sample_fields = [
        "speaker_id",
        "utt_id",
        "noise_type",
        "snr_db",
        "label_id",
        "gate",
        "input_snr_db",
        "enhanced_snr_db",
        "delta_snr_db",
        "input_si_sdr_db",
        "enhanced_si_sdr_db",
        "delta_si_sdr_db",
        "pooled_l2",
        "pooled_cosine_distance",
        "raw_pred",
        "enh_pred",
        "fused_pred",
        "raw_conf",
        "enh_conf",
        "fused_conf",
        "raw_correct",
        "enh_correct",
        "fused_correct",
    ]
    _write_csv(output_dir / "sample_metrics.csv", records, sample_fields)

    by_noise: Dict[str, List[Dict[str, Any]]] = {}
    by_snr: Dict[float, List[Dict[str, Any]]] = {}
    by_condition: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    for item in records:
        by_noise.setdefault(str(item["noise_type"]), []).append(item)
        by_snr.setdefault(float(item["snr_db"]), []).append(item)
        by_condition.setdefault((str(item["noise_type"]), float(item["snr_db"])), []).append(item)

    noise_rows: List[Dict[str, Any]] = []
    for noise_type in sorted(by_noise):
        group = by_noise[noise_type]
        acc = _aggregate_accuracy(group)
        noise_rows.append(
            {
                "noise_type": noise_type,
                "count": len(group),
                "mean_gate": sum(item["gate"] for item in group) / len(group),
                "mean_delta_snr_db": sum(item["delta_snr_db"] for item in group) / len(group),
                "mean_delta_si_sdr_db": sum(item["delta_si_sdr_db"] for item in group) / len(group),
                "mean_pooled_l2": sum(item["pooled_l2"] for item in group) / len(group),
                "mean_pooled_cosine_distance": sum(item["pooled_cosine_distance"] for item in group) / len(group),
                **acc,
            }
        )
    _write_csv(
        output_dir / "noise_summary.csv",
        noise_rows,
        [
            "noise_type",
            "count",
            "mean_gate",
            "mean_delta_snr_db",
            "mean_delta_si_sdr_db",
            "mean_pooled_l2",
            "mean_pooled_cosine_distance",
            "raw_acc",
            "enh_acc",
            "fused_acc",
        ],
    )

    snr_rows: List[Dict[str, Any]] = []
    for snr_db in sorted(by_snr):
        group = by_snr[snr_db]
        acc = _aggregate_accuracy(group)
        snr_rows.append(
            {
                "snr_db": snr_db,
                "count": len(group),
                "mean_gate": sum(item["gate"] for item in group) / len(group),
                "mean_delta_snr_db": sum(item["delta_snr_db"] for item in group) / len(group),
                "mean_delta_si_sdr_db": sum(item["delta_si_sdr_db"] for item in group) / len(group),
                "mean_pooled_l2": sum(item["pooled_l2"] for item in group) / len(group),
                "mean_pooled_cosine_distance": sum(item["pooled_cosine_distance"] for item in group) / len(group),
                **acc,
            }
        )
    _write_csv(
        output_dir / "snr_summary.csv",
        snr_rows,
        [
            "snr_db",
            "count",
            "mean_gate",
            "mean_delta_snr_db",
            "mean_delta_si_sdr_db",
            "mean_pooled_l2",
            "mean_pooled_cosine_distance",
            "raw_acc",
            "enh_acc",
            "fused_acc",
        ],
    )

    condition_rows: List[Dict[str, Any]] = []
    noise_order = sorted(by_noise)
    snr_order = sorted(by_snr)
    gate_matrix: List[List[float]] = []
    delta_snr_matrix: List[List[float]] = []
    for noise_type in noise_order:
        gate_row: List[float] = []
        delta_row: List[float] = []
        for snr_db in snr_order:
            group = by_condition.get((noise_type, snr_db), [])
            if group:
                mean_gate = sum(item["gate"] for item in group) / len(group)
                mean_delta_snr = sum(item["delta_snr_db"] for item in group) / len(group)
                mean_delta_si_sdr = sum(item["delta_si_sdr_db"] for item in group) / len(group)
                mean_pooled_l2 = sum(item["pooled_l2"] for item in group) / len(group)
                acc = _aggregate_accuracy(group)
                condition_rows.append(
                    {
                        "noise_type": noise_type,
                        "snr_db": snr_db,
                        "count": len(group),
                        "mean_gate": mean_gate,
                        "mean_delta_snr_db": mean_delta_snr,
                        "mean_delta_si_sdr_db": mean_delta_si_sdr,
                        "mean_pooled_l2": mean_pooled_l2,
                        "raw_acc": acc["raw_acc"],
                        "enh_acc": acc["enh_acc"],
                        "fused_acc": acc["fused_acc"],
                    }
                )
            else:
                mean_gate = 0.0
                mean_delta_snr = 0.0
            gate_row.append(mean_gate)
            delta_row.append(mean_delta_snr)
        gate_matrix.append(gate_row)
        delta_snr_matrix.append(delta_row)
    _write_csv(
        output_dir / "condition_summary.csv",
        condition_rows,
        [
            "noise_type",
            "snr_db",
            "count",
            "mean_gate",
            "mean_delta_snr_db",
            "mean_delta_si_sdr_db",
            "mean_pooled_l2",
            "raw_acc",
            "enh_acc",
            "fused_acc",
        ],
    )

    gate_values = [float(item["gate"]) for item in records]
    delta_snr_values = [float(item["delta_snr_db"]) for item in records]
    pooled_l2_values = [float(item["pooled_l2"]) for item in records]
    delta_si_sdr_values = [float(item["delta_si_sdr_db"]) for item in records]
    summary = {
        "label": label,
        "checkpoint": str(checkpoint_path),
        "dataset_mode": dataset_mode,
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "num_samples": len(records),
        "eval_condition_mode": args.eval_condition_mode,
        "mean_gate": sum(gate_values) / len(gate_values),
        "mean_delta_snr_db": sum(delta_snr_values) / len(delta_snr_values),
        "mean_delta_si_sdr_db": sum(delta_si_sdr_values) / len(delta_si_sdr_values),
        "mean_pooled_l2": sum(pooled_l2_values) / len(pooled_l2_values),
        "gate_delta_snr_corr": _pearson(gate_values, delta_snr_values),
        "gate_delta_si_sdr_corr": _pearson(gate_values, delta_si_sdr_values),
        "gate_pooled_l2_corr": _pearson(gate_values, pooled_l2_values),
        "delta_snr_pooled_l2_corr": _pearson(delta_snr_values, pooled_l2_values),
        **_aggregate_accuracy(records),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scatter_delta = _sample_points(
        [(item["delta_snr_db"], item["gate"]) for item in records],
        max_points=int(args.scatter_max_points),
        seed=7,
    )
    scatter_dist = _sample_points(
        [(item["pooled_l2"], item["gate"]) for item in records],
        max_points=int(args.scatter_max_points),
        seed=13,
    )

    dashboard_body: List[str] = [
        f'<text x="60" y="46" font-size="32" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Gate vs Enhancement Diagnostics: {label}</text>',
        f'<text x="60" y="76" font-size="16" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">dataset={dataset_mode} | samples={len(records)} | eval_condition_mode={args.eval_condition_mode}</text>',
    ]
    _draw_hist_panel(
        dashboard_body,
        x=70,
        y=130,
        w=560,
        h=260,
        title="Delta SNR Histogram",
        values=delta_snr_values,
        color="#2563eb",
        x_label="Delta SNR (dB)",
    )
    _draw_hist_panel(
        dashboard_body,
        x=710,
        y=130,
        w=560,
        h=260,
        title="Pooled Feature Distance Histogram",
        values=pooled_l2_values,
        color="#7c3aed",
        x_label="||pooled_raw - pooled_enh||_2",
    )
    corr_delta = summary["gate_delta_snr_corr"]
    corr_dist = summary["gate_pooled_l2_corr"]
    _draw_scatter_panel(
        dashboard_body,
        x=70,
        y=480,
        w=560,
        h=260,
        title="Gate vs Delta SNR",
        points=scatter_delta,
        color="#059669",
        x_label="Delta SNR (dB)",
        y_label="Gate",
        note=f"pearson={corr_delta:.3f}" if corr_delta is not None else "pearson=nan",
    )
    _draw_scatter_panel(
        dashboard_body,
        x=710,
        y=480,
        w=560,
        h=260,
        title="Gate vs Pooled Distance",
        points=scatter_dist,
        color="#dc2626",
        x_label="||pooled_raw - pooled_enh||_2",
        y_label="Gate",
        note=f"pearson={corr_dist:.3f}" if corr_dist is not None else "pearson=nan",
    )
    _draw_bar_panel(
        dashboard_body,
        x=70,
        y=840,
        w=560,
        h=260,
        title="Mean Gate by SNR",
        categories=[str(int(v)) if float(v).is_integer() else f"{v:g}" for v in snr_order],
        series=[("mean_gate", [row["mean_gate"] for row in snr_rows], "#2563eb")],
        y_label="Gate",
    )
    branch_acc = _aggregate_accuracy(records)
    _draw_bar_panel(
        dashboard_body,
        x=710,
        y=840,
        w=560,
        h=260,
        title="Branch Accuracy",
        categories=["overall"],
        series=[
            ("raw", [branch_acc["raw_acc"]], "#475569"),
            ("enh", [branch_acc["enh_acc"]], "#7c3aed"),
            ("fused", [branch_acc["fused_acc"]], "#dc2626"),
        ],
        y_label="Accuracy",
    )
    (output_dir / "diagnostics_dashboard.svg").write_text(
        _svg_wrap(1360, 1160, dashboard_body),
        encoding="utf-8",
    )

    heatmap_body: List[str] = [
        f'<text x="60" y="46" font-size="32" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Condition Heatmaps: {label}</text>',
    ]
    col_labels = [str(int(v)) if float(v).is_integer() else f"{v:g}" for v in snr_order]
    _draw_heatmap(
        heatmap_body,
        x=70,
        y=120,
        cell_w=110,
        cell_h=56,
        title="Mean Gate by Noise / SNR",
        rows=noise_order,
        cols=col_labels,
        values=gate_matrix,
        low_color=(219, 234, 254),
        high_color=(37, 99, 235),
    )
    _draw_heatmap(
        heatmap_body,
        x=70,
        y=520,
        cell_w=110,
        cell_h=56,
        title="Mean Delta SNR by Noise / SNR",
        rows=noise_order,
        cols=col_labels,
        values=delta_snr_matrix,
        low_color=(254, 226, 226),
        high_color=(21, 128, 61),
    )
    (output_dir / "condition_heatmaps.svg").write_text(
        _svg_wrap(760, 900, heatmap_body),
        encoding="utf-8",
    )
    print(f"Saved diagnostics to {output_dir}")


if __name__ == "__main__":
    main()
