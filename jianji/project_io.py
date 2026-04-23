"""项目文件（JSON）：视频路径、转写段落、剪辑列表。"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jianji.transcribe_service import Segment

FORMAT_VERSION = 1
logger = logging.getLogger(__name__)


def save_project(
    path: str,
    video_path: Optional[str],
    model_dir: str,
    device: str,
    compute_type: str,
    segments: List[Segment],
    clips: List[Tuple[float, float, str]],
) -> None:
    data: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "video_path": video_path,
        "model_dir": model_dir,
        "device": device,
        "compute_type": compute_type,
        "segments": [asdict(s) for s in segments],
        "clips": [{"start": a, "end": b, "label": lab} for a, b, lab in clips],
    }
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("项目已保存: path=%s segments=%s clips=%s", path, len(segments), len(clips))


def load_project(path: str) -> Tuple[
    Optional[str],
    str,
    str,
    str,
    List[Segment],
    List[Tuple[float, float, str]],
]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    ver = raw.get("format_version", 1)
    if ver != FORMAT_VERSION:
        raise ValueError(f"不支持的项目版本: {ver}")
    video_path = raw.get("video_path") or None
    model_dir = str(raw.get("model_dir") or "")
    device = str(raw.get("device") or "cpu")
    compute_type = str(raw.get("compute_type") or "int8")
    segments = [
        Segment(start=float(s["start"]), end=float(s["end"]), text=str(s["text"]))
        for s in raw.get("segments", [])
    ]
    clips: List[Tuple[float, float, str]] = []
    for c in raw.get("clips", []):
        clips.append((float(c["start"]), float(c["end"]), str(c.get("label", ""))))
    logger.info("项目已加载: path=%s segments=%s clips=%s", path, len(segments), len(clips))
    return video_path, model_dir, device, compute_type, segments, clips
