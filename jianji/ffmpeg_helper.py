"""查找 ffmpeg/ffprobe 并封装常用调用（离线子进程）。"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def get_ffmpeg_exe() -> Optional[str]:
    env = os.environ.get("FFMPEG_PATH")
    if env and Path(env).is_file():
        return str(Path(env).resolve())
    root = Path(__file__).resolve().parent.parent
    for name in ("ffmpeg.exe", "ffmpeg"):
        p = root / "ffmpeg" / name
        if p.is_file():
            return str(p)
        p = root / name
        if p.is_file():
            return str(p)
    w = shutil.which("ffmpeg")
    return str(Path(w).resolve()) if w else None


def get_ffprobe_exe() -> Optional[str]:
    env = os.environ.get("FFPROBE_PATH")
    if env and Path(env).is_file():
        return str(Path(env).resolve())
    root = Path(__file__).resolve().parent.parent
    for name in ("ffprobe.exe", "ffprobe"):
        p = root / "ffmpeg" / name
        if p.is_file():
            return str(p)
    w = shutil.which("ffprobe")
    return str(Path(w).resolve()) if w else None


def get_duration_seconds(video_path: str) -> Optional[float]:
    ffprobe = get_ffprobe_exe()
    if not ffprobe:
        return None
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if r.returncode != 0:
            logger.warning("ffprobe 获取时长失败: video=%s code=%s", video_path, r.returncode)
            return None
        return float(r.stdout.strip())
    except (ValueError, OSError):
        logger.exception("ffprobe 获取时长异常: video=%s", video_path)
        return None


def extract_wav_16k_mono(video_path: str, wav_out: str, ffmpeg_exe: str) -> bool:
    try:
        r = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                video_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                wav_out,
            ],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if r.returncode != 0:
            logger.error("ffmpeg 抽取 WAV 失败: video=%s output=%s code=%s", video_path, wav_out, r.returncode)
        return r.returncode == 0
    except OSError:
        logger.exception("ffmpeg 抽取 WAV 异常: video=%s output=%s", video_path, wav_out)
        return False


def cut_video(
    video_path: str,
    start_sec: float,
    end_sec: float,
    out_path: str,
    ffmpeg_exe: str,
) -> bool:
    duration = max(0.01, end_sec - start_sec)
    try:
        logger.info("开始导出片段: input=%s start=%.3f end=%.3f output=%s", video_path, start_sec, end_sec, out_path)
        r = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                video_path,
                "-t",
                f"{duration:.3f}",
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                out_path,
            ],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if r.returncode == 0:
            logger.info("导出片段成功（copy）: output=%s", out_path)
            return True
        logger.warning("导出片段 copy 失败，尝试转码重试: output=%s code=%s", out_path, r.returncode)
        r2 = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                video_path,
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                out_path,
            ],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if r2.returncode == 0:
            logger.info("导出片段成功（reencode）: output=%s", out_path)
        else:
            logger.error("导出片段失败（reencode）: output=%s code=%s", out_path, r2.returncode)
        return r2.returncode == 0
    except OSError:
        logger.exception("导出片段异常: output=%s", out_path)
        return False


def concat_videos_reencode(
    paths: List[str],
    out_path: str,
    ffmpeg_exe: str,
) -> bool:
    if not paths:
        return False
    fd, list_path = tempfile.mkstemp(suffix=".txt", prefix="jianji_concat_")
    os.close(fd)
    try:
        with open(list_path, "w", encoding="utf-8") as f:
            for p in paths:
                ap = Path(p).resolve()
                s = str(ap).replace("'", "'\\''")
                f.write(f"file '{s}'\n")
        r = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                list_path,
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                out_path,
            ],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if r.returncode == 0:
            logger.info("合并导出成功: output=%s parts=%s", out_path, len(paths))
        else:
            logger.error("合并导出失败: output=%s code=%s", out_path, r.returncode)
        return r.returncode == 0
    except OSError:
        logger.exception("合并导出异常: output=%s", out_path)
        return False
    finally:
        try:
            os.remove(list_path)
        except OSError:
            pass
