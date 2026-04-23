"""转写：优先 faster-whisper（离线）；不可用时使用模拟段落。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _fmt_srt_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    ms = int(round((s - int(s)) * 1000))
    s_int = int(s)
    if ms >= 1000:
        ms = 0
        s_int += 1
    return f"{h:02d}:{m:02d}:{s_int:02d},{ms:03d}"


def _parse_srt_time(text: str) -> float:
    t = text.strip().replace(".", ",")
    hhmmss, sep, ms = t.partition(",")
    if not sep:
        raise ValueError(f"无效 SRT 时间: {text}")
    parts = hhmmss.split(":")
    if len(parts) != 3:
        raise ValueError(f"无效 SRT 时间: {text}")
    h = int(parts[0])
    m = int(parts[1])
    s = int(parts[2])
    ms_val = int(ms[:3].ljust(3, "0"))
    return float(h * 3600 + m * 60 + s) + (ms_val / 1000.0)


def segments_to_srt(segments: List[Segment]) -> str:
    lines: List[str] = []
    for i, seg in enumerate(segments, start=1):
        lines.append(str(i))
        lines.append(f"{_fmt_srt_time(seg.start)} --> {_fmt_srt_time(seg.end)}")
        lines.append(seg.text.replace("\r", "").strip() or " ")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def segments_to_txt_plain(segments: List[Segment]) -> str:
    return "\n".join(s.text for s in segments).strip() + ("\n" if segments else "")


def segments_to_txt_timed(segments: List[Segment]) -> str:
    lines = [f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text}" for seg in segments]
    return "\n".join(lines).strip() + ("\n" if segments else "")


_TIMED_TXT_LINE = re.compile(
    r"^\s*\[(?P<a>\d+(?:\.\d+)?)\s*s\s*[-–—]\s*(?P<b>\d+(?:\.\d+)?)\s*s\]\s*(?P<t>.*)\s*$"
)


def timed_txt_to_segments(text: str) -> List[Segment]:
    """解析本工具「导出 TXT（带时间）」格式：每行 ``[12.34s - 56.78s] 文本``。"""
    segments: List[Segment] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        m = _TIMED_TXT_LINE.match(line)
        if not m:
            continue
        start = float(m.group("a"))
        end = float(m.group("b"))
        if end <= start:
            continue
        t = (m.group("t") or "").strip() or " "
        segments.append(Segment(start=start, end=end, text=t))
    return segments


def srt_to_segments(srt_text: str) -> List[Segment]:
    blocks = [blk for blk in srt_text.replace("\r\n", "\n").replace("\r", "\n").split("\n\n") if blk.strip()]
    segments: List[Segment] = []
    for blk in blocks:
        lines = [ln for ln in blk.split("\n") if ln.strip()]
        if not lines:
            continue
        first = lines[0].strip()
        idx = 1 if first.isdigit() and len(lines) >= 2 else 0
        if idx >= len(lines):
            continue
        time_line = lines[idx].strip()
        if "-->" not in time_line:
            continue
        left, right = [p.strip() for p in time_line.split("-->", 1)]
        start = _parse_srt_time(left)
        end = _parse_srt_time(right.split(" ", 1)[0])
        if end <= start:
            continue
        text = "\n".join(lines[idx + 1 :]).strip()
        segments.append(Segment(start=start, end=end, text=text or " "))
    return segments


def mock_transcribe(duration_sec: Optional[float], on_log: Optional[Callable[[str], None]] = None) -> List[Segment]:
    if on_log:
        on_log("使用模拟转写（未安装 faster-whisper 或未指定有效模型目录）。")
    total = duration_sec if duration_sec and duration_sec > 0 else 120.0
    n = min(8, max(3, int(total / 15)))
    segs: List[Segment] = []
    step = total / n
    samples = [
        "这是演示字幕第一段，用于确认列表与时间轴展示是否正常。",
        "选中表格中的某一行，可跳转到对应时间并加入剪辑列表。",
        "若已安装 FFmpeg，可尝试导出单段或合并导出。",
        "安装 faster-whisper 并设置模型目录后，此处将显示真实离线转写结果。",
        "多选剪辑列表中的条目后，可一键合并导出为一个视频文件。",
        "可使用「文件」菜单保存项目，下次继续编辑剪辑列表。",
        "剪辑列表中的起止时间可直接双击修改以便微调。",
        "祝使用顺利。",
    ]
    for i in range(n):
        a = i * step
        b = min(total, (i + 1) * step - 0.05)
        if b <= a:
            b = a + 1.0
        text = samples[i % len(samples)]
        segs.append(Segment(start=a, end=b, text=text))
    return segs


def transcribe_with_faster_whisper(
    wav_path: str,
    model_dir: str,
    device: str = "cpu",
    compute_type: str = "int8",
    on_log: Optional[Callable[[str], None]] = None,
) -> List[Segment]:
    from faster_whisper import WhisperModel

    if on_log:
        on_log(f"加载模型: {model_dir} ({device}, {compute_type})")
    model = WhisperModel(model_dir, device=device, compute_type=compute_type)
    if on_log:
        on_log("开始推理…")
    segments_out: List[Segment] = []
    segs, _ = model.transcribe(wav_path, beam_size=5, vad_filter=True)
    for s in segs:
        segments_out.append(Segment(start=float(s.start), end=float(s.end), text=s.text.strip()))
    if on_log:
        on_log(f"完成，共 {len(segments_out)} 段。")
    return segments_out
