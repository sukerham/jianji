"""主窗口：预览、离线转写、剪辑列表、导出与项目文件。"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import QObject, QSettings, QThread, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from jianji import __version__
from jianji import ffmpeg_helper
from jianji import project_io
from jianji.transcribe_service import (
    Segment,
    mock_transcribe,
    srt_to_segments,
    timed_txt_to_segments,
    segments_to_srt,
    segments_to_txt_plain,
    segments_to_txt_timed,
    transcribe_with_faster_whisper,
)

logger = logging.getLogger(__name__)


def _coalesce_clip_intervals(sel: List[tuple]) -> List[Tuple[float, float]]:
    """Merge overlapping or touching [start, end) intervals (by time order)."""
    intervals: List[Tuple[float, float]] = []
    for item in sel:
        try:
            _row, a, b = item[0], float(item[1]), float(item[2])
        except (TypeError, ValueError, IndexError):
            continue
        if b <= a:
            continue
        intervals.append((a, b))
    if not intervals:
        return []
    intervals.sort(key=lambda t: t[0])
    eps = 1e-3
    merged: List[Tuple[float, float]] = []
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e + eps:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


class _TranscribeWorker(QObject):
    finished_ok = Signal(list)
    failed = Signal(str)
    log = Signal(str)

    def __init__(
        self,
        video_path: str,
        model_dir: Optional[str],
        device: str,
        compute_type: str,
    ):
        super().__init__()
        self.video_path = video_path
        self.model_dir = (model_dir or "").strip() or None
        self.device = device
        self.compute_type = compute_type

    @Slot()
    def run(self) -> None:
        try:
            logger.info(
                "开始转写任务: video=%s model_dir=%s device=%s compute_type=%s",
                self.video_path,
                self.model_dir,
                self.device,
                self.compute_type,
            )
            duration = ffmpeg_helper.get_duration_seconds(self.video_path)
            ffmpeg = ffmpeg_helper.get_ffmpeg_exe()

            if self.model_dir:
                try:
                    if not ffmpeg:
                        self.failed.emit(
                            "未找到 ffmpeg，无法从视频抽取音频。请将 ffmpeg.exe 放入项目 ffmpeg 目录或加入 PATH。"
                        )
                        return
                    fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="jianji_asr_")
                    os.close(fd)
                    self.log.emit("正在抽取 16kHz 单声道 WAV…")
                    ok = ffmpeg_helper.extract_wav_16k_mono(
                        self.video_path, wav_path, ffmpeg
                    )
                    if not ok:
                        self.failed.emit("ffmpeg 抽取音频失败。")
                        try:
                            os.remove(wav_path)
                        except OSError:
                            pass
                        return
                    try:
                        segs = transcribe_with_faster_whisper(
                            wav_path,
                            self.model_dir,
                            device=self.device,
                            compute_type=self.compute_type,
                            on_log=lambda m: self.log.emit(m),
                        )
                    finally:
                        try:
                            os.remove(wav_path)
                        except OSError:
                            pass
                    self.finished_ok.emit(segs)
                    logger.info("faster-whisper 转写完成: segments=%s", len(segs))
                    return
                except Exception as e:  # noqa: BLE001
                    logger.exception("faster-whisper 转写异常，回退模拟转写。")
                    self.log.emit(f"faster-whisper 失败，将回退模拟数据：{e}")

            segs = mock_transcribe(duration, on_log=lambda m: self.log.emit(m))
            self.finished_ok.emit(segs)
            logger.info("模拟转写完成: segments=%s", len(segs))
        except Exception as e:  # noqa: BLE001
            logger.exception("转写任务失败。")
            self.failed.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"剪辑切片助手 v{__version__}")
        self.resize(1200, 720)

        self._settings = QSettings()
        self._project_path: Optional[str] = None
        self._video_path: Optional[str] = None
        self._segments: List[Segment] = []
        self._thread: Optional[QThread] = None
        self._worker: Optional[_TranscribeWorker] = None

        self._player = QMediaPlayer()
        self._audio = QAudioOutput()
        self._player.setAudioOutput(self._audio)
        self._seeking_with_slider = False
        self._active_segment_row = -1

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        bar = QHBoxLayout()
        self.btn_open = QPushButton("打开视频…")
        self.btn_open.clicked.connect(self._on_open)
        bar.addWidget(self.btn_open)

        self.btn_transcribe = QPushButton("转写（离线）")
        self.btn_transcribe.clicked.connect(self._on_transcribe)
        self.btn_transcribe.setEnabled(False)
        bar.addWidget(self.btn_transcribe)

        self.btn_import_srt = QPushButton("导入 SRT / TXT…")
        self.btn_import_srt.clicked.connect(self._on_import_srt)
        self.btn_import_srt.setEnabled(False)
        bar.addWidget(self.btn_import_srt)

        self.chk_auto_reuse_srt = QCheckBox("自动复用同时长 SRT")
        self.chk_auto_reuse_srt.setChecked(True)
        self.chk_auto_reuse_srt.setToolTip(
            "开启后，点击“转写”会先尝试导入同目录、时长一致的历史 SRT 或带时间 TXT，匹配则跳过转写。"
        )
        bar.addWidget(self.chk_auto_reuse_srt)
        self._lbl_auto_reuse_status = QLabel()
        self.chk_auto_reuse_srt.stateChanged.connect(self._update_auto_reuse_status_bar)

        bar.addWidget(QLabel("Whisper 模型目录:"))
        self.edit_model = QLineEdit()
        self.edit_model.setPlaceholderText("本地 CTranslate2 模型目录；留空则使用模拟段落")
        bar.addWidget(self.edit_model, stretch=1)
        self.btn_model_browse = QPushButton("浏览…")
        self.btn_model_browse.clicked.connect(self._on_browse_model)
        bar.addWidget(self.btn_model_browse)

        bar.addWidget(QLabel("设备:"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(["cpu", "cuda"])
        bar.addWidget(self.combo_device)

        bar.addWidget(QLabel("精度:"))
        self.combo_compute = QComboBox()
        self.combo_compute.addItems(["int8", "float16", "float32"])
        bar.addWidget(self.combo_compute)

        root.addLayout(bar)

        split = QSplitter(Qt.Horizontal)
        root.addWidget(split, stretch=1)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)

        prev_box = QGroupBox("预览")
        pv = QVBoxLayout(prev_box)
        self.video_widget = QVideoWidget()
        self._player.setVideoOutput(self.video_widget)
        pv.addWidget(self.video_widget, stretch=1)

        self.slider_progress = QSlider(Qt.Horizontal)
        self.slider_progress.setRange(0, 0)
        self.slider_progress.setEnabled(False)
        self.slider_progress.setMinimumHeight(28)
        self.slider_progress.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.slider_progress.setToolTip("拖动跳转播放位置")
        self.slider_progress.sliderPressed.connect(self._on_progress_slider_pressed)
        self.slider_progress.sliderReleased.connect(self._on_progress_slider_released)
        self.slider_progress.sliderMoved.connect(self._on_progress_slider_moved)
        pv.addWidget(self.slider_progress)

        ctrl = QHBoxLayout()
        self.btn_play = QPushButton("播放 / 暂停")
        self.btn_play.clicked.connect(self._toggle_play)
        ctrl.addWidget(self.btn_play)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setMinimumWidth(120)
        ctrl.addWidget(self.lbl_time)
        ctrl.addStretch()

        ctrl.addWidget(QLabel("音量"))
        self.slider_volume = QSlider(Qt.Horizontal)
        self.slider_volume.setRange(0, 100)
        self.slider_volume.setFixedWidth(90)
        self.slider_volume.setToolTip("拖动调节音量")
        self.slider_volume.valueChanged.connect(self._on_volume_slider_changed)
        ctrl.addWidget(self.slider_volume)

        self.btn_vol_down = QPushButton("−")
        self.btn_vol_down.setFixedWidth(28)
        self.btn_vol_down.setToolTip("降低音量")
        self.btn_vol_down.clicked.connect(self._on_volume_down)
        ctrl.addWidget(self.btn_vol_down)

        self.btn_vol_up = QPushButton("+")
        self.btn_vol_up.setFixedWidth(28)
        self.btn_vol_up.setToolTip("提高音量")
        self.btn_vol_up.clicked.connect(self._on_volume_up)
        ctrl.addWidget(self.btn_vol_up)

        self.btn_mute = QPushButton("静音")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setToolTip("静音 / 取消静音")
        self.btn_mute.toggled.connect(self._on_mute_toggled)
        ctrl.addWidget(self.btn_mute)

        pv.addLayout(ctrl)
        lv.addWidget(prev_box, stretch=2)

        export_bar = QHBoxLayout()
        self.btn_export_srt = QPushButton("导出 SRT")
        self.btn_export_srt.clicked.connect(lambda: self._export_transcript("srt"))
        self.btn_export_txt = QPushButton("导出 TXT")
        self.btn_export_txt.clicked.connect(lambda: self._export_transcript("txt"))
        self.btn_export_timed = QPushButton("导出 TXT（带时间）")
        self.btn_export_timed.clicked.connect(lambda: self._export_transcript("timed"))
        export_bar.addWidget(self.btn_export_srt)
        export_bar.addWidget(self.btn_export_txt)
        export_bar.addWidget(self.btn_export_timed)
        lv.addLayout(export_bar)

        split.addWidget(left)

        right_split = QSplitter(Qt.Vertical)
        seg_box = QGroupBox("转写段落（双击跳转起点；可多选加入剪辑）")
        sg = QVBoxLayout(seg_box)
        seg_search = QHBoxLayout()
        seg_search.addWidget(QLabel("搜索:"))
        self.edit_seg_search = QLineEdit()
        self.edit_seg_search.setPlaceholderText("按文本筛选显示的行…")
        self.edit_seg_search.setClearButtonEnabled(True)
        self.edit_seg_search.textChanged.connect(self._on_seg_search_text_changed)
        seg_search.addWidget(self.edit_seg_search, stretch=1)
        self.chk_follow_segment = QCheckBox("播放时自动跟随文本")
        self.chk_follow_segment.setChecked(True)
        self.chk_follow_segment.setToolTip("开启后，视频播放时会自动定位到对应的转写段落。")
        self.chk_follow_segment.toggled.connect(self._on_follow_segment_toggled)
        seg_search.addWidget(self.chk_follow_segment)
        sg.addLayout(seg_search)

        self.table_seg = QTableWidget(0, 3)
        self.table_seg.setHorizontalHeaderLabels(["开始(s)", "结束(s)", "文本"])
        self.table_seg.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table_seg.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_seg.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table_seg.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_seg.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table_seg.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_seg.doubleClicked.connect(self._on_seg_double_click)
        sg.addWidget(self.table_seg)

        seg_btn = QHBoxLayout()
        self.btn_add_clip = QPushButton("将选中段落加入剪辑列表")
        self.btn_add_clip.setToolTip("支持 Ctrl/Shift 多选表格行，一次性加入多段到剪辑列表。")
        self.btn_add_clip.clicked.connect(self._on_add_clip)
        seg_btn.addWidget(self.btn_add_clip)
        seg_btn.addStretch()
        sg.addLayout(seg_btn)
        right_split.addWidget(seg_box)

        clip_box = QGroupBox("剪辑列表（可多选；起止可编辑）")
        cg = QVBoxLayout(clip_box)
        self.table_clip = QTableWidget(0, 3)
        self.table_clip.setHorizontalHeaderLabels(["起点(s)", "终点(s)", "说明"])
        self.table_clip.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table_clip.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_clip.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table_clip.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_clip.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table_clip.setEditTriggers(
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.SelectedClicked
        )
        cg.addWidget(self.table_clip)

        clip_btn = QHBoxLayout()
        self.btn_remove_clip = QPushButton("删除选中")
        self.btn_remove_clip.clicked.connect(self._on_remove_clips)
        self.btn_export_one = QPushButton("导出单段")
        self.btn_export_one.clicked.connect(self._on_export_selected_clip)
        self.btn_merge = QPushButton("合并导出所选")
        self.btn_merge.clicked.connect(self._on_merge_export)
        clip_btn.addWidget(self.btn_remove_clip)
        clip_btn.addWidget(self.btn_export_one)
        clip_btn.addWidget(self.btn_merge)
        clip_btn.addStretch()
        cg.addLayout(clip_btn)
        right_split.addWidget(clip_box)

        log_box = QGroupBox("日志")
        lg = QVBoxLayout(log_box)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        lg.addWidget(self.log)
        right_split.addWidget(log_box)

        split.addWidget(right_split)
        split.setSizes([520, 660])

        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)

        self._build_menu()
        self._restore_settings()
        self.statusBar().addPermanentWidget(self._lbl_auto_reuse_status)
        self._update_auto_reuse_status_bar()
        self._log("将 ffmpeg/ffprobe 放入项目下 ffmpeg 目录，或加入系统 PATH。")
        ff = ffmpeg_helper.get_ffmpeg_exe()
        self.statusBar().showMessage(f"ffmpeg: {ff or '未检测到'}", 0)
        self._log(f"ffmpeg: {ff or '未检测到'}")
        logger.info("主窗口已初始化。")

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        act_open = QAction("打开视频…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._on_open)
        file_menu.addAction(act_open)

        act_import_srt = QAction("导入 SRT / TXT…", self)
        act_import_srt.setShortcut("Ctrl+I")
        act_import_srt.triggered.connect(self._on_import_srt)
        file_menu.addAction(act_import_srt)

        act_save_proj = QAction("保存项目…", self)
        act_save_proj.setShortcut("Ctrl+S")
        act_save_proj.triggered.connect(self._on_save_project)
        file_menu.addAction(act_save_proj)

        act_open_proj = QAction("打开项目…", self)
        act_open_proj.setShortcut("Ctrl+Shift+O")
        act_open_proj.triggered.connect(self._on_open_project)
        file_menu.addAction(act_open_proj)

        file_menu.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        help_menu = self.menuBar().addMenu("帮助")
        act_about = QAction("关于", self)
        act_about.triggered.connect(self._on_about)
        help_menu.addAction(act_about)

    def _restore_settings(self) -> None:
        g = self._settings.value("geometry")
        if g is not None:
            self.restoreGeometry(g)
        m = self._settings.value("model_dir", "", str)
        if m:
            self.edit_model.setText(m)
        d = self._settings.value("device", "cpu", str)
        i = self.combo_device.findText(d)
        if i >= 0:
            self.combo_device.setCurrentIndex(i)
        c = self._settings.value("compute_type", "int8", str)
        j = self.combo_compute.findText(c)
        if j >= 0:
            self.combo_compute.setCurrentIndex(j)
        vol = int(self._settings.value("preview_volume", 80, int))
        vol = max(0, min(100, vol))
        self.slider_volume.blockSignals(True)
        self.slider_volume.setValue(vol)
        self.slider_volume.blockSignals(False)
        self._audio.setVolume(vol / 100.0)
        auto_reuse = self._settings.value("auto_reuse_srt", True, bool)
        self.chk_auto_reuse_srt.setChecked(bool(auto_reuse))
        follow_segment = self._settings.value("follow_segment_enabled", True, bool)
        self.chk_follow_segment.setChecked(bool(follow_segment))

    def _save_settings(self) -> None:
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("model_dir", self.edit_model.text().strip())
        self._settings.setValue("device", self.combo_device.currentText())
        self._settings.setValue("compute_type", self.combo_compute.currentText())
        self._settings.setValue("preview_volume", self.slider_volume.value())
        self._settings.setValue("auto_reuse_srt", self.chk_auto_reuse_srt.isChecked())
        self._settings.setValue("follow_segment_enabled", self.chk_follow_segment.isChecked())

    def _update_auto_reuse_status_bar(self) -> None:
        on = self.chk_auto_reuse_srt.isChecked()
        self._lbl_auto_reuse_status.setText(
            "自动复用同时长 SRT：开" if on else "自动复用同时长 SRT：关"
        )
        self._lbl_auto_reuse_status.setToolTip(
            "开启时，点击「转写」会先在同目录查找与视频时长一致的 SRT 或带时间 TXT，匹配则直接导入。"
            if on
            else "已关闭：点击「转写」将始终执行转写（仍可用「导入 SRT / TXT…」手动载入）。"
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_settings()
        t = self._thread
        if t is not None:
            try:
                if t.isRunning():
                    self._log("等待转写任务结束后再关闭…")
                    t.wait(300_000)
            except RuntimeError:
                self._thread = None
                self._worker = None
        event.accept()

    def _last_video_dir(self) -> str:
        d = self._settings.value("last_video_dir", "", str)
        return d if d and Path(d).is_dir() else ""

    def _set_last_video_dir(self, file_path: str) -> None:
        self._settings.setValue("last_video_dir", str(Path(file_path).parent))

    def _on_browse_model(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择 Whisper 模型目录", self.edit_model.text().strip() or "")
        if d:
            self.edit_model.setText(d)

    def _toggle_play(self) -> None:
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _on_progress_slider_pressed(self) -> None:
        self._seeking_with_slider = True

    def _on_progress_slider_moved(self, value: int) -> None:
        if self._seeking_with_slider:
            self._player.setPosition(value)

    def _on_progress_slider_released(self) -> None:
        self._player.setPosition(self.slider_progress.value())
        self._seeking_with_slider = False

    def _on_volume_slider_changed(self, value: int) -> None:
        self._audio.setVolume(value / 100.0)
        if value > 0 and self.btn_mute.isChecked():
            self.btn_mute.blockSignals(True)
            self.btn_mute.setChecked(False)
            self.btn_mute.blockSignals(False)
            self._audio.setMuted(False)
            self.btn_mute.setText("静音")

    def _on_volume_down(self) -> None:
        self.slider_volume.setValue(max(0, self.slider_volume.value() - 5))

    def _on_volume_up(self) -> None:
        self.slider_volume.setValue(min(100, self.slider_volume.value() + 5))

    def _on_mute_toggled(self, on: bool) -> None:
        self._audio.setMuted(on)
        self.btn_mute.setText("取消静音" if on else "静音")

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "关于",
            f"<b>剪辑切片助手</b> v{__version__}<br><br>"
            "离线转写（faster-whisper 可选）、按段落剪辑、多段合并导出。<br>"
            "需要本机 FFmpeg。",
        )

    def _log(self, msg: str, level: int = logging.INFO) -> None:
        self.log.append(msg)
        logger.log(level, msg)

    def _clips_from_table(self) -> List[Tuple[float, float, str]]:
        out: List[Tuple[float, float, str]] = []
        for row in range(self.table_clip.rowCount()):
            try:
                it0 = self.table_clip.item(row, 0)
                it1 = self.table_clip.item(row, 1)
                it2 = self.table_clip.item(row, 2)
                a = float(it0.text()) if it0 else 0.0
                b = float(it1.text()) if it1 else 0.0
                lab = it2.text() if it2 else ""
            except (TypeError, ValueError, AttributeError):
                continue
            out.append((a, b, lab))
        return out

    def _fill_clip_table(self, clips: List[Tuple[float, float, str]]) -> None:
        self.table_clip.setRowCount(0)
        for a, b, lab in clips:
            r = self.table_clip.rowCount()
            self.table_clip.insertRow(r)
            self.table_clip.setItem(r, 0, QTableWidgetItem(f"{a:.3f}"))
            self.table_clip.setItem(r, 1, QTableWidgetItem(f"{b:.3f}"))
            self.table_clip.setItem(r, 2, QTableWidgetItem(lab))

    def _on_save_project(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存项目",
            self._project_path or str(Path.home() / "untitled.jianji.json"),
            "剪辑项目 (*.jianji.json);;JSON (*.json)",
        )
        if not path:
            return
        try:
            project_io.save_project(
                path,
                self._video_path,
                self.edit_model.text().strip(),
                self.combo_device.currentText(),
                self.combo_compute.currentText(),
                self._segments,
                self._clips_from_table(),
            )
            self._project_path = path
            self._log(f"已保存项目: {path}")
        except OSError as e:
            logger.exception("保存项目失败: %s", path)
            QMessageBox.critical(self, "保存项目", str(e))

    def _on_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开项目",
            "",
            "剪辑项目 (*.jianji.json);;JSON (*.json);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            vp, model_dir, device, compute_type, segments, clips = project_io.load_project(path)
        except (OSError, ValueError, KeyError) as e:
            logger.exception("打开项目失败: %s", path)
            QMessageBox.critical(self, "打开项目", str(e))
            return
        self._project_path = path
        self.edit_model.setText(model_dir)
        di = self.combo_device.findText(device)
        if di >= 0:
            self.combo_device.setCurrentIndex(di)
        ci = self.combo_compute.findText(compute_type)
        if ci >= 0:
            self.combo_compute.setCurrentIndex(ci)
        self._segments = segments
        self._fill_segment_table()
        self._fill_clip_table(clips)
        if vp and Path(vp).is_file():
            self._video_path = vp
            self._player.setSource(QUrl.fromLocalFile(vp))
            self.btn_transcribe.setEnabled(True)
            self.btn_import_srt.setEnabled(True)
            self._log(f"已打开项目: {path}（视频: {vp}）")
        else:
            self._video_path = None
            self.btn_transcribe.setEnabled(False)
            self.btn_import_srt.setEnabled(False)
            self._player.setSource(QUrl())
            self._log(f"已打开项目: {path}（视频路径无效，请重新打开视频）")

    def _on_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            self._last_video_dir(),
            "视频文件 (*.mp4 *.mkv *.mov *.avi *.webm);;所有文件 (*.*)",
        )
        if not path:
            return
        self._set_last_video_dir(path)
        self._video_path = path
        self._player.setSource(QUrl.fromLocalFile(path))
        self.btn_transcribe.setEnabled(True)
        self.btn_import_srt.setEnabled(True)
        self._segments.clear()
        self._fill_segment_table()
        self.table_clip.setRowCount(0)
        self._project_path = None
        self._log(f"已打开: {path}")

    def _decode_text_file(self, path: Path) -> str:
        last_error: Optional[Exception] = None
        for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
            try:
                return path.read_text(encoding=enc)
            except UnicodeDecodeError as e:
                last_error = e
        if last_error:
            raise last_error
        return path.read_text(encoding="utf-8")

    def _load_transcript_segments(self, path: Path, show_error: bool) -> Optional[List[Segment]]:
        title = "导入转写"
        try:
            text = self._decode_text_file(path)
        except OSError as e:
            if show_error:
                QMessageBox.critical(self, title, f"读取失败：{e}")
            return None
        suf = path.suffix.lower()
        segs: List[Segment] = []
        try:
            if suf == ".srt":
                segs = srt_to_segments(text)
            elif suf == ".txt":
                segs = timed_txt_to_segments(text)
                if not segs:
                    segs = srt_to_segments(text)
            else:
                segs = srt_to_segments(text)
                if not segs:
                    segs = timed_txt_to_segments(text)
        except (UnicodeDecodeError, ValueError) as e:
            if show_error:
                QMessageBox.critical(self, title, f"解析失败：{e}")
            return None
        if not segs:
            if show_error:
                QMessageBox.warning(
                    self,
                    title,
                    "未解析到有效段落。\n"
                    "支持：SRT，或与「导出 TXT（带时间）」相同的每行格式 [开始s - 结束s] 文本。",
                )
            return None
        return segs

    def _segments_total_end(self, segs: List[Segment]) -> float:
        return max((seg.end for seg in segs), default=0.0)

    def _is_duration_match(self, segs: List[Segment], video_duration: Optional[float]) -> bool:
        if not segs or not video_duration or video_duration <= 0:
            return False
        srt_end = self._segments_total_end(segs)
        tolerance = max(0.8, min(2.0, video_duration * 0.01))
        return abs(srt_end - video_duration) <= tolerance

    def _on_import_srt(self) -> None:
        if not self._video_path:
            QMessageBox.information(self, "导入转写", "请先打开视频。")
            return
        default = str(Path(self._video_path).with_suffix(".srt"))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "导入转写",
            default,
            "转写 (*.srt *.txt);;SRT (*.srt);;TXT 带时间 (*.txt);;所有文件 (*.*)",
        )
        if not path:
            return
        p = Path(path)
        segs = self._load_transcript_segments(p, show_error=True)
        if not segs:
            return
        duration = ffmpeg_helper.get_duration_seconds(self._video_path)
        if duration and not self._is_duration_match(segs, duration):
            file_end = self._segments_total_end(segs)
            btn = QMessageBox.question(
                self,
                "导入转写",
                f"检测到时长不一致：视频约 {duration:.2f}s，文件约 {file_end:.2f}s。\n是否仍然导入？",
            )
            if btn != QMessageBox.StandardButton.Yes:
                return
        self._segments = segs
        self._fill_segment_table()
        self._log(f"已导入转写: {path}（共 {len(segs)} 段）")

    def _find_reusable_srt(self, video_path: str, video_duration: Optional[float]) -> Optional[Tuple[Path, List[Segment]]]:
        if not video_duration or video_duration <= 0:
            return None
        video = Path(video_path)
        seen: set[Path] = set()
        candidates: List[Path] = []

        def add(p: Path) -> None:
            if not p.is_file():
                return
            key = p.resolve()
            if key in seen:
                return
            seen.add(key)
            candidates.append(p)

        add(video.with_suffix(".srt"))
        add(video.with_suffix(".txt"))
        for p in sorted(video.parent.glob("*.srt")):
            add(p)
        for p in sorted(video.parent.glob("*.txt")):
            add(p)
        for p in candidates:
            segs = self._load_transcript_segments(p, show_error=False)
            if segs and self._is_duration_match(segs, video_duration):
                return p, segs
        return None

    def _transcribe_thread_busy(self) -> bool:
        t = self._thread
        if t is None:
            return False
        try:
            return t.isRunning()
        except RuntimeError:
            self._thread = None
            self._worker = None
            return False

    @Slot()
    def _on_transcribe_thread_finished(self) -> None:
        self.btn_transcribe.setEnabled(True)
        thr = self._thread
        self._thread = None
        self._worker = None
        if thr is not None:
            thr.deleteLater()

    def _on_transcribe(self) -> None:
        if not self._video_path:
            return
        if self._transcribe_thread_busy():
            QMessageBox.information(self, "转写", "转写正在进行中。")
            return
        if self.chk_auto_reuse_srt.isChecked():
            duration = ffmpeg_helper.get_duration_seconds(self._video_path)
            reused = self._find_reusable_srt(self._video_path, duration)
            if reused:
                transcript_path, segs = reused
                self._segments = segs
                self._fill_segment_table()
                self._log(f"检测到同时长转写文件，已直接导入: {transcript_path}")
                QMessageBox.information(self, "转写", "已复用历史转写文件，跳过重新转写。")
                return
        self.btn_transcribe.setEnabled(False)
        model = self.edit_model.text().strip() or None
        if model and not Path(model).is_dir():
            QMessageBox.warning(self, "模型路径", "模型目录不存在，将使用模拟转写。")
            model = None
            self._log("模型目录不存在，已回退为模拟转写。", logging.WARNING)

        self._thread = QThread()
        self._worker = _TranscribeWorker(
            self._video_path,
            model,
            self.combo_device.currentText(),
            self.combo_compute.currentText(),
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished_ok.connect(self._on_transcribe_done)
        self._worker.failed.connect(self._on_transcribe_err)
        self._worker.log.connect(self._log)
        self._worker.finished_ok.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._worker.failed.connect(self._worker.deleteLater)
        self._worker.finished_ok.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_transcribe_thread_finished)
        self._thread.start()
        self._log("转写任务已启动。")

    @Slot(list)
    def _on_transcribe_done(self, segs: list) -> None:
        self._segments = segs
        self._fill_segment_table()
        self._log("转写完成。")

    @Slot(str)
    def _on_transcribe_err(self, msg: str) -> None:
        QMessageBox.critical(self, "转写失败", msg)
        self._log(f"错误: {msg}", logging.ERROR)

    def _fill_segment_table(self) -> None:
        self.table_seg.setRowCount(0)
        for seg in self._segments:
            r = self.table_seg.rowCount()
            self.table_seg.insertRow(r)
            self.table_seg.setItem(r, 0, QTableWidgetItem(f"{seg.start:.3f}"))
            self.table_seg.setItem(r, 1, QTableWidgetItem(f"{seg.end:.3f}"))
            self.table_seg.setItem(r, 2, QTableWidgetItem(seg.text))
        self._active_segment_row = -1
        self.table_seg.clearSelection()
        self._apply_segment_text_filter()

    def _apply_segment_text_filter(self) -> None:
        needle = self.edit_seg_search.text().strip().casefold()
        for row in range(self.table_seg.rowCount()):
            it = self.table_seg.item(row, 2)
            txt = (it.text() if it else "").casefold()
            self.table_seg.setRowHidden(row, bool(needle) and needle not in txt)

    def _on_seg_search_text_changed(self, _text: str) -> None:
        self._apply_segment_text_filter()

    def _selected_segment(self) -> Optional[Segment]:
        rows = self.table_seg.selectionModel().selectedRows()
        if not rows:
            return None
        row = rows[0].row()
        if row < 0 or row >= len(self._segments):
            return None
        return self._segments[row]

    def _selected_segment_rows(self) -> List[int]:
        rows = sorted({idx.row() for idx in self.table_seg.selectionModel().selectedRows()})
        return [r for r in rows if 0 <= r < len(self._segments)]

    def _on_seg_double_click(self) -> None:
        seg = self._selected_segment()
        if not seg:
            return
        self._player.setPosition(int(seg.start * 1000))

    def _on_follow_segment_toggled(self, on: bool) -> None:
        if not on:
            return
        self._follow_segment_row(self._player.position())

    def _find_segment_row_by_position(self, pos_sec: float) -> int:
        if not self._segments:
            return -1
        if pos_sec < 0:
            return -1

        row = self._active_segment_row
        if 0 <= row < len(self._segments):
            seg = self._segments[row]
            if seg.start <= pos_sec < seg.end:
                return row
            if pos_sec >= seg.end:
                i = row + 1
                while i < len(self._segments):
                    nxt = self._segments[i]
                    if nxt.start <= pos_sec < nxt.end:
                        return i
                    if pos_sec < nxt.start:
                        break
                    i += 1
            else:
                i = row - 1
                while i >= 0:
                    prev = self._segments[i]
                    if prev.start <= pos_sec < prev.end:
                        return i
                    if pos_sec >= prev.end:
                        break
                    i -= 1

        for i, seg in enumerate(self._segments):
            if seg.start <= pos_sec < seg.end:
                return i
            if pos_sec < seg.start:
                break
        return -1

    def _follow_segment_row(self, pos_ms: int) -> None:
        row = self._find_segment_row_by_position(pos_ms / 1000.0)
        if row == self._active_segment_row:
            return

        self._active_segment_row = row
        if row < 0:
            self.table_seg.clearSelection()
            return
        if self.table_seg.isRowHidden(row):
            return

        self.table_seg.selectRow(row)
        item = self.table_seg.item(row, 2) or self.table_seg.item(row, 0)
        if item is not None:
            self.table_seg.scrollToItem(item, QAbstractItemView.PositionAtCenter)

    def _on_add_clip(self) -> None:
        row_indices = self._selected_segment_rows()
        if not row_indices:
            QMessageBox.information(self, "剪辑", "请先在转写表格中选中一行或多行（Ctrl/Shift 多选）。")
            return
        for row in row_indices:
            seg = self._segments[row]
            r = self.table_clip.rowCount()
            self.table_clip.insertRow(r)
            self.table_clip.setItem(r, 0, QTableWidgetItem(f"{seg.start:.3f}"))
            self.table_clip.setItem(r, 1, QTableWidgetItem(f"{seg.end:.3f}"))
            label = seg.text[:40] + ("…" if len(seg.text) > 40 else "")
            self.table_clip.setItem(r, 2, QTableWidgetItem(label))

    def _on_remove_clips(self) -> None:
        rows = sorted({i.row() for i in self.table_clip.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            self.table_clip.removeRow(row)

    def _clip_rows_selected(self) -> List[tuple]:
        rows = sorted({i.row() for i in self.table_clip.selectionModel().selectedRows()})
        out: List[tuple] = []
        for row in rows:
            try:
                a = float(self.table_clip.item(row, 0).text())
                b = float(self.table_clip.item(row, 1).text())
            except (TypeError, ValueError, AttributeError):
                continue
            out.append((row, a, b))
        return out

    def _on_export_selected_clip(self) -> None:
        if not self._video_path:
            QMessageBox.warning(self, "导出", "请先打开视频。")
            return
        sel = self._clip_rows_selected()
        if len(sel) != 1:
            QMessageBox.information(self, "导出", "请在剪辑列表中单选一行。")
            return
        _, a, b = sel[0]
        if b <= a:
            QMessageBox.warning(self, "导出", "终点必须大于起点。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出视频片段",
            str(Path.home() / "clip_export.mp4"),
            "MP4 (*.mp4)",
        )
        if not path:
            return
        ff = ffmpeg_helper.get_ffmpeg_exe()
        if not ff:
            logger.error("导出单段失败：未找到 ffmpeg。")
            QMessageBox.critical(self, "导出", "未找到 ffmpeg。")
            return
        ok = ffmpeg_helper.cut_video(self._video_path, a, b, path, ff)
        if ok:
            self._log(f"已导出片段: {path}")
            QMessageBox.information(self, "导出", "导出成功。")
        else:
            logger.error("导出单段失败: path=%s start=%.3f end=%.3f", path, a, b)
            QMessageBox.critical(self, "导出", "ffmpeg 导出失败。")

    def _on_merge_export(self) -> None:
        if not self._video_path:
            QMessageBox.warning(self, "合并", "请先打开视频。")
            return
        sel = self._clip_rows_selected()
        if len(sel) < 2:
            QMessageBox.information(self, "合并", "请在剪辑列表中多选至少两行。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "合并导出",
            str(Path.home() / "merged_export.mp4"),
            "MP4 (*.mp4)",
        )
        if not path:
            return
        ff = ffmpeg_helper.get_ffmpeg_exe()
        if not ff:
            logger.error("合并导出失败：未找到 ffmpeg。")
            QMessageBox.critical(self, "合并", "未找到 ffmpeg。")
            return
        coalesced = _coalesce_clip_intervals(sel)
        if not coalesced:
            QMessageBox.warning(self, "合并", "没有有效的起止时间区间。")
            return
        tmpdir = tempfile.mkdtemp(prefix="jianji_merge_")
        try:
            part_paths: List[str] = []
            for idx, (a, b) in enumerate(coalesced):
                if b <= a:
                    QMessageBox.warning(self, "合并", f"跳过非法区间: {a} - {b}")
                    continue
                part = str(Path(tmpdir) / f"part_{idx:03d}.mp4")
                if not ffmpeg_helper.cut_video(self._video_path, a, b, part, ff):
                    logger.error("合并导出切分失败: start=%.3f end=%.3f", a, b)
                    QMessageBox.critical(self, "合并", f"切分失败: {a}-{b}")
                    return
                part_paths.append(part)
            if not part_paths:
                QMessageBox.warning(self, "合并", "没有可导出的片段。")
                return
            if len(part_paths) == 1:
                try:
                    shutil.copyfile(part_paths[0], path)
                    ok = True
                except OSError:
                    logger.exception("合并导出复制单段失败: output=%s", path)
                    ok = False
            else:
                ok = ffmpeg_helper.concat_videos_reencode(part_paths, path, ff)
            if ok:
                self._log(f"已合并导出: {path}")
                QMessageBox.information(self, "合并", "合并导出成功。")
            else:
                logger.error("合并导出失败: output=%s", path)
                QMessageBox.critical(self, "合并", "ffmpeg 合并失败。")
        finally:
            for p in Path(tmpdir).glob("*"):
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                Path(tmpdir).rmdir()
            except OSError:
                pass

    def _export_transcript(self, kind: str) -> None:
        if not self._segments:
            QMessageBox.information(self, "导出", "没有可导出的转写内容。")
            return
        if kind == "srt":
            filt = "字幕 (*.srt)"
            default = str(Path.home() / "transcript.srt")
            data = segments_to_srt(self._segments)
        elif kind == "txt":
            filt = "文本 (*.txt)"
            default = str(Path.home() / "transcript.txt")
            data = segments_to_txt_plain(self._segments)
        else:
            filt = "文本 (*.txt)"
            default = str(Path.home() / "transcript_timed.txt")
            data = segments_to_txt_timed(self._segments)
        path, _ = QFileDialog.getSaveFileName(self, "导出转写", default, filt)
        if not path:
            return
        try:
            Path(path).write_text(data, encoding="utf-8")
            self._log(f"已导出转写: {path}")
        except OSError:
            logger.exception("导出转写失败: path=%s kind=%s", path, kind)
            QMessageBox.critical(self, "导出", "写入文件失败，请检查路径权限。")

    @Slot(int)
    def _on_position(self, pos_ms: int) -> None:
        dur_ms = self._player.duration()
        if dur_ms > 0:
            self.lbl_time.setText(
                f"{pos_ms // 1000 // 60:02d}:{(pos_ms // 1000) % 60:02d} / "
                f"{dur_ms // 1000 // 60:02d}:{(dur_ms // 1000) % 60:02d}"
            )
        else:
            self.lbl_time.setText(f"{pos_ms // 1000 // 60:02d}:{(pos_ms // 1000) % 60:02d} / --:--")

        if not self._seeking_with_slider and self.slider_progress.maximum() > 0:
            self.slider_progress.blockSignals(True)
            self.slider_progress.setValue(min(pos_ms, self.slider_progress.maximum()))
            self.slider_progress.blockSignals(False)

        if (
            self.chk_follow_segment.isChecked()
            and self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        ):
            self._follow_segment_row(pos_ms)

    @Slot(int)
    def _on_duration(self, dur_ms: int) -> None:
        pos_ms = self._player.position()
        self.lbl_time.setText(
            f"{pos_ms // 1000 // 60:02d}:{(pos_ms // 1000) % 60:02d} / "
            f"{dur_ms // 1000 // 60:02d}:{(dur_ms // 1000) % 60:02d}"
        )
        self.slider_progress.setMaximum(max(0, dur_ms))
        self.slider_progress.setEnabled(dur_ms > 0)
        if dur_ms > 0 and not self._seeking_with_slider:
            self.slider_progress.blockSignals(True)
            self.slider_progress.setValue(min(pos_ms, dur_ms))
            self.slider_progress.blockSignals(False)
