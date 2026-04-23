"""应用日志与全局异常捕获。"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from PySide6.QtCore import QtMsgType, qInstallMessageHandler

_LOGGER_NAME = "jianji"
_MAX_BYTES = 2 * 1024 * 1024
_BACKUP_COUNT = 5
_fault_log_file: TextIO | None = None
_old_qt_handler = None


def get_log_dir() -> Path:
    """返回日志目录。"""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "Jianji" / "logs"
    return Path(tempfile.gettempdir()) / "jianji" / "logs"


def setup_logging() -> Path:
    """初始化文件日志并返回主日志路径。"""
    log_dir = get_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "app.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(threadName)s | %(message)s"
    )

    fh = RotatingFileHandler(
        log_path,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    root.addHandler(sh)

    logging.captureWarnings(True)
    logger = logging.getLogger(_LOGGER_NAME)
    logger.info("日志系统已初始化: %s", log_path)
    return log_path


def install_exception_hooks() -> None:
    """安装未捕获异常处理器。"""
    logger = logging.getLogger(_LOGGER_NAME)

    def _handle_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical("捕获到未处理异常。", exc_info=(exc_type, exc_value, exc_tb))

    sys.excepthook = _handle_exception

    if hasattr(threading, "excepthook"):
        _old_thread_hook = threading.excepthook

        def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
            logger.critical(
                "线程未处理异常: thread=%s",
                getattr(args.thread, "name", "unknown"),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
            _old_thread_hook(args)

        threading.excepthook = _thread_excepthook

    _install_fault_handler()
    logger.info("全局异常捕获已安装。")


def install_qt_message_handler() -> None:
    """将 Qt 警告/错误重定向到 Python 日志。"""
    logger = logging.getLogger(_LOGGER_NAME)
    global _old_qt_handler

    def _handler(msg_type, _context, message) -> None:
        if msg_type == QtMsgType.QtDebugMsg:
            logger.debug("QtDebug: %s", message)
        elif msg_type == QtMsgType.QtInfoMsg:
            logger.info("QtInfo: %s", message)
        elif msg_type == QtMsgType.QtWarningMsg:
            logger.warning("QtWarning: %s", message)
        elif msg_type == QtMsgType.QtCriticalMsg:
            logger.error("QtCritical: %s", message)
        elif msg_type == QtMsgType.QtFatalMsg:
            logger.critical("QtFatal: %s", message)
        else:
            logger.info("QtMessage(%s): %s", msg_type, message)

    _old_qt_handler = qInstallMessageHandler(_handler)
    logger.info("Qt 消息处理器已安装。")


def _install_fault_handler() -> None:
    """启用 faulthandler 记录底层崩溃信息（如段错误）。"""
    logger = logging.getLogger(_LOGGER_NAME)
    global _fault_log_file

    try:
        import faulthandler

        log_dir = get_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        fault_path = log_dir / "fault.log"
        _fault_log_file = open(fault_path, "a", encoding="utf-8")
        faulthandler.enable(file=_fault_log_file, all_threads=True)
        logger.info("faulthandler 已启用: %s", fault_path)
    except Exception:  # noqa: BLE001
        logger.exception("启用 faulthandler 失败。")
