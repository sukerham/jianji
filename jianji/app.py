"""应用入口。"""

from __future__ import annotations

import logging
import platform
import sys

from PySide6.QtWidgets import QApplication

from jianji import __version__
from jianji.app_logging import install_exception_hooks, install_qt_message_handler, setup_logging
from jianji.main_window import MainWindow


def main() -> None:
    log_path = setup_logging()
    install_exception_hooks()
    install_qt_message_handler()
    logger = logging.getLogger("jianji")
    logger.info(
        "应用启动: version=%s python=%s platform=%s",
        __version__,
        platform.python_version(),
        platform.platform(),
    )
    logger.info("日志文件: %s", log_path)

    try:
        app = QApplication(sys.argv)
        app.setApplicationName("剪辑切片助手")
        app.setOrganizationName("Jianji")
        w = MainWindow()
        w.show()
        code = app.exec()
        logger.info("应用退出: code=%s", code)
        raise SystemExit(code)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("应用启动或运行期间发生未处理异常。")
        raise SystemExit(1)
