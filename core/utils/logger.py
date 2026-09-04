from typing import Any, Optional, Union

import sys
import logging
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


class Logger(logging.Formatter):
    """Manage Seoul-time console and file logging through one object."""

    def __init__(
        self,
        script_name: str,
        log_dir: Union[str, Path] = "logs",
        level: int = logging.INFO,
    ) -> None:
        self.timezone = ZoneInfo("Asia/Seoul")
        super().__init__(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S %Z",
        )

        safe_name = Path(script_name).stem
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(self.timezone)
        self.path = directory / f"{safe_name}_{started_at:%Y%m%d_%H%M%S}.log"

        self._logger = logging.getLogger(f"neuro.{safe_name}")
        self._logger.setLevel(level)
        self._logger.propagate = False
        self.close()

        file_handler = logging.FileHandler(self.path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(self)
        self._logger.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(self)
        self._logger.addHandler(console_handler)

        self.info("Log file: %s", self.path.resolve())

    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=self.timezone)
        if datefmt:
            return timestamp.strftime(datefmt)
        return timestamp.isoformat(timespec="seconds")

    def info(self, message: str, *args: Any) -> None:
        self._logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        self._logger.warning(message, *args)

    def error(self, message: str, *args: Any) -> None:
        self._logger.error(message, *args)

    def exception(self, message: str, *args: Any) -> None:
        self._logger.exception(message, *args)

    def close(self) -> None:
        if not hasattr(self, "_logger"):
            return
        for handler in self._logger.handlers[:]:
            handler.close()
            self._logger.removeHandler(handler)