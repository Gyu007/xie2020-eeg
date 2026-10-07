"""콘솔과 로그 파일에 같은 내용을 서울 시각으로 기록하는 로거."""

from typing import Any, Optional, Union

import sys
import logging
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


class Logger(logging.Formatter):
    """서울 시각 기준으로 콘솔 출력과 파일 기록을 한 객체에서 관리한다.

    로그 파일은 ``<log_dir>/<스크립트 이름>_<시작 시각>.log``로 만들어진다.

    예::

        logger = Logger(Path(__file__).name, "logs")
        logger.info("처리한 참가자 수: %d", 36)
        logger.close()
    """

    def __init__(
        self,
        script_name: str,
        log_dir: Union[str, Path] = "logs",
        level: int = logging.INFO,
    ) -> None:
        """로그 파일을 만들고 콘솔·파일 출력을 연결한다.

        script_name: 로그 파일 이름에 쓸 스크립트 이름 (확장자는 떼어 냄)
        log_dir: 로그 파일을 저장할 폴더 (없으면 만든다)
        level: 기록할 최소 수준 (기본 INFO)
        """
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

        self._logger = logging.getLogger(f"neuro-decode.{safe_name}")
        self._logger.setLevel(level)
        self._logger.propagate = False  # 상위 로거로 넘겨 같은 줄이 두 번 찍히는 것을 막는다
        self.close()  # 같은 이름으로 다시 만들 때 예전 핸들러를 정리한다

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
        """기록 시각을 서울 시각 문자열로 바꾼다 (logging.Formatter가 호출)."""
        timestamp = datetime.fromtimestamp(record.created, tz=self.timezone)
        if datefmt:
            return timestamp.strftime(datefmt)
        return timestamp.isoformat(timespec="seconds")

    def info(self, message: str, *args: Any) -> None:
        """일반 진행 상황을 기록한다. ``%s`` 자리에 ``args``가 들어간다."""
        self._logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        """주의가 필요한 상황을 기록한다."""
        self._logger.warning(message, *args)

    def error(self, message: str, *args: Any) -> None:
        """오류를 기록한다."""
        self._logger.error(message, *args)

    def exception(self, message: str, *args: Any) -> None:
        """오류를 추적 정보(traceback)와 함께 기록한다. ``except`` 블록 안에서 쓴다."""
        self._logger.exception(message, *args)

    def close(self) -> None:
        """로그 파일을 닫고 연결된 출력을 모두 해제한다."""
        if not hasattr(self, "_logger"):
            return
        for handler in self._logger.handlers[:]:
            handler.close()
            self._logger.removeHandler(handler)
