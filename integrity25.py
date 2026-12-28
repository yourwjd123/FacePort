"""Validate the exact calibration, runtime building blocks and templates used in both builds."""
from hashlib import sha256
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def check_resources():
    if not __debug__:raise RuntimeError('必须启用 Python 断言。')
    from pins25 import PINS
    for name,digest in PINS.items():
        path=ROOT/name
        if path.resolve()!=path or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('工作台资源校验失败，请重新解压完整轻量包。'+name)
