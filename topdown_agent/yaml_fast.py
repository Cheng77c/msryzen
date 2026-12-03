"""``yaml.safe_load`` 的快速版：有 libyaml 时走 C 解析器，没有就退回纯 Python。

``yaml.safe_load`` 固定用纯 Python 的 SafeLoader，解析 ``bash_rules.yaml``、工具清单这类大文件
要几十到上百毫秒；这些文件在后端启动时（导入阶段）一次读完，累计占启动时间的可观一部分。
CSafeLoader 与 SafeLoader 的结果（标量解析、标签、锚点）一致，只是更快。
"""
from __future__ import annotations

from typing import Any

import yaml

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def safe_load(stream: Any) -> Any:
    return yaml.load(stream, Loader=_LOADER)  # noqa: S506  CSafeLoader/SafeLoader 都只构造基本类型
