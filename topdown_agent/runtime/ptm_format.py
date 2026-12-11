"""Top-down search engine 1.8.1 modification rows shared by both recommendation routes.

Reader structure: v1.8.1 common/base/{mod_util,ptm_util}.cpp. Only the
canonical numeric subset is verified; other numeric spellings remain uncertain.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

TOPPIC_VERSION = "1.8.1"
PTM_FORMAT = (
    "每行应为 name,mass,residues,position,unimod_id（名称,质量,残基,位置,unimod 编号），"
    "位置取 any/N-term/C-term"
)
AMINO_ACIDS = "ARNDCEQGHILKMFPSTWYV"
PTM_POSITIONS = ("any", "N-term", "C-term")
_DECIMAL = re.compile(r"-?[0-9]+(?:\.[0-9]{1,6})?")
_INTEGER = re.compile(r"[+-]?[0-9]+")


class PTMFormatError(ValueError):
    """A modification table does not satisfy the versioned reader rules."""


class PTMVerificationIncomplete(PTMFormatError):
    """The table is outside the subset whose reading has been verified."""


def _mass_value(value: str) -> float:
    """Check decimal spelling and bounds as text before converting the mass."""
    if not _DECIMAL.fullmatch(value):
        raise PTMVerificationIncomplete("质量须为可选负号、十进制数字和至多 6 位小数，不含指数；未完整核实")
    whole, _, fraction = value.removeprefix("-").partition(".")
    whole = whole.lstrip("0") or "0"
    if (len(whole) > 6 or (len(whole) == 6 and whole > "100000")
            or (whole == "100000" and fraction.strip("0"))
            or not (whole + fraction).strip("0")):
        raise PTMVerificationIncomplete("质量不在已核实的范围 0 < |质量| ≤ 100000 Da，未完整核实")
    return float(value)


def _unimod_value(value: str) -> int:
    """Only complete decimal identifiers within the engine int range are verified."""
    if not _INTEGER.fullmatch(value):
        raise PTMVerificationIncomplete("UnimodID 不属于已核实的十进制整数子集，未完整核实")
    try:
        identifier = int(value)
    except ValueError as exc:
        raise PTMVerificationIncomplete("UnimodID 数值未完整核实") from exc
    if not -(1 << 31) <= identifier < (1 << 31):
        raise PTMVerificationIncomplete("UnimodID 超出 C++ int 范围 [-2147483648, 2147483647]，未完整核实")
    return identifier


def _modification_checks(text: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    problems: list[tuple[int, str]] = []
    incomplete: list[tuple[int, str]] = []
    names: set[str] = set()
    rows = 0
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue
        rows += 1
        cols = line.split(",")
        why = ""
        if len(cols) != 5:
            why = ("旧三字段布局不能用于此版本；请重新生成五字段修饰表" if len(cols) == 3
                   else f"共 {len(cols)} 列，应为 5 列")
        elif cols[0] in names:
            why = "修饰名称重复；请为每行使用唯一名称"
        elif cols[2] and cols[3] not in PTM_POSITIONS:
            why = "位置不是 any/N-term/C-term"
        elif cols[2] == "*" and cols[3] == "any":
            why = "* 只能配合 N-term/C-term；任意位置请列出实际残基"
        elif cols[2] != "*" and any(c not in AMINO_ACIDS for c in cols[2]):
            why = "残基必须为标准氨基酸单字母，或末端位置的 *"
        else:
            try:
                if not cols[0].strip() or not cols[2]:
                    raise PTMVerificationIncomplete("空名称或空残基不属于生成器规范子集，未完整核实")
                _mass_value(cols[1])
                _unimod_value(cols[4])
            except PTMVerificationIncomplete as exc:
                incomplete.append((n, str(exc)))
        if cols:
            names.add(cols[0])
        if why:
            problems.append((n, f"{why}；{PTM_FORMAT}（实际：{line}）"))
    if not rows:
        incomplete.append((0, f"没有任何修饰行，未完整核实；{PTM_FORMAT}"))
    return problems, incomplete


def modification_problems(text: str) -> list[tuple[int, str]]:
    problems, incomplete = _modification_checks(text)
    return sorted(problems + incomplete)


def parse_modifications(text: str, *, version: str = TOPPIC_VERSION) -> list[dict]:
    """Return verified canonical rows, distinguishing structure from uncertainty."""
    if version != TOPPIC_VERSION:
        from topdown_agent.runtime.experimentalist import tool_roles
        raise PTMVerificationIncomplete(
            f"{tool_roles.SEARCH_LABEL} {version} 的修饰表规则未完整核实；已核实版本为 {TOPPIC_VERSION}",
        )
    problems, incomplete = _modification_checks(text)
    if problems:
        n, why = problems[0]
        raise PTMFormatError(f"第 {n} 行：{why}")
    if incomplete:
        n, why = incomplete[0]
        raise PTMVerificationIncomplete(f"第 {n} 行：{why}")
    result = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue
        name, mass, residues, position, unimod = line.split(",")
        result.append(dict(name=name, mass=_mass_value(mass), residues=residues,
                           position=position, unimod_id=_unimod_value(unimod)))
    return result


def modifications_for_sites(name: str, mass: float, sites: Iterable[str], *,
                            unimod_id: int = -1, n_term_only: bool = False) -> list[dict]:
    """Translate the two dictionary site vocabularies to explicit positions."""
    by_position: dict[str, str] = {}
    for token in sites:
        token = token.strip()
        if token == "C-C":
            raise PTMFormatError("成对残基修饰不能表示为独立位点修饰表")
        residues, position = token, "N-term" if n_term_only else "any"
        for terminal in ("N-term", "C-term"):
            if token in (terminal, terminal + "-any"):
                residues, position = "*", terminal
            elif token.startswith(terminal + " "):
                residues, position = token[len(terminal) + 1:].strip(), terminal
        previous = by_position.get(position, "")
        by_position[position] = ("*" if "*" in (previous, residues)
                                 else "".join(dict.fromkeys(previous + residues)))
    clean_name = name.replace(",", " ").replace("#", " ").replace("\n", " ").replace("\r", " ").strip()
    return [dict(name=f"{clean_name} {position}" if len(by_position) > 1 else clean_name,
                 mass=float(mass), residues=residues, position=position, unimod_id=unimod_id)
            for position, residues in by_position.items()]


def format_modifications(modifications: Iterable[dict]) -> str:
    """The single row writer; names remain unique across the whole table."""
    lines: list[str] = []
    seen: set[str] = set()
    for item in modifications:
        name = str(item["name"])
        if not name.strip():
            raise PTMFormatError("生成修饰表时须提供非空名称")
        unique, suffix = name, 2
        while unique in seen:
            unique = f"{name} {suffix}"
            suffix += 1
        seen.add(unique)
        mass = f"{float(item['mass']):.6f}".rstrip("0").rstrip(".")
        lines.append(f"{unique},{mass},{item['residues']},{item['position']},{int(item['unimod_id'])}")
    if not lines:
        return ""
    text = "\n".join(lines) + "\n"
    parse_modifications(text)
    return text


def read_modifications(path, *, version: str = TOPPIC_VERSION) -> list[dict]:
    """Never treat a partial table as a complete modification set."""
    with path.open("rb") as handle:
        raw = handle.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        raise PTMVerificationIncomplete("修饰表超过完整校验的读取范围，未完整核实")
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise PTMVerificationIncomplete("修饰表文本编码未完整核实，请使用 UTF-8 文本") from exc
    return parse_modifications(text, version=version)
