"""Candidate argv expansion and registry-derived bash rules for platform analysis tools."""
from __future__ import annotations

import ast
import fnmatch
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_JAVA_ARG_OPTS = frozenset({
    "-cp", "-classpath", "--class-path", "-p", "--module-path",
    "--upgrade-module-path", "--module-source-path", "--add-modules",
    "--limit-modules", "--add-reads", "--add-exports", "--add-opens",
    "--patch-module", "--enable-native-access", "--source", "-d", "--describe-module",
})
_CP_OPTS = frozenset({"-cp", "-classpath", "--class-path"})
_CP_ENTRY_RE = re.compile(r"[A-Za-z]:[\\/][^;:]*|[^;:]+")
_WIN_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\]+\\)")
_SHELL_ESCAPE_RE = re.compile(r"\\(.)")
_WIN_SEP_RE = re.compile(r"/|\\(?! )")
_LAUNCHER_ARG_OPTS: dict[str, frozenset[str]] = {
    "dotnet": frozenset({
        "--additionalprobingpath", "--additional-deps", "--depsfile",
        "--runtimeconfig", "--fx-version", "--roll-forward", "--arch", "--os",
    }),
    "mono": frozenset({"--config", "-O"}),
    "wine": frozenset(),
    "wine64": frozenset(),
}


def _path_leaf(token: str) -> str:
    if _WIN_PATH_RE.match(token):
        return _WIN_SEP_RE.split(token)[-1].replace("\\ ", " ")
    return _SHELL_ESCAPE_RE.sub(r"\1", token).rsplit("/", 1)[-1]


def _path_leaves(token: str) -> list[str]:
    """Return every plausible basename of ``token``; a backslash may be a shell escape or a Windows separator."""
    leaves = [_path_leaf(token)]
    if "\\" in token and not _WIN_PATH_RE.match(token):
        leaves.append(_WIN_SEP_RE.split(token)[-1].replace("\\ ", " "))
    if "\\ " in token and _WIN_PATH_RE.match(token):
        # a drive path may also mean "\\" is a plain separator followed by a name that starts with a space
        win = re.split(r"[\\/]", token)[-1]
        leaves.extend([win, win.strip()])
    return list(dict.fromkeys(leaves))


def _cp_jars(cp: str) -> list[str]:
    return [leaf for entry in _CP_ENTRY_RE.findall(cp) for leaf in _path_leaves(entry)
            if leaf.lower().endswith(".jar")]


def _java_argvs(argv: list[str]) -> list[list[str]]:
    """Strip JVM two-token options and emit jar-basename plus main-class candidates."""
    jars: list[str] = []
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "-jar" or not tok.startswith("-"):
            break
        if tok in _CP_OPTS and i + 1 < len(argv):
            jars.extend(_cp_jars(argv[i + 1]))
        elif tok.startswith("--class-path="):
            jars.extend(_cp_jars(tok.split("=", 1)[1]))
        i += 2 if tok in _JAVA_ARG_OPTS else 1
    rest = argv[i:]
    if rest[:1] == ["-jar"]:
        return ([["java", "-jar", leaf, *rest[2:]] for leaf in _path_leaves(rest[1])]
                if len(rest) > 1 else [["java", "-jar"]])
    return [*([["java", "-cp", jar, *rest] for jar in jars]), ["java", *rest]]


def _wrapped_argv(argv: list[str], prog: str) -> list[list[str]]:
    """Strip launcher options/subcommands and keep only the target executable basename."""
    arg_opts = _LAUNCHER_ARG_OPTS[prog]
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            i += 1
            break
        if tok not in arg_opts and not tok.startswith("-") and not (prog == "dotnet" and tok == "exec"):
            break
        i += 2 if tok in arg_opts else 1
    if i >= len(argv):
        return [[prog]]
    return [[prog, leaf, *argv[i + 1:]] for leaf in _path_leaves(argv[i])]


def candidate_argvs(argv: list[str], prog: str) -> list[list[str]]:
    """Return candidate argv lists for matching platform analysis tool rules.

    Args:
        argv: Parsed command argument vector.
        prog: Normalized program name for ``argv[0]`` (empty string if ``argv`` is empty).

    Returns:
        Candidate argument vectors to check against ``bash_rules.yaml``. For ``java`` this
        strips JVM options and emits jar-basename plus main-class forms; for supported
        launchers it strips launcher flags and keeps only the target executable basename;
        otherwise ``[argv]``.
    """
    if prog == "java":
        return _java_argvs(argv)
    if prog in _LAUNCHER_ARG_OPTS:
        return _wrapped_argv(argv, prog)
    return [argv]


_SAFE_TOOL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_UNSAFE_TOKEN_RE = re.compile(r"[\x00-\x1f\x7f\s;|&$`\"'<>()]")
_FNMATCH_META_RE = re.compile(r"([*?\[\]])")
_TRAILING_VER_RE = re.compile(r"-[0-9]+(?:\.[0-9]+)*$")
_JAR_VER_RE = re.compile(r"-[0-9][0-9A-Za-z._-]*$")
_JAVA_FQN_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*\.[A-Z][A-Za-z0-9_]*$")
_GENERIC_EXECUTABLES = frozenset({
    "java", "python", "python3", "perl", "ruby", "node", "rscript", "julia",
    "dotnet", "mono", "wine", "wine64", "sh", "bash", "zsh", "dash", "env", "cmd",
})
_GENERIC_JAVA_CLASSES = frozenset({"Main", "MainClass", "App", "Cli", "Run", "Test"})
_WRAPPED_LAUNCHERS = ("wine", "wine64", "mono", "dotnet")


def _escape_fnmatch(text: str) -> str:
    return _FNMATCH_META_RE.sub(r"[\1]", text)


def _valid_token(text: str) -> bool:
    return bool(text) and not _UNSAFE_TOKEN_RE.search(text)


def token_matches(
    got: str,
    want: str | tuple[str, ...],
    *,
    case_insensitive: bool,
    windows: bool,
    is_program: bool,
) -> bool:
    """Match one argv token against a rule pattern element."""
    alts = want if isinstance(want, tuple) else (want,)
    fold_pat = case_insensitive or (is_program and windows)
    got_cmp = got.lower() if case_insensitive else got
    return any(fnmatch.fnmatchcase(got_cmp, a.lower() if fold_pat else a) for a in alts)


def _spec_leaf(spec: Any) -> str:
    raw = str(getattr(spec, "default_binary", "") or getattr(spec, "binary_program", "") or "")
    return _path_leaf(raw) if raw else ""


def _add_unique(bucket: list[str], seen: set[str], value: str) -> None:
    key = value.lower()
    if value and key not in seen:
        seen.add(key)
        bucket.append(value)


def _strip_jar_stem(leaf: str) -> list[str]:
    stem = leaf[:-4]
    base = _JAR_VER_RE.sub("", stem)
    out = [base] if base else []
    if base.lower().startswith("original-") and len(base) > len("original-"):
        out.append(base[len("original-"):])
    return out


def _label_jar_tokens(label: str) -> list[str]:
    clean = label.strip()
    if not clean or " " in clean or not _valid_token(clean):
        return []
    variants = [clean]
    if "-" in clean:
        variants.extend([clean.replace("-", "_"), clean.replace("-", "")])
    if "_" in clean:
        variants.extend([clean.replace("_", "-"), clean.replace("_", "")])
    return variants


def _tool_python_sources(name: str, spec: Any) -> list[Path]:
    """Python files that can emit inner commands: a declared ``run.script`` wrapper."""
    from topdown_agent.service.packs import tool_dir

    base = tool_dir(name)
    if base is None:
        return []
    candidates: list[Path] = []
    meta = getattr(getattr(spec, "pack", None), "meta", None)
    run = meta.get("run") if isinstance(meta, Mapping) else None
    script = run.get("script") if isinstance(run, Mapping) else None
    if isinstance(script, str) and script.endswith(".py"):
        candidates.append(base / script)
    return [c for c in candidates if c.is_file()]


def _iter_run_sections(spec: Any) -> list[Mapping[str, Any]]:
    meta = getattr(getattr(spec, "pack", None), "meta", None)
    if not isinstance(meta, Mapping):
        return []
    runs: list[Mapping[str, Any]] = []
    if isinstance(meta.get("run"), Mapping):
        runs.append(meta["run"])
    overrides = meta.get("platform_overrides")
    if isinstance(overrides, Mapping):
        for entry in overrides.values():
            if isinstance(entry, Mapping) and isinstance(entry.get("run"), Mapping):
                runs.append(entry["run"])
    return runs


def _iter_steps_args(args: Any) -> list[str]:
    pieces: list[str] = []
    for item in args if isinstance(args, list) else ():
        if isinstance(item, str):
            pieces.append(item)
        elif isinstance(item, Mapping) and isinstance(item.get("args"), list):
            pieces.extend(_iter_steps_args(item["args"]))
    return pieces


def _steps_const_java_classes(run: Mapping[str, Any]) -> list[str]:
    steps_sec = run.get("steps")
    if not isinstance(steps_sec, Mapping):
        return []
    found: list[str] = []
    for st in steps_sec.get("steps") or ():
        pieces = _iter_steps_args(st.get("args")) if isinstance(st, Mapping) else ()
        found.extend(
            val for piece in pieces
            if piece.startswith("const:") and _JAVA_FQN_RE.fullmatch(val := piece[len("const:"):])
        )
    return found


def _argv_java_classes(run: Mapping[str, Any]) -> list[str]:
    raw_argv = run.get("argv")
    tokens = raw_argv.get("argv") if isinstance(raw_argv, Mapping) else raw_argv
    if not isinstance(tokens, list):
        return []
    return [t for t in tokens if isinstance(t, str) and _JAVA_FQN_RE.fullmatch(t)]


def _spec_declarative_java_classes(spec: Any) -> list[str]:
    found: list[str] = []
    for run in _iter_run_sections(spec):
        found.extend(_steps_const_java_classes(run))
        found.extend(_argv_java_classes(run))
    return found


def _step_executables(args: Any) -> list[str]:
    from topdown_agent.service.executors import steps_items

    return [leaf for ref in steps_items.iter_step_executable_refs(args) if (leaf := _path_leaf(ref))]


def _spec_steps_executables(spec: Any) -> list[str]:
    out: list[str] = []
    for run in _iter_run_sections(spec):
        steps_sec = run.get("steps")
        if not isinstance(steps_sec, Mapping):
            continue
        for st in steps_sec.get("steps") or ():
            if isinstance(st, Mapping):
                out.extend(_step_executables(st.get("args")))
    return list(dict.fromkeys(out))


def _python_source_java_classes(source: Path) -> list[str]:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    return [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _JAVA_FQN_RE.fullmatch(node.value)
    ]


def _spec_java_classes(name: str, spec: Any) -> list[str]:
    found: list[str] = [
        tok for tok in (getattr(spec, "invocation", ()) or ())
        if isinstance(tok, str) and _JAVA_FQN_RE.fullmatch(tok)
    ]
    found.extend(_spec_declarative_java_classes(spec))
    if getattr(spec, "origin", None) == "builtin":
        for source in _tool_python_sources(name, spec):
            found.extend(_python_source_java_classes(source))
    return sorted(set(found))


def _add_direct_token(token: str, out: list[str], seen: set[str]) -> None:
    if _valid_token(token) and token.lower() not in _GENERIC_EXECUTABLES:
        _add_unique(out, seen, _escape_fnmatch(token))


def _collect_direct_leaf(leaf: str, out: list[str], seen: set[str]) -> None:
    if not _valid_token(leaf) or leaf.lower() in _GENERIC_EXECUTABLES:
        return
    low = leaf.lower()
    if low.endswith(".jar"):
        for stem in _strip_jar_stem(leaf):
            _add_direct_token(stem, out, seen)
        return
    if low.endswith((".exe", ".dll")):
        stem = leaf[:-4]
        if _valid_token(stem) and stem.lower() not in _GENERIC_EXECUTABLES:
            esc = _escape_fnmatch(stem)
            _add_unique(out, seen, esc)
            _add_unique(out, seen, f"{esc}.exe")
            if low.endswith(".dll"):
                _add_unique(out, seen, f"{esc}.dll")
        return
    _add_unique(out, seen, _escape_fnmatch(leaf))
    if _TRAILING_VER_RE.search(leaf):
        base = _TRAILING_VER_RE.sub("", leaf)
        if _valid_token(base) and base.lower() not in _GENERIC_EXECUTABLES:
            esc = _escape_fnmatch(base)
            _add_unique(out, seen, esc)
            _add_unique(out, seen, f"{esc}-[0-9]*")


def _collect_direct_for_spec(name: str, spec: Any, out: list[str], seen: set[str]) -> None:
    _add_direct_token(name, out, seen)
    _add_direct_token(str(getattr(spec, "shares_program_with", "") or ""), out, seen)
    under = getattr(spec, "binary_under", None)
    if isinstance(under, tuple) and under:
        _add_direct_token(str(under[0]), out, seen)
    _collect_direct_leaf(_spec_leaf(spec), out, seen)
    for leaf in _spec_steps_executables(spec):
        _collect_direct_leaf(leaf, out, seen)


def _collect_probe_files(spec: Any, out: list[str], seen: set[str]) -> None:
    pack = getattr(spec, "pack", None)
    suite = getattr(pack, "suite", None) if pack is not None else None
    probe = suite.get("probe") if isinstance(suite, Mapping) else None
    files = probe.get("files") if isinstance(probe, Mapping) else ()
    for item in files or ():
        leaf = _path_leaf(str(item))
        if _valid_token(leaf) and leaf.lower() not in _GENERIC_EXECUTABLES:
            _add_unique(out, seen, _escape_fnmatch(leaf))


def _collect_companion_executables(spec: Any, out: list[str], seen: set[str]) -> None:
    pack = getattr(spec, "pack", None)
    suite = getattr(pack, "suite", None) if pack is not None else None
    companions = suite.get("companion_executables") if isinstance(suite, Mapping) else ()
    for item in companions or ():
        text = str(item)
        if not _valid_token(text) or text.lower() in _GENERIC_EXECUTABLES:
            raise ValueError(f"invalid companion executable for bash rule generation: {item!r}")
        _collect_direct_leaf(_path_leaf(text), out, seen)


def _collect_wrapped_leaf(
    name: str, leaf: str, launcher: str, out: list[str], seen: set[str],
) -> None:
    if launcher not in _WRAPPED_LAUNCHERS and not leaf.lower().endswith((".exe", ".dll")):
        return
    if not _valid_token(leaf):
        return
    stem = leaf[:-4] if leaf.lower().endswith((".exe", ".dll")) else leaf
    if stem.lower() in _GENERIC_EXECUTABLES:
        _add_unique(out, seen, _escape_fnmatch(leaf))
        if name.lower() not in _GENERIC_EXECUTABLES:
            _add_unique(out, seen, f"*{_escape_fnmatch(name)}*")
    else:
        _add_unique(out, seen, f"*{_escape_fnmatch(stem)}*")


def _spec_launcher(spec: Any) -> str:
    from topdown_agent.service.executors import steps_items

    return str(steps_items.resolve_declared_launcher(spec) or "").lower()


def _collect_wrapped_for_spec(name: str, spec: Any, out: list[str], seen: set[str]) -> None:
    launcher = _spec_launcher(spec)
    _collect_wrapped_leaf(name, _spec_leaf(spec), launcher, out, seen)
    for leaf in _spec_steps_executables(spec):
        _collect_wrapped_leaf(name, leaf, launcher, out, seen)


def _collect_jar_for_spec(name: str, spec: Any, out: list[str], seen: set[str]) -> None:
    jar_leaves = [
        leaf for leaf in [_spec_leaf(spec), *_spec_steps_executables(spec)]
        if _valid_token(leaf) and leaf.lower().endswith(".jar")
    ]
    if not jar_leaves:
        return
    tokens = [name, str(getattr(spec, "shares_program_with", "") or "")]
    for leaf in jar_leaves:
        tokens.extend(_strip_jar_stem(leaf))
    tokens.extend(_label_jar_tokens(str(getattr(spec, "label", "") or "")))
    for tok in tokens:
        if len(tok) >= 3 and _valid_token(tok) and tok.lower() not in _GENERIC_EXECUTABLES:
            _add_unique(out, seen, f"*{_escape_fnmatch(tok)}*")


def _collect_java_classes_for_spec(name: str, spec: Any, out: list[str], seen: set[str]) -> None:
    for cls in _spec_java_classes(name, spec):
        if not _valid_token(cls):
            continue
        _add_unique(out, seen, _escape_fnmatch(cls))
        parts = cls.split(".")
        simple = parts[-1]
        if len(parts) >= 3 and len(simple) >= 8 and simple not in _GENERIC_JAVA_CLASSES:
            _add_unique(out, seen, f"*{_escape_fnmatch(simple)}*")


def alias_conflicts(specs: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Return executable leaves claimed by multiple distinct tools without a shared program."""
    owners: dict[str, list[tuple[str, str]]] = {}
    for name, spec in sorted(specs.items()):
        leaf = _spec_leaf(spec).lower()
        if not leaf or leaf in _GENERIC_EXECUTABLES:
            continue
        shares = str(getattr(spec, "shares_program_with", "") or "").lower()
        owners.setdefault(leaf, []).append((name, shares))
    conflicts: dict[str, tuple[str, ...]] = {}
    for leaf, entries in owners.items():
        if len(entries) < 2:
            continue
        share_ids = {s for _, s in entries}
        if len(share_ids) == 1 and next(iter(share_ids)):
            continue
        conflicts[leaf] = tuple(n for n, _ in entries)
    return conflicts


def _make_rule(
    rule_id: str,
    pattern: list[Any],
    justification: str,
    *,
    case_insensitive: bool,
    match: list[str],
    not_match: list[str],
) -> dict[str, Any]:
    return {
        "id": rule_id,
        "pattern": pattern,
        "decision": "deny",
        "case_insensitive": case_insensitive,
        "justification": justification,
        "match": match,
        "not_match": not_match,
    }


def _sample_direct_token(patterns: Sequence[str]) -> str:
    return next((p for p in patterns if not _FNMATCH_META_RE.search(p)), patterns[0])


def _sample_wrapped_cmd(specs: Mapping[str, Any]) -> list[str]:
    for _, spec in sorted(specs.items()):
        launcher = _spec_launcher(spec)
        for leaf in [_spec_leaf(spec), *_spec_steps_executables(spec)]:
            if not _valid_token(leaf):
                continue
            if launcher in _WRAPPED_LAUNCHERS or leaf.lower().endswith((".exe", ".dll")):
                runner = launcher if launcher in _WRAPPED_LAUNCHERS else "dotnet"
                return [f"{runner} /opt/tools/{leaf} input.raw"]
    return []


def _sample_jar_cmd(specs: Mapping[str, Any]) -> list[str]:
    for _, spec in sorted(specs.items()):
        for leaf in [_spec_leaf(spec), *_spec_steps_executables(spec)]:
            if leaf.lower().endswith(".jar") and _valid_token(leaf):
                return [f"java -jar /opt/tools/{leaf} params.txt"]
    return []


def _sample_java_class_cmd(patterns: Sequence[str]) -> list[str]:
    cls = next((p for p in patterns if not _FNMATCH_META_RE.search(p)), "")
    return [f"java -cp /opt/tools/app.jar {cls}"] if cls else []


def build_platform_tool_rules(
    specs: Mapping[str, Any],
    *,
    justification: str,
) -> list[dict[str, Any]]:
    """Build deny rules for registered platform analysis tools from ``specs``."""
    direct: list[str] = []
    wrapped: list[str] = []
    jars: list[str] = []
    java_classes: list[str] = []
    seen_d, seen_w, seen_j, seen_c = set(), set(), set(), set()

    for name, spec in sorted(specs.items()):
        if not isinstance(name, str) or not _SAFE_TOOL_NAME_RE.fullmatch(name):
            raise ValueError(f"invalid tool name for bash rule generation: {name!r}")
        _collect_direct_for_spec(name, spec, direct, seen_d)
        _collect_probe_files(spec, direct, seen_d)
        _collect_companion_executables(spec, direct, seen_d)
        _collect_wrapped_for_spec(name, spec, wrapped, seen_w)
        _collect_jar_for_spec(name, spec, jars, seen_j)
        _collect_java_classes_for_spec(name, spec, java_classes, seen_c)

    out: list[dict[str, Any]] = []
    if direct:
        sample = _sample_direct_token(direct)
        out.append(_make_rule(
            "platform-analysis-tool", [direct, "*"], justification,
            case_insensitive=True,
            match=[f"{sample} -h"],
            not_match=["comet -Pcomet.params x.mzML", "python check_script.py"],
        ))
    if wrapped:
        out.append(_make_rule(
            "platform-analysis-tool-wrapped", [list(_WRAPPED_LAUNCHERS), wrapped, "*"], justification,
            case_insensitive=True,
            match=_sample_wrapped_cmd(specs),
            not_match=["wine notepad.exe", "dotnet --info", "dotnet mytool.dll"],
        ))
    if jars:
        out.append(_make_rule(
            "platform-analysis-tool-jar", ["java", ["-jar", "-cp"], jars, "*"], justification,
            case_insensitive=True,
            match=_sample_jar_cmd(specs),
            not_match=["java -jar mytool.jar", "java -version"],
        ))
    if java_classes:
        out.append(_make_rule(
            "platform-analysis-tool-java-class", ["java", java_classes, "*"], justification,
            case_insensitive=False,
            match=_sample_java_class_cmd(java_classes),
            not_match=["java -jar mytool.jar", "java -cp my.jar MyMain"],
        ))
    return out


def expand_registry_rules(
    raw_rules: Sequence[dict[str, Any]],
    *,
    specs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Expand declarative ``source: registry`` entries into concrete platform-tool rules."""
    expanded: list[dict[str, Any]] = []
    for raw in raw_rules:
        if raw.get("source") != "registry":
            expanded.append(raw)
            continue
        if specs is None:
            from topdown_agent.service.specs import TOOL_SPECS

            specs = TOOL_SPECS
        expanded.extend(build_platform_tool_rules(
            specs,
            justification=str(raw.get("justification") or ""),
        ))
    return expanded
