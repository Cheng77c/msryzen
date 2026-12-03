"""Candidate argv expansion for platform analysis tool matching."""
from __future__ import annotations

import re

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
