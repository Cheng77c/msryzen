"""Start-up hook for Python processes inside the sandbox: two end-of-run notices.

`sandbox.build_bwrap_argv` puts this directory on PYTHONPATH, so every sandboxed
interpreter imports this module at start-up. It does nothing until the script
itself imports matplotlib; it then wraps ``Figure.savefig`` so that, after the
file is written, every visible axes that holds no data artist is recorded. One
line per run is printed to stderr when the interpreter exits (after stdout is
flushed), so it lands at the end of the tool result. Notice only: the image is
saved unchanged, nothing is raised, and any failure in here is swallowed.

Covers matplotlib only. An axes counts as empty when it is visible, its axis is
on, and it has no line, patch, collection, image, container, table or free
artist; panels that hold only text or only a legend are left alone.

The second notice is the parameter echo. `sandbox.build_bwrap_argv` passes the
declarations of the skills in scope as JSON in ``TD_PARAM_DECLS`` (one value per
sandboxed command, so nothing is shared between threads and the child cannot
alter another sandbox's copy). When the running script is named there and parses
its arguments with argparse, the parameters the skill declares as affecting the
result, and whose value differs from the parser's default, are listed on stderr
at exit as ``[parameter echo]``. Facts only: no judgement, nothing is changed,
nothing is printed when every declared parameter is at its default or the script
is not declared, and any failure in here is swallowed.
"""
import sys

_notes = []
_MAX_LISTED = 8


def _fname(fname):
    try:
        import os
        return os.path.basename(os.fspath(fname)) or str(fname)
    except Exception:
        return getattr(fname, "name", None) or "an in-memory file"


def _has_data(ax):
    return bool(ax.lines or ax.patches or ax.collections or ax.images
                or ax.containers or ax.tables or ax.artists)


def _empty_axes(fig):
    found = []
    for index, ax in enumerate(fig.axes, 1):
        if not ax.get_visible() or not ax.axison or _has_data(ax):
            continue
        if ax.texts or ax.get_legend() is not None:
            continue
        place = "subplot %d" % index
        try:
            spec = ax.get_subplotspec()
            if spec is not None:
                place += " (row %d, col %d)" % (spec.rowspan.start + 1, spec.colspan.start + 1)
        except Exception:
            pass
        title = ax.get_title()
        found.append(place + (' titled "%s"' % title if title else ""))
    return found


def _check(fig, fname):
    found = _empty_axes(fig)
    if found:
        listed = "; ".join(found[:_MAX_LISTED])
        if len(found) > _MAX_LISTED:
            listed += "; and %d more" % (len(found) - _MAX_LISTED)
        note = ("%s: %s drew no data (no lines, points, bars, images or fills), "
                "so the saved file shows an empty axes frame there." % (_fname(fname), listed))
        if note not in _notes:
            _notes.append(note)


def _flush():
    try:
        if not _notes:
            return
        try:
            sys.stdout.flush()
        except Exception:
            pass
        sys.stderr.write("[plot check] " + " | ".join(_notes) + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _patch_matplotlib(module):
    import functools
    figure_class = module.Figure
    original = figure_class.savefig
    if getattr(original, "_td_plot_check", False):
        return

    @functools.wraps(original)
    def savefig(self, fname, *args, **kwargs):
        result = original(self, fname, *args, **kwargs)
        try:
            _check(self, fname)
        except Exception:
            pass
        return result

    savefig._td_plot_check = True
    figure_class.savefig = savefig


_ECHO_MAX_CHARS = 600
_echo_notes = []


def _load_decls():
    import json
    import os
    raw = os.environ.get("TD_PARAM_DECLS")
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _show(value):
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return "not set" if value is None else str(value)


def _flag_action(parser, flag):
    for action in parser._actions:
        if flag in action.option_strings:
            return action
    return None


def _echo_lines(parser, namespace, decl):
    changed = []
    for flag in decl.get("result") or []:
        action = _flag_action(parser, flag)
        if action is None or not hasattr(namespace, action.dest):
            continue
        value = getattr(namespace, action.dest)
        default = parser.get_default(action.dest)
        if value != default:
            changed.append("  %s = %s (default: %s)" % (flag, _show(value), _show(default)))
    extra = []
    note = decl.get("note") or ""
    for flag in decl.get("context") or []:
        action = _flag_action(parser, flag)
        if action is None or not hasattr(namespace, action.dest):
            continue
        value = getattr(namespace, action.dest)
        if value is not None and value != parser.get_default(action.dest) and value != "" and value != []:
            extra.append(flag)
    return changed, extra, note


def _echo_text(changed, extra, note):
    if not changed:  # context-dependent flags only ride along with a real deviation
        return ""
    head = ("%d parameter%s the tool declares as affecting its results differ%s from the default:"
            % (len(changed), "" if len(changed) == 1 else "s", "s" if len(changed) == 1 else ""))
    tail = ""
    if extra:
        tail = "Also given: %s%s" % (", ".join(extra), (" (tool note: %s)" % note) if note else "")
    lines = [head]
    budget = _ECHO_MAX_CHARS - len("[parameter echo] ") - len(tail) - 16 - sum(len(x) + 1 for x in lines)
    kept = 0
    for line in changed:
        if budget - len(line) - 1 < 0:
            break
        lines.append(line)
        budget -= len(line) + 1
        kept += 1
    if kept < len(changed):
        lines.append("  and %d more" % (len(changed) - kept))
    if tail:
        lines.append(tail if len(tail) <= 300 else tail[:297] + "...")
    return "\n".join(lines)


def _patch_argparse(module):
    import functools
    import os
    parser_class = module.ArgumentParser
    original = parser_class.parse_args
    if getattr(original, "_td_param_echo", False):
        return
    decls = _load_decls()

    @functools.wraps(original)
    def parse_args(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        try:
            script = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ""
            decl = decls.get(script)
            if decl and not _echo_notes:
                text = _echo_text(*_echo_lines(self, result, decl))
                if text:
                    _echo_notes.append(text)
        except Exception:
            pass
        return result

    parse_args._td_param_echo = True
    parser_class.parse_args = parse_args


def _flush_echo():
    try:
        if not _echo_notes:
            return
        try:
            sys.stdout.flush()
        except Exception:
            pass
        sys.stderr.write("[parameter echo] " + _echo_notes[0] + "\n")
        sys.stderr.flush()
    except Exception:
        pass


_PATCHES = {}


class _Loader:
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            _PATCHES[module.__name__](module)
        except Exception:
            pass


class _Finder:
    def find_spec(self, name, path=None, target=None):
        if name not in _PATCHES:
            return None
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _Loader(spec.loader)
                    return spec
        except Exception:
            return None
        return None


def _install():
    import atexit
    import os
    _PATCHES["matplotlib.figure"] = _patch_matplotlib
    # argparse is only watched when this sandbox carries declarations at all.
    if os.environ.get("TD_PARAM_DECLS"):
        _PATCHES["argparse"] = _patch_argparse
    pending = False
    for name, patch in _PATCHES.items():
        if name in sys.modules:
            patch(sys.modules[name])
        else:
            pending = True
    if pending:
        sys.meta_path.insert(0, _Finder())
    atexit.register(_flush)
    atexit.register(_flush_echo)


def _chain():
    """Run the sitecustomize this one shadows, if the interpreter has another."""
    import importlib.machinery
    import importlib.util
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


try:
    _install()
except Exception:
    pass
try:
    _chain()
except ImportError:
    pass
