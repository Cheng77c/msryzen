#!/usr/bin/env python3
"""Generate the runtime licenses/ bundle from built conda/pip/Node environments (stdlib only)."""

from __future__ import annotations

import argparse
import email
import json
import re
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LICENSE_FILE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")
FLAGGED_KEYWORDS = ("gpl", "agpl", "lgpl", "epl", "mpl", "unknown", "proprietary", "copyleft")

POSTGRESQL_LICENSE_TEXT = """PostgreSQL Database Management System
(formerly called Postgres, then Postgres95)

Portions Copyright (c) 1996-2026, PostgreSQL Global Development Group
Portions Copyright (c) 1994, The Regents of the University of California

Permission to use, copy, modify, and distribute this software and its
documentation for any purpose, without fee, and without a written agreement
is hereby granted, provided that the above copyright notice and this
paragraph and the following two paragraphs appear in all copies.

IN NO EVENT SHALL THE UNIVERSITY OF CALIFORNIA BE LIABLE TO ANY PARTY FOR
DIRECT, INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, INCLUDING
LOST PROFITS, ARISING OUT OF THE USE OF THIS SOFTWARE AND ITS
DOCUMENTATION, EVEN IF THE UNIVERSITY OF CALIFORNIA HAS BEEN ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

THE UNIVERSITY OF CALIFORNIA SPECIFICALLY DISCLAIMS ANY WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY
AND FITNESS FOR A PARTICULAR PURPOSE. THE SOFTWARE PROVIDED HEREUNDER IS
ON AN "AS IS" BASIS, AND THE UNIVERSITY OF CALIFORNIA HAS NO OBLIGATIONS TO
PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.
"""

PYTHON_LICENSE_TEXT = """Python Software Foundation License Version 2 (PSF-2.0)

1. This LICENSE AGREEMENT is between the Python Software Foundation ("PSF"),
   and the Individual or Organization ("Licensee") accessing and otherwise
   using Python software in source or binary form and its associated
   documentation.

2. Subject to the terms and conditions of this License Agreement, PSF hereby
   grants Licensee a nonexclusive, royalty-free, world-wide license to
   reproduce, analyze, test, perform and/or display publicly, prepare
   derivative works, distribute, and otherwise use Python alone or in any
   derivative version, provided, however, that PSF's License Agreement and
   PSF's notice of copyright, i.e., "Copyright (c) 2001-2026 Python Software
   Foundation; All Rights Reserved" are retained in Python alone or in any
   derivative version prepared by Licensee.

3. In the event Licensee prepares a derivative work that is based on or
   incorporates Python or any part thereof, and wants to make the derivative
   work available to others as provided herein, then Licensee hereby agrees
   to include in any such work a brief summary of the changes made to Python.

4. PSF is making Python available to Licensee on an "AS IS" BASIS. PSF MAKES
   NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR IMPLIED. BY WAY OF EXAMPLE,
   BUT NOT LIMITATION, PSF MAKES NO AND DISCLAIMS ANY REPRESENTATION OR
   WARRANTY OF MERCHANTABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE OR THAT
   THE USE OF PYTHON WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.

5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON FOR ANY
   INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS A RESULT OF
   MODIFYING, DISTRIBUTING, OR OTHERWISE USING PYTHON, OR ANY DERIVATIVE
   THEREOF, EVEN IF ADVISED OF THE POSSIBILITY THEREOF.

6. This License Agreement will automatically terminate upon a material
   breach of its terms and conditions.

7. Nothing in this License Agreement shall be deemed to create any
   relationship of agency, partnership, or joint venture between PSF and
   Licensee.

8. By copying, installing or otherwise using Python, Licensee agrees to be
   bound by the terms and conditions of this License Agreement.
"""

NODEJS_LICENSE_TEXT = """Node.js is licensed for use as follows (MIT License):

Copyright Node.js contributors. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.
"""

UNIMOD_DSL_SOURCE_URL = "https://www.unimod.org/dsl.txt"
UNIMOD_COPYRIGHT_NOTICE = (
    "Copyright (C) 2002-2006 Unimod; this information may be copied, distributed and/or "
    "modified under certain conditions, but it comes WITHOUT ANY WARRANTY; see the "
    "accompanying Design Science License for more details."
)
DESIGN_SCIENCE_LICENSE_TEXT = """DESIGN SCIENCE LICENSE

TERMS AND CONDITIONS FOR COPYING, DISTRIBUTION AND MODIFICATION

Copyright © 1999-2001 Michael Stutz <stutz@dsl.org>
Verbatim copying of this document is permitted, in any medium.

0. PREAMBLE.

Copyright law gives certain exclusive rights to the author of a work,
including the rights to copy, modify and distribute the work (the
"reproductive," "adaptative," and "distribution" rights).

The idea of "copyleft" is to willfully revoke the exclusivity of those
rights under certain terms and conditions, so that anyone can copy and
distribute the work or properly attributed derivative works, while all
copies remain under the same terms and conditions as the original.

The intent of this license is to be a general "copyleft" that can be
applied to any kind of work that has protection under copyright. This
license states those certain conditions under which a work published
under its terms may be copied, distributed, and modified.

Whereas "design science" is a strategy for the development of
artifacts as a way to reform the environment (not people) and
subsequently improve the universal standard of living, this Design
Science License was written and deployed as a strategy for promoting
the progress of science and art through reform of the environment.

1. DEFINITIONS.

"License" shall mean this Design Science License. The License applies
to any work which contains a notice placed by the work's copyright
holder stating that it is published under the terms of this Design
Science License.

"Work" shall mean such an aforementioned work. The License also
applies to the output of the Work, only if said output constitutes a
"derivative work" of the licensed Work as defined by copyright law.

"Object Form" shall mean an executable or performable form of the
Work, being an embodiment of the Work in some tangible medium.

"Source Data" shall mean the origin of the Object Form, being the
entire, machine-readable, preferred form of the Work for copying and
for human modification (usually the language, encoding or format in
which composed or recorded by the Author); plus any accompanying
files, scripts or other data necessary for installation, configuration
or compilation of the Work.

(Examples of "Source Data" include, but are not limited to, the
following: if the Work is an image file composed and edited in PNG
format, then the original PNG source file is the Source Data; if the
Work is an MPEG 1.0 layer 3 digital audio recording made from a WAV
format audio file recording of an analog source, then the original WAV
file is the Source Data; if the Work was composed as an unformatted
plaintext file, then that file is the Source Data; if the Work was
composed in LaTeX, the LaTeX file(s) and any image files and/or custom
macros necessary for compilation constitute the Source Data.)

"Author" shall mean the copyright holder(s) of the Work.

The individual licensees are referred to as "you."

2. RIGHTS AND COPYRIGHT.

The Work is copyrighted by the Author. All rights to the Work are
reserved by the Author, except as specifically described below. This
License describes the terms and conditions under which the Author
permits you to copy, distribute and modify copies of the Work.

In addition, you may refer to the Work, talk about it, and (as
dictated by "fair use") quote from it, just as you would any
copyrighted material under copyright law.

Your right to operate, perform, read or otherwise interpret and/or
execute the Work is unrestricted; however, you do so at your own risk,
because the Work comes WITHOUT ANY WARRANTY -- see Section 7 ("NO
WARRANTY") below.

3. COPYING AND DISTRIBUTION.

Permission is granted to distribute, publish or otherwise present
verbatim copies of the entire Source Data of the Work, in any medium,
provided that full copyright notice and disclaimer of warranty, where
applicable, is conspicuously published on all copies, and a copy of
this License is distributed along with the Work.

Permission is granted to distribute, publish or otherwise present
copies of the Object Form of the Work, in any medium, under the terms
for distribution of Source Data above and also provided that one of
the following additional conditions are met:

(a) The Source Data is included in the same distribution, distributed
under the terms of this License; or

(b) A written offer is included with the distribution, valid for at
least three years or for as long as the distribution is in print
(whichever is longer), with a publicly-accessible address (such as a
URL on the Internet) where, for a charge not greater than
transportation and media costs, anyone may receive a copy of the
Source Data of the Work distributed according to the section above; or

(c) A third party's written offer for obtaining the Source Data at no
cost, as described in paragraph (b) above, is included with the
distribution. This option is valid only if you are a non-commercial
party, and only if you received the Object Form of the Work along with
such an offer.

You may copy and distribute the Work either gratis or for a fee, and
if desired, you may offer warranty protection for the Work.

The aggregation of the Work with other works that are not based on the
Work -- such as but not limited to inclusion in a publication,
broadcast, compilation, or other media -- does not bring the other
works in the scope of the License; nor does such aggregation void the
terms of the License for the Work.

4. MODIFICATION.

Permission is granted to modify or sample from a copy of the Work,
producing a derivative work, and to distribute the derivative work
under the terms described in the section for distribution above,
provided that the following terms are met:

(a) The new, derivative work is published under the terms of this
License.

(b) The derivative work is given a new name, so that its name or title
cannot be confused with the Work, or with a version of the Work, in
any way.

(c) Appropriate authorship credit is given: for the differences
between the Work and the new derivative work, authorship is attributed
to you, while the material sampled or used from the Work remains
attributed to the original Author; appropriate notice must be included
with the new work indicating the nature and the dates of any
modifications of the Work made by you.

5. NO RESTRICTIONS.

You may not impose any further restrictions on the Work or any of its
derivative works beyond those restrictions described in this License.

6. ACCEPTANCE.

Copying, distributing or modifying the Work (including but not limited
to sampling from the Work in a new work) indicates acceptance of these
terms. If you do not follow the terms of this License, any rights
granted to you by the License are null and void. The copying,
distribution or modification of the Work outside of the terms
described in this License is expressly prohibited by law.

If for any reason, conditions are imposed on you that forbid you to
fulfill the conditions of this License, you may not copy, distribute
or modify the Work at all.

If any part of this License is found to be in conflict with the law,
that part shall be interpreted in its broadest meaning consistent with
the law, and no other parts of the License shall be affected.

7. NO WARRANTY.

THE WORK IS PROVIDED "AS IS," AND COMES WITH ABSOLUTELY NO WARRANTY,
EXPRESS OR IMPLIED, TO THE EXTENT PERMITTED BY APPLICABLE LAW,
INCLUDING BUT NOT LIMITED TO THE IMPLIED WARRANTIES OF MERCHANTABILITY
OR FITNESS FOR A PARTICULAR PURPOSE.

8. DISCLAIMER OF LIABILITY.

IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
IN ANY WAY OUT OF THE USE OF THIS WORK, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

END OF TERMS AND CONDITIONS
"""


@dataclass(frozen=True)
class PackageNotice:
    """Normalized license record for a single packaged dependency."""

    ecosystem: str
    name: str
    version: str
    license: str
    flagged: bool
    copied_files: tuple[str, ...] = ()


def _sanitize_dir_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "pkg"


def _is_flagged_license(license_str: str) -> bool:
    low = license_str.lower()
    return any(kw in low for kw in FLAGGED_KEYWORDS)


def _extract_pip_license(metadata_text: str) -> str:
    msg = email.message_from_string(metadata_text)
    lic_expr = (msg.get("License-Expression") or "").strip()
    if lic_expr:
        return lic_expr
    raw_lic = (msg.get("License") or "").strip()
    if raw_lic and raw_lic.upper() != "UNKNOWN":
        first_line = raw_lic.splitlines()[0].strip()
        if first_line and not first_line.startswith("="):
            return first_line[:120]
    classifiers = [
        c.split(" :: ")[-1].strip()
        for c in msg.get_all("Classifier", [])
        if c.startswith("License ::")
    ]
    if classifiers:
        return "; ".join(classifiers)
    return "UNKNOWN"


def _copy_matching_license_files(src_dirs: Iterable[Path], dest_dir: Path, rel_root: Path) -> tuple[str, ...]:
    copied: list[str] = []
    seen_names: set[str] = set()
    for src_dir in src_dirs:
        if not src_dir.is_dir():
            continue
        for entry in sorted(src_dir.iterdir()):
            if not entry.is_file():
                continue
            upper = entry.name.upper()
            if not upper.startswith(LICENSE_FILE_PREFIXES):
                continue
            if entry.name in seen_names:
                continue
            dest_dir.mkdir(parents=True, exist_ok=True)
            target = dest_dir / entry.name
            shutil.copy2(entry, target)
            seen_names.add(entry.name)
            copied.append(target.relative_to(rel_root).as_posix())
    return tuple(copied)


def collect_pip_packages(env_dir: Path, ecosystem: str, out_dir: Path, sub_dir: str) -> list[PackageNotice]:
    """Scan ``*.dist-info`` directories inside ``env_dir`` and copy upstream license files."""
    if not env_dir.is_dir():
        raise FileNotFoundError(f"environment directory not found: {env_dir}")
    notices: list[PackageNotice] = []
    seen: set[str] = set()
    for meta_path in sorted(env_dir.glob("lib/python*/site-packages/*.dist-info/METADATA")):
        dist_dir = meta_path.parent
        text = meta_path.read_text(encoding="utf-8", errors="replace")
        msg = email.message_from_string(text)
        name = (msg.get("Name") or dist_dir.name).strip()
        version = (msg.get("Version") or "unknown").strip()
        key = f"{name.lower()}=={version}"
        if key in seen:
            continue
        seen.add(key)
        lic = _extract_pip_license(text)
        pkg_out = out_dir / sub_dir / _sanitize_dir_name(name)
        copied = _copy_matching_license_files([dist_dir, dist_dir / "licenses"], pkg_out, out_dir)
        notices.append(
            PackageNotice(
                ecosystem=ecosystem,
                name=name,
                version=version,
                license=lic,
                flagged=_is_flagged_license(lic),
                copied_files=copied,
            )
        )
    return sorted(notices, key=lambda item: (item.name.lower(), item.version))


def collect_conda_packages(env_dir: Path, ecosystem: str) -> list[PackageNotice]:
    """Read ``conda-meta/*.json`` records from ``env_dir``."""
    meta_dir = env_dir / "conda-meta"
    if not meta_dir.is_dir():
        return []
    notices: list[PackageNotice] = []
    for json_path in sorted(meta_dir.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        name = str(data.get("name") or json_path.stem)
        version = str(data.get("version") or "unknown")
        lic = str(data.get("license") or "UNKNOWN")
        notices.append(
            PackageNotice(
                ecosystem=ecosystem,
                name=name,
                version=version,
                license=lic,
                flagged=_is_flagged_license(lic),
            )
        )
    return sorted(notices, key=lambda item: (item.name.lower(), item.version))


def collect_node_packages(node_json_path: Path, out_dir: Path) -> list[PackageNotice]:
    """Parse ``pnpm licenses list --prod --json`` output and copy available license files."""
    raw = json.loads(node_json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"expected JSON object in {node_json_path}")
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for lic_name, entries in raw.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            pkg_name = str(entry.get("name") or "").strip()
            if not pkg_name:
                continue
            versions = entry.get("versions") or []
            ver_str = ", ".join(str(v) for v in versions) if isinstance(versions, list) else str(versions)
            key = (pkg_name, ver_str or "unknown")
            bucket = grouped.setdefault(key, {"licenses": set(), "paths": []})
            bucket["licenses"].add(str(lic_name))
            paths = entry.get("paths") or []
            if isinstance(paths, list):
                bucket["paths"].extend(Path(p) for p in paths if isinstance(p, str))
    notices: list[PackageNotice] = []
    for (pkg_name, ver_str), info in sorted(grouped.items(), key=lambda kv: (kv[0][0].lower(), kv[0][1])):
        lic_str = " OR ".join(sorted(info["licenses"])) if info["licenses"] else "UNKNOWN"
        pkg_out = out_dir / "node" / _sanitize_dir_name(pkg_name)
        copied = _copy_matching_license_files(info["paths"], pkg_out, out_dir)
        notices.append(
            PackageNotice(
                ecosystem="node-chatui",
                name=pkg_name,
                version=ver_str,
                license=lic_str,
                flagged=_is_flagged_license(lic_str),
                copied_files=copied,
            )
        )
    return notices


def _write_runtime_licenses(conda_core: Sequence[PackageNotice], out_dir: Path) -> dict[str, str]:
    runtime_dir = out_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    versions = {pkg.name: pkg.version for pkg in conda_core}
    py_ver = versions.get("python", "unknown")
    node_ver = versions.get("nodejs", "unknown")
    pg_ver = versions.get("postgresql", "unknown")

    (runtime_dir / "python-License.txt").write_text(
        f"Python {py_ver}\n\n{PYTHON_LICENSE_TEXT}",
        encoding="utf-8",
    )
    (runtime_dir / "nodejs-License.txt").write_text(
        f"Node.js {node_ver}\n\n{NODEJS_LICENSE_TEXT}",
        encoding="utf-8",
    )
    (runtime_dir / "postgresql-License.txt").write_text(
        f"PostgreSQL {pg_ver}\n\n{POSTGRESQL_LICENSE_TEXT}",
        encoding="utf-8",
    )
    return {"python": py_ver, "nodejs": node_ver, "postgresql": pg_ver}


def _write_bundled_data_licenses(out_dir: Path) -> tuple[dict[str, str], ...]:
    bundled_dir = out_dir / "bundled-data"
    bundled_dir.mkdir(parents=True, exist_ok=True)
    dsl_rel = "bundled-data/unimod-DSL.txt"
    (out_dir / dsl_rel).write_text(
        f"Unimod modification database (viewer/back/third_party/unimod/unimod.xml)\n"
        f"{UNIMOD_COPYRIGHT_NOTICE}\n"
        f"Canonical license source: {UNIMOD_DSL_SOURCE_URL}\n\n"
        f"{DESIGN_SCIENCE_LICENSE_TEXT}",
        encoding="utf-8",
    )
    return (
        {
            "name": "Unimod modification database",
            "paths": "viewer/back/third_party/unimod/unimod.xml; derived labels in viewer/front/dist",
            "license": "Design Science License (DSL)",
            "source_url": UNIMOD_DSL_SOURCE_URL,
            "file": dsl_rel,
        },
    )


def _format_bundled_data_lines() -> list[str]:
    if "DESIGN SCIENCE LICENSE" not in DESIGN_SCIENCE_LICENSE_TEXT or (
        "END OF TERMS AND CONDITIONS" not in DESIGN_SCIENCE_LICENSE_TEXT
    ):
        raise ValueError("Bundled Unimod Design Science License text is incomplete")
    lines = [
        "Bundled data:",
        "  - Unimod modification database (viewer/back/third_party/unimod/unimod.xml;",
        "    derived labels in viewer/front/dist) | Design Science License (DSL) -> bundled-data/unimod-DSL.txt",
        f"    Notice: {UNIMOD_COPYRIGHT_NOTICE}",
        f"    Canonical license URL: {UNIMOD_DSL_SOURCE_URL}",
        "",
    ]
    lines.extend(DESIGN_SCIENCE_LICENSE_TEXT.splitlines())
    lines.append("")
    return lines


def _format_notices_text(
    runtime_versions: Mapping[str, str],
    sections: Sequence[tuple[str, Sequence[PackageNotice]]],
) -> str:
    lines: list[str] = [
        "MSRyzen Third-Party Software Notices",
        "====================================",
        "",
        "Core Runtime Components:",
        f"  - Python {runtime_versions['python']} (PSF-2.0) -> runtime/python-License.txt",
        f"  - Node.js {runtime_versions['nodejs']} (MIT) -> runtime/nodejs-License.txt",
        f"  - PostgreSQL {runtime_versions['postgresql']} (PostgreSQL) -> runtime/postgresql-License.txt",
        "",
    ]
    flagged = [pkg for _, pkgs in sections for pkg in pkgs if pkg.flagged]
    lines.append(f"Flagged Copyleft / Special-Review Packages ({len(flagged)}):")
    if flagged:
        for pkg in flagged:
            lines.append(f"  - [{pkg.ecosystem}] {pkg.name} {pkg.version} ({pkg.license})")
    else:
        lines.append("  (none)")
    lines.append("")
    for title, pkgs in sections:
        lines.append(f"{title} ({len(pkgs)}):")
        for pkg in pkgs:
            suffix = f" [files: {', '.join(pkg.copied_files)}]" if pkg.copied_files else ""
            lines.append(f"  - {pkg.name} {pkg.version} | {pkg.license}{suffix}")
        lines.append("")
    lines.extend(_format_bundled_data_lines())
    return "\n".join(lines)


def generate_license_bundle(
    *,
    repo_root: Path,
    core_env: Path,
    viewer_env: Path,
    out_dir: Path,
    node_licenses_json: Path | None = None,
) -> dict[str, Any]:
    """Build the complete ``licenses/`` directory and return its summary manifest."""
    for req_name in ("LICENSE", "NOTICE"):
        src = repo_root / req_name
        if not src.is_file():
            raise FileNotFoundError(f"required root file missing: {src}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(repo_root / "LICENSE", out_dir / "LICENSE")
    shutil.copy2(repo_root / "NOTICE", out_dir / "NOTICE")

    core_pip = collect_pip_packages(core_env, "python-core", out_dir, "python-core")
    viewer_pip = collect_pip_packages(viewer_env, "python-viewer", out_dir, "python-viewer")
    core_conda = collect_conda_packages(core_env, "conda-core")
    viewer_conda = collect_conda_packages(viewer_env, "conda-viewer")
    node_pkgs = collect_node_packages(node_licenses_json, out_dir) if node_licenses_json else []

    runtime_versions = _write_runtime_licenses(core_conda, out_dir)
    bundled_data = _write_bundled_data_licenses(out_dir)
    sections = (
        ("Python Packages (core)", core_pip),
        ("Python Packages (viewer-env)", viewer_pip),
        ("Conda Packages (core)", core_conda),
        ("Conda Packages (viewer-env)", viewer_conda),
        ("Node.js Production Packages (agent-chat-ui)", node_pkgs),
    )
    (out_dir / "THIRD-PARTY-NOTICES.txt").write_text(
        _format_notices_text(runtime_versions, sections),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "schema": 1,
        "product_license": "Apache-2.0",
        "runtime_versions": runtime_versions,
        "bundled_data": list(bundled_data),
        "counts": {
            "python_core": len(core_pip),
            "python_viewer": len(viewer_pip),
            "conda_core": len(core_conda),
            "conda_viewer": len(viewer_conda),
            "node_chatui": len(node_pkgs),
        },
        "flagged": [asdict(pkg) for _, pkgs in sections for pkg in pkgs if pkg.flagged],
    }
    (out_dir / "licenses-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MSRyzen Linux runtime licenses/ bundle.")
    parser.add_argument("--repo-root", type=Path, required=True, help="Repository root containing LICENSE and NOTICE")
    parser.add_argument("--core-env", type=Path, required=True, help="Built core conda/pip environment directory")
    parser.add_argument("--viewer-env", type=Path, required=True, help="Built viewer-env directory")
    parser.add_argument("--node-licenses-json", type=Path, default=None, help="pnpm licenses list --prod --json output")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination licenses/ directory")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    generate_license_bundle(
        repo_root=args.repo_root,
        core_env=args.core_env,
        viewer_env=args.viewer_env,
        out_dir=args.out_dir,
        node_licenses_json=args.node_licenses_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
