#!/usr/bin/env bash
# MSRyzen Linux installer (Ubuntu 22.04 / 24.04 x86_64, no root, no host Python).
# Depends only on bash, coreutils, awk (mawk-compatible), tar, gzip, flock, and curl or wget (online mode).
set -euo pipefail
# Wrap the body in a top-level brace group so `curl ... | bash` reads the full script before executing.
{

DEFAULT_RELEASE_BASE_URL="https://github.com/Cheng77c/msryzen/releases/latest/download"
ENTRYPOINT_MARKER="# msryzen-managed-entrypoint"

MIRROR_URL=""
OFFLINE_DIR=""
ACCEPT_VENDOR_LICENSES=0
ACTIVE_CHILD_PID=""

usage() {
  cat <<'EOF'
Usage: install.sh [--mirror <base-url>] [--offline <dir>] [--accept-vendor-licenses]

Options:
  --mirror <base-url>       Override the release download base URL.
  --offline <dir>           Install from a local directory containing release.json and payloads.
  --accept-vendor-licenses  Accept proprietary vendor reader library licenses non-interactively.
  -h, --help                Show this help message.
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

# Progress goes to stderr so a piped `curl | bash` still shows it on the terminal.
step() {
  printf '==> %s\n' "$*" >&2
}

warn() {
  printf 'WARN: %s\n' "$*" >&2
}

mib() {
  printf '%s MB' "$(( ($1 + 1048575) / 1048576 ))"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --mirror)
      [ "$#" -ge 2 ] || { printf 'ERROR: --mirror requires a value\n' >&2; exit 2; }
      MIRROR_URL="${2%/}"
      shift 2
      ;;
    --offline)
      [ "$#" -ge 2 ] || { printf 'ERROR: --offline requires a value\n' >&2; exit 2; }
      OFFLINE_DIR="$2"
      shift 2
      ;;
    --accept-vendor-licenses)
      ACCEPT_VENDOR_LICENSES=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ -n "$MIRROR_URL" ] && [ -n "$OFFLINE_DIR" ]; then
  printf 'ERROR: cannot specify both --mirror and --offline\n' >&2
  exit 2
fi

# The bundled PostgreSQL refuses to initialise as root, so a root install could never start.
# Refuse here, before anything is downloaded.
if [ "$(id -u)" = "0" ]; then
  cat >&2 <<'ROOT_MSG'
ERROR: MSRyzen must be installed and run as a regular (non-root) user;
its bundled PostgreSQL refuses to run as root. For example:
  useradd -m -s /bin/bash msr
  su - msr
then run the same install command again as that user.
ROOT_MSG
  exit 1
fi

check_platform() {
  local os_name arch os_id os_ver
  os_name="$(uname -s)"
  arch="$(uname -m)"
  if [ "$os_name" != "Linux" ] || [ "$arch" != "x86_64" ]; then
    die "unsupported platform ${os_name}/${arch}; MSRyzen supports Ubuntu 22.04 or 24.04 on x86_64."
  fi
  if [ ! -r /etc/os-release ]; then
    die "cannot read /etc/os-release; MSRyzen supports Ubuntu 22.04 or 24.04 on x86_64."
  fi
  os_id="$(awk -F= '/^ID=/{gsub(/"/,"",$2); print $2; exit}' /etc/os-release)"
  os_ver="$(awk -F= '/^VERSION_ID=/{gsub(/"/,"",$2); print $2; exit}' /etc/os-release)"
  if [ "$os_id" != "ubuntu" ] || { [ "$os_ver" != "22.04" ] && [ "$os_ver" != "24.04" ]; }; then
    die "unsupported OS ${os_id:-unknown} ${os_ver:-unknown}; MSRyzen supports Ubuntu 22.04 or 24.04 LTS."
  fi
}

check_tools() {
  local cmd
  for cmd in awk tar gzip sha256sum mktemp flock wc; do
    command -v "$cmd" >/dev/null 2>&1 || die "required command not found on PATH: $cmd"
  done
  if [ -z "$OFFLINE_DIR" ]; then
    if command -v curl >/dev/null 2>&1; then
      DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
      DOWNLOADER="wget"
    else
      die "neither curl nor wget is available on PATH (required for online installation)"
    fi
  else
    DOWNLOADER=""
  fi
}

check_bwrap_sandbox() {
  local bwrap_err
  if ! command -v bwrap >/dev/null 2>&1; then
    warn "bubblewrap (bwrap) is not installed; continuing installation."
    warn "Built-in and preinstalled tool packs do not require bwrap, but custom/workspace tool packs do."
    warn "To enable custom tool onboarding: sudo apt-get update && sudo apt-get install -y bubblewrap"
    warn "On Ubuntu 24.04 where AppArmor restricts unprivileged user namespaces, allow userns for /usr/bin/bwrap in AppArmor or run 'sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0' (and ensure 'kernel.unprivileged_userns_clone=1')."
    return 0
  fi
  if ! bwrap_err="$(bwrap --unshare-user --unshare-net --clearenv --ro-bind / / -- /bin/true </dev/null 2>&1)"; then
    warn "bubblewrap (bwrap) cannot create unprivileged user namespaces (${bwrap_err}); continuing installation."
    warn "Built-in and preinstalled tool packs do not require bwrap, but custom/workspace tool packs do."
    warn "On Ubuntu 24.04 where AppArmor restricts unprivileged user namespaces, allow userns for /usr/bin/bwrap in AppArmor or run 'sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0' (and ensure 'kernel.unprivileged_userns_clone=1')."
  fi
  return 0
}

resolve_xdg_dir() {
  local env_val="$1"
  local fallback="$2"
  case "$env_val" in
    /*) printf '%s' "$env_val" ;;
    *) printf '%s' "$fallback" ;;
  esac
}

# Portable POSIX awk (mawk-compatible) JSON parser and validator for release.json.
parse_release_json() {
  local json_path="$1"
  awk '
  BEGIN {
    src = ""
  }
  {
    src = src $0 "\n"
  }
  function fail(msg) {
    print "JSON_ERROR: " msg > "/dev/stderr"
    exit 1
  }
  function skip_ws() {
    while (pos <= len) {
      c = substr(src, pos, 1)
      if (c == " " || c == "\t" || c == "\n" || c == "\r") pos++
      else break
    }
  }
  function parse_string(    out, c, esc, hex, i) {
    if (substr(src, pos, 1) != "\"") fail("expected string at " pos)
    pos++
    out = ""
    while (pos <= len) {
      c = substr(src, pos, 1)
      pos++
      if (c == "\"") return out
      if (c == "\\") {
        if (pos > len) fail("unterminated escape")
        esc = substr(src, pos, 1)
        pos++
        if (esc == "\"" || esc == "\\" || esc == "/") out = out esc
        else if (esc == "b") out = out "\b"
        else if (esc == "f") out = out "\f"
        else if (esc == "n") out = out "\n"
        else if (esc == "r") out = out "\r"
        else if (esc == "t") out = out "\t"
        else if (esc == "u") {
          hex = substr(src, pos, 4)
          if (length(hex) != 4 || hex !~ /^[0-9a-fA-F]+$/) fail("invalid unicode escape")
          pos += 4
          out = out "?"
        } else {
          fail("invalid escape \\" esc)
        }
      } else {
        out = out c
      }
    }
    fail("unterminated string")
  }
  function parse_number(    start, num) {
    start = pos
    if (substr(src, pos, 1) == "-") pos++
    if (pos > len || substr(src, pos, 1) !~ /[0-9]/) fail("invalid number at " pos)
    while (pos <= len && substr(src, pos, 1) ~ /[0-9]/) pos++
    if (substr(src, pos, 1) == ".") {
      pos++
      if (pos > len || substr(src, pos, 1) !~ /[0-9]/) fail("invalid fraction at " pos)
      while (pos <= len && substr(src, pos, 1) ~ /[0-9]/) pos++
    }
    if (substr(src, pos, 1) == "e" || substr(src, pos, 1) == "E") {
      pos++
      if (substr(src, pos, 1) == "+" || substr(src, pos, 1) == "-") pos++
      if (pos > len || substr(src, pos, 1) !~ /[0-9]/) fail("invalid exponent at " pos)
      while (pos <= len && substr(src, pos, 1) ~ /[0-9]/) pos++
    }
    num = substr(src, start, pos - start)
    return num
  }
  function parse_value(path,    c, key, idx, keys) {
    skip_ws()
    if (pos > len) fail("unexpected EOF at " path)
    c = substr(src, pos, 1)
    if (c == "{") {
      pos++
      types[path] = "object"
      keys = ""
      skip_ws()
      if (substr(src, pos, 1) == "}") {
        pos++
        obj_keys[path] = ""
        return
      }
      while (1) {
        skip_ws()
        key = parse_string()
        if (index(key, "\037") > 0 || index(key, "\t") > 0 || index(key, "\n") > 0) {
          fail("invalid control character in key: " key)
        }
        skip_ws()
        if (substr(src, pos, 1) != ":") fail("expected : after key " key)
        pos++
        keys = (keys == "" ? key : keys "\037" key)
        parse_value(path == "" ? key : path "\037" key)
        skip_ws()
        c = substr(src, pos, 1)
        if (c == ",") { pos++; continue }
        if (c == "}") { pos++; break }
        fail("expected , or } in object " path)
      }
      obj_keys[path] = keys
    } else if (c == "[") {
      pos++
      types[path] = "array"
      idx = 0
      skip_ws()
      if (substr(src, pos, 1) == "]") {
        pos++
        arr_len[path] = 0
        return
      }
      while (1) {
        parse_value(path "\037" idx)
        idx++
        skip_ws()
        c = substr(src, pos, 1)
        if (c == ",") { pos++; continue }
        if (c == "]") { pos++; break }
        fail("expected , or ] in array " path)
      }
      arr_len[path] = idx
    } else if (c == "\"") {
      types[path] = "string"
      vals[path] = parse_string()
    } else if (substr(src, pos, 4) == "true") {
      types[path] = "bool"
      vals[path] = "true"
      pos += 4
    } else if (substr(src, pos, 5) == "false") {
      types[path] = "bool"
      vals[path] = "false"
      pos += 5
    } else if (substr(src, pos, 4) == "null") {
      types[path] = "null"
      vals[path] = ""
      pos += 4
    } else if (c == "-" || c ~ /[0-9]/) {
      types[path] = "number"
      vals[path] = parse_number()
    } else {
      fail("unexpected char " c " at " pos)
    }
  }
  function is_safe_rel(rel,    n, i, segs) {
    if (rel == "" || substr(rel, 1, 1) == "/") return 0
    if (index(rel, "\\") > 0 || index(rel, "\t") > 0 || index(rel, "\n") > 0 || index(rel, "\r") > 0) return 0
    n = split(rel, segs, "/")
    for (i = 1; i <= n; i++) {
      if (segs[i] == "" || segs[i] == "." || segs[i] == "..") return 0
    }
    return 1
  }
  function is_token(tok) {
    return (tok ~ /^[A-Za-z0-9][A-Za-z0-9._+-]*$/ && tok != "." && tok != "..")
  }
  function is_digest(d) { return (length(d) == 12 && d ~ /^[0-9a-f]+$/) }
  function is_sha256(h) { return (length(h) == 64 && h ~ /^[0-9a-f]+$/) }
  function is_uint(u) { return (u ~ /^[0-9]+$/) }
  function visit_mod(mname,    k, dep_len, j, dep) {
    if (mname in visited) return
    if (mname in visiting) fail("cyclic module dependency involving " mname)
    if (!(mname in mod_exists)) fail("unknown module dependency: " mname)
    visiting[mname] = 1
    k = "modules\037" mname "\037depends"
    if (k in types) {
      if (types[k] != "array") fail("modules." mname ".depends must be an array")
      dep_len = arr_len[k]
      for (j = 0; j < dep_len; j++) {
        if (types[k "\037" j] != "string") fail("dependency name must be string")
        dep = vals[k "\037" j]
        visit_mod(dep)
      }
    }
    delete visiting[mname]
    visited[mname] = 1
    order[++order_n] = mname
  }
  END {
    len = length(src)
    pos = 1
    parse_value("")
    skip_ws()
    if (pos <= len) fail("trailing content after JSON root")
    if (types[""] != "object") fail("release.json root must be an object")

    if (types["schema"] != "number" || vals["schema"] != "1") {
      fail("unsupported release.json schema: " vals["schema"])
    }
    if (types["product_version"] != "string" || !is_token(vals["product_version"])) {
      fail("invalid product_version")
    }
    if (types["runtime"] != "object") fail("missing runtime object")
    if (types["runtime\037digest"] != "string" || !is_digest(vals["runtime\037digest"])) {
      fail("invalid runtime.digest")
    }
    if (types["runtime\037archives"] != "array" || arr_len["runtime\037archives"] < 1) {
      fail("runtime.archives must be a non-empty array")
    }
    printf "META\t%s\t%s\n", vals["product_version"], vals["runtime\037digest"]

    n_arc = arr_len["runtime\037archives"]
    for (i = 0; i < n_arc; i++) {
      ap = "runtime\037archives\037" i
      if (types[ap] != "object") fail("runtime.archives[" i "] must be an object")
      af = vals[ap "\037file"]
      as = vals[ap "\037size"]
      ah = vals[ap "\037sha256"]
      if (types[ap "\037file"] != "string" || !is_safe_rel(af)) fail("unsafe runtime archive file: " af)
      if (types[ap "\037size"] != "number" || !is_uint(as)) fail("invalid size for " af)
      if (types[ap "\037sha256"] != "string" || !is_sha256(ah)) fail("invalid sha256 for " af)
      if (af in seen_arc) fail("duplicate runtime archive: " af)
      seen_arc[af] = 1
      printf "ARCHIVE\t%s\t%s\t%s\n", af, as, ah
    }

    if ("modules" in types) {
      if (types["modules"] != "object") fail("modules must be an object")
      n_mods = split(obj_keys["modules"], mod_names, "\037")
      for (i = 1; i <= n_mods; i++) {
        mn = mod_names[i]
        if (mn == "") continue
        if (!is_token(mn)) fail("invalid module name: " mn)
        mp = "modules\037" mn
        if (types[mp] != "object") fail("module entry must be object: " mn)
        if (types[mp "\037version"] != "string" || vals[mp "\037version"] == "" || index(vals[mp "\037version"], "\t") > 0) {
          fail("invalid module version: " mn)
        }
        if (types[mp "\037digest"] != "string" || !is_digest(vals[mp "\037digest"])) {
          fail("invalid module digest: " mn)
        }
        pp = mp "\037payload"
        if (types[pp] != "object") fail("missing payload for module: " mn)
        if (types[pp "\037file"] != "string" || !is_safe_rel(vals[pp "\037file"])) {
          fail("unsafe module payload file: " vals[pp "\037file"])
        }
        if (types[pp "\037size"] != "number" || !is_uint(vals[pp "\037size"])) {
          fail("invalid module payload size: " mn)
        }
        if (types[pp "\037sha256"] != "string" || !is_sha256(vals[pp "\037sha256"])) {
          fail("invalid module payload sha256: " mn)
        }
        if ((mp "\037default") in types && types[mp "\037default"] != "bool") {
          fail("module default must be boolean: " mn)
        }
        mod_exists[mn] = 1
      }
      # Sort default module names for deterministic order.
      def_n = 0
      for (i = 1; i <= n_mods; i++) {
        mn = mod_names[i]
        if (mn != "" && vals["modules\037" mn "\037default"] == "true") {
          def_list[++def_n] = mn
        }
      }
      for (i = 1; i <= def_n; i++) {
        for (j = i + 1; j <= def_n; j++) {
          if (def_list[i] > def_list[j]) {
            tmp = def_list[i]; def_list[i] = def_list[j]; def_list[j] = tmp
          }
        }
      }
      order_n = 0
      for (i = 1; i <= def_n; i++) visit_mod(def_list[i])

      for (i = 1; i <= order_n; i++) {
        mn = order[i]
        mp = "modules\037" mn
        pp = mp "\037payload"
        vl_csv = ""
        vl_k = mp "\037vendor_licenses"
        if (vl_k in types) {
          if (types[vl_k] != "array") fail("vendor_licenses must be array for " mn)
          for (j = 0; j < arr_len[vl_k]; j++) {
            if (types[vl_k "\037" j] != "string" || vals[vl_k "\037" j] == "") fail("invalid vendor_licenses item")
            v = vals[vl_k "\037" j]
            if (index(v, ",") > 0 || index(v, "\t") > 0 || index(v, "\n") > 0) fail("invalid vendor id")
            vl_csv = (vl_csv == "" ? v : vl_csv "," v)
          }
        }
        lf_csv = ""
        tl_k = mp "\037tools"
        if (tl_k in types && types[tl_k] == "object") {
          n_tl = split(obj_keys[tl_k], t_names, "\037")
          for (j = 1; j <= n_tl; j++) {
            tn = t_names[j]
            if (tn == "") continue
            lfk = tl_k "\037" tn "\037license_file"
            if (lfk in types && types[lfk] == "string" && vals[lfk] != "") {
              if (!is_safe_rel(vals[lfk])) fail("unsafe license_file: " vals[lfk])
              lf_csv = (lf_csv == "" ? vals[lfk] : lf_csv "," vals[lfk])
            }
          }
        }
        printf "MODULE\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", \
          mn, vals[mp "\037version"], vals[mp "\037digest"], \
          vals[pp "\037file"], vals[pp "\037size"], vals[pp "\037sha256"], \
          (vl_csv == "" ? "-" : vl_csv), (lf_csv == "" ? "-" : lf_csv)
      }
    }
  }
  ' "$json_path"
}

# Strict POSIX awk parser for current.json (prints "<current>\t<previous_or_empty>").
parse_current_json() {
  local json_path="$1"
  awk '
  BEGIN { src = "" }
  { src = src $0 "\n" }
  function fail(msg) { print "CURRENT_JSON_ERROR: " msg > "/dev/stderr"; exit 1 }
  function skip_ws() {
    while (pos <= len) {
      c = substr(src, pos, 1)
      if (c == " " || c == "\t" || c == "\n" || c == "\r") pos++
      else break
    }
  }
  function parse_str(    out, c, esc) {
    if (substr(src, pos, 1) != "\"") fail("expected string")
    pos++
    out = ""
    while (pos <= len) {
      c = substr(src, pos, 1); pos++
      if (c == "\"") return out
      if (c == "\\") {
        if (pos > len) fail("unterminated escape")
        esc = substr(src, pos, 1); pos++
        if (esc == "\"" || esc == "\\" || esc == "/") out = out esc
        else if (esc == "n") out = out "\n"
        else if (esc == "r") out = out "\r"
        else if (esc == "t") out = out "\t"
        else fail("unsupported escape")
      } else out = out c
    }
    fail("unterminated string")
  }
  function valid_dir(v) {
    return (v != "" && index(v, "/") == 0 && index(v, "\\") == 0 && v != "." && v != ".." && index(v, "\t") == 0 && index(v, "\n") == 0)
  }
  END {
    len = length(src); pos = 1; skip_ws()
    if (substr(src, pos, 1) != "{") fail("root must be object")
    pos++; skip_ws()
    if (substr(src, pos, 1) == "}") fail("empty current.json")
    while (1) {
      skip_ws(); k = parse_str(); skip_ws()
      if (substr(src, pos, 1) != ":") fail("expected :")
      pos++; skip_ws()
      c = substr(src, pos, 1)
      if (c == "\"") { t[k] = "string"; v[k] = parse_str() }
      else if (substr(src, pos, 4) == "null") { t[k] = "null"; v[k] = ""; pos += 4 }
      else fail("unsupported value type for key " k)
      skip_ws(); c = substr(src, pos, 1)
      if (c == ",") { pos++; continue }
      if (c == "}") { pos++; break }
      fail("expected , or }")
    }
    skip_ws()
    if (pos <= len) fail("trailing content")
    if (t["current"] != "string" || !valid_dir(v["current"])) fail("invalid current field")
    if ("previous" in t && t["previous"] != "null") {
      if (t["previous"] != "string" || !valid_dir(v["previous"])) fail("invalid previous field")
    }
    printf "%s\t%s\n", v["current"], (t["previous"] == "string" ? v["previous"] : "")
  }
  ' "$json_path"
}

# Strict POSIX awk parser for installed.json (prints "<name>\t<digest>\t<version>" per module).
parse_installed_json() {
  local json_path="$1"
  awk '
  BEGIN { src = "" }
  { src = src $0 "\n" }
  function fail(msg) { print "INSTALLED_JSON_ERROR: " msg > "/dev/stderr"; exit 1 }
  function skip_ws() {
    while (pos <= len) {
      c = substr(src, pos, 1)
      if (c == " " || c == "\t" || c == "\n" || c == "\r") pos++
      else break
    }
  }
  function parse_str(    out, c, esc) {
    if (substr(src, pos, 1) != "\"") fail("expected string")
    pos++
    out = ""
    while (pos <= len) {
      c = substr(src, pos, 1); pos++
      if (c == "\"") return out
      if (c == "\\") {
        if (pos > len) fail("unterminated escape")
        esc = substr(src, pos, 1); pos++
        if (esc == "\"" || esc == "\\" || esc == "/") out = out esc
        else if (esc == "n") out = out "\n"
        else if (esc == "r") out = out "\r"
        else if (esc == "t") out = out "\t"
        else fail("unsupported escape")
      } else out = out c
    }
    fail("unterminated string")
  }
  function parse_val(path,    c, key, keys) {
    skip_ws()
    c = substr(src, pos, 1)
    if (c == "{") {
      pos++; types[path] = "object"; keys = ""; skip_ws()
      if (substr(src, pos, 1) == "}") { pos++; obj_keys[path] = ""; return }
      while (1) {
        skip_ws(); key = parse_str(); skip_ws()
        if (substr(src, pos, 1) != ":") fail("expected :")
        pos++
        keys = (keys == "" ? key : keys "\037" key)
        parse_val(path == "" ? key : path "\037" key)
        skip_ws(); c = substr(src, pos, 1)
        if (c == ",") { pos++; continue }
        if (c == "}") { pos++; break }
        fail("expected , or }")
      }
      obj_keys[path] = keys
    } else if (c == "\"") {
      types[path] = "string"; vals[path] = parse_str()
    } else if (substr(src, pos, 4) == "null") {
      types[path] = "null"; vals[path] = ""; pos += 4
    } else if (c == "-" || c ~ /[0-9]/) {
      start = pos
      if (c == "-") pos++
      if (pos > len || substr(src, pos, 1) !~ /[0-9]/) fail("invalid number")
      while (pos <= len && substr(src, pos, 1) ~ /[0-9]/) pos++
      types[path] = "number"; vals[path] = substr(src, start, pos - start)
    } else {
      fail("unexpected token in installed.json")
    }
  }
  END {
    len = length(src); pos = 1; parse_val(""); skip_ws()
    if (pos <= len || types[""] != "object") fail("root must be object")
    if (types["schema"] != "number" || vals["schema"] != "1") fail("unsupported installed.json schema")
    if (types["modules"] != "object") fail("modules must be object")
    n = split(obj_keys["modules"], names, "\037")
    for (i = 1; i <= n; i++) {
      mn = names[i]
      if (mn == "") continue
      mp = "modules\037" mn
      if (types[mp] != "object") fail("invalid module entry")
      d = vals[mp "\037digest"]; ver = vals[mp "\037version"]
      if (types[mp "\037digest"] != "string" || d == "" || index(d, "/") > 0 || index(d, "..") > 0) fail("invalid digest")
      if (types[mp "\037version"] != "string" || ver == "") fail("invalid version")
      printf "%s\t%s\t%s\n", mn, d, ver
    }
  }
  ' "$json_path"
}

json_escape() {
  printf '%s' "$1" | awk '
  BEGIN { RS = "\0"; ORS = "" }
  {
    gsub(/\\/, "\\\\")
    gsub(/"/, "\\\"")
    gsub(/\t/, "\\t")
    gsub(/\r/, "\\r")
    gsub(/\n/, "\\n")
    print
  }'
}

vendor_summary() {
  case "$1" in
    thermo)   printf 'Thermo Fisher Scientific RawFileReader (non-commercial EULA; no GPL combination)' ;;
    bruker)   printf 'Bruker CompassXtract / timsdata reader library (non-commercial EULA; no GPL combination)' ;;
    sciex)    printf 'AB SCIEX WIFF reader library (non-commercial EULA; no GPL combination)' ;;
    waters)   printf 'Waters MassLynx Raw Data Access Library (bundled strictly as part of ProteoWizard)' ;;
    shimadzu) printf 'Shimadzu LCD / QGD reader library (non-commercial EULA)' ;;
    agilent)  printf 'Agilent MassHunter Data Access Component (non-commercial EULA)' ;;
    *)        printf '%s proprietary vendor reader library (see license text)' "$1" ;;
  esac
}

check_entrypoint_ownership() {
  local entry="$1"
  if [ ! -e "$entry" ] && [ ! -L "$entry" ]; then
    return 0
  fi
  if [ -L "$entry" ] || [ ! -f "$entry" ]; then
    die "refusing to overwrite '${entry}': exists and is not a regular file managed by MSRyzen."
  fi
  if ! head -n 5 "$entry" | grep -qxF "$ENTRYPOINT_MARKER"; then
    die "refusing to overwrite '${entry}': file exists and is not managed by MSRyzen."
  fi
}

fetch_artifact() {
  local rel_file="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [ -n "$OFFLINE_DIR" ]; then
    local src="$OFFLINE_DIR/$rel_file"
    [ -f "$src" ] || die "missing file in offline directory: $rel_file"
    cp -f "$src" "$dest"
    return 0
  fi
  local url="${BASE_URL}/${rel_file}"
  # A dropped connection on a large module is common; resume the partial file instead of failing.
  # Size and sha256 are verified after download, so a bad resume is caught there.
  rm -f "$dest"
  local attempt
  local before after
  for attempt in 1 2 3 4 5; do
    before="$(file_size "$dest")"
    if download_once "$url" "$dest"; then
      return 0
    fi
    after="$(file_size "$dest")"
    # No progress means the resume itself failed (e.g. a mirror without range support): start over.
    [ "$after" -gt "$before" ] || rm -f "$dest"
    [ "$attempt" -lt 5 ] && echo "Download interrupted (${rel_file}), resuming (attempt $((attempt + 1))/5)..." >&2
    run_interruptible sleep $((attempt * 10))
  done
  die "failed to download $url"
}

file_size() {
  if [ -f "$1" ]; then wc -c < "$1" | tr -d '[:space:]'; else echo 0; fi
}

download_once() {
  local url="$1"
  local dest="$2"
  if [ "$DOWNLOADER" = "curl" ]; then
    # No --retry-delay: curl then backs off exponentially, which rides out short 503 bursts.
    local quiet=(-sS)
    [ -t 2 ] && quiet=(--progress-bar)
    run_interruptible curl -fL "${quiet[@]}" --noproxy '127.0.0.1,localhost' --retry 5 --connect-timeout 30 -C - -o "$dest" "$url"
    return $?
  fi
  local wquiet=(-q)
  [ -t 2 ] && wquiet=(-q --show-progress)
  case "$url" in
    http://127.0.0.1:*|http://localhost:*)
      run_interruptible wget --no-proxy "${wquiet[@]}" -c -O "$dest" "$url"
      ;;
    *)
      run_interruptible wget "${wquiet[@]}" -c -O "$dest" "$url"
      ;;
  esac
}

verify_file_size_and_sha256() {
  local file_path="$1"
  local label="$2"
  local expected_size="$3"
  local expected_sha="$4"
  [ -f "$file_path" ] || die "missing file for verification: $label"
  local actual_size actual_sha
  actual_size="$(wc -c < "$file_path" | tr -d '[:space:]')"
  if [ "$actual_size" != "$expected_size" ]; then
    die "size mismatch for ${label}: expected ${expected_size} bytes, got ${actual_size} bytes"
  fi
  actual_sha="$(sha256sum "$file_path" | awk '{print $1}')"
  if [ "$actual_sha" != "$expected_sha" ]; then
    die "sha256 mismatch for ${label}: expected ${expected_sha}, got ${actual_sha}"
  fi
}

verify_tar_paths() {
  local archive="$1"
  local bad_line
  bad_line="$(tar -tzf "$archive" | awk '
    /^\// { print; exit 0 }
    /(^|\/)\.\.(\/|$)/ { print; exit 0 }
  ')"
  if [ -n "$bad_line" ]; then
    die "unsafe path inside archive ${archive##*/}: ${bad_line}"
  fi
}

verify_files_sha256_manifest() {
  local runtime_dir="$1"
  local manifest="$runtime_dir/files.sha256"
  [ -f "$manifest" ] || die "missing files.sha256 in $runtime_dir"
  [ -s "$manifest" ] || die "files.sha256 is empty in $runtime_dir"
  awk '
  {
    idx = index($0, "  ")
    if (idx != 65) { print "malformed files.sha256 line " NR > "/dev/stderr"; exit 1 }
    h = substr($0, 1, 64)
    p = substr($0, 67)
    if (length(h) != 64 || h !~ /^[0-9a-f]+$/) { print "invalid hash on line " NR > "/dev/stderr"; exit 1 }
    if (p == "" || substr(p, 1, 1) == "/" || index(p, "\\") > 0) {
      print "unsafe path on line " NR ": " p > "/dev/stderr"; exit 1
    }
    n = split(p, segs, "/")
    for (i = 1; i <= n; i++) {
      if (segs[i] == "" || segs[i] == "." || segs[i] == "..") {
        print "unsafe path on line " NR ": " p > "/dev/stderr"; exit 1
      }
    }
  }
  ' "$manifest" || die "invalid files.sha256 manifest in $runtime_dir"
  (cd "$runtime_dir" && sha256sum -c --quiet files.sha256) \
    || die "files.sha256 verification failed for $runtime_dir"
}

stop_active_child() {
  local pid="${ACTIVE_CHILD_PID:-}"
  ACTIVE_CHILD_PID=""
  [ -n "$pid" ] || return 0
  kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

run_interruptible() {
  local rc=0
  set -m
  "$@" &
  ACTIVE_CHILD_PID=$!
  set +m
  wait "$ACTIVE_CHILD_PID" || rc=$?
  ACTIVE_CHILD_PID=""
  return "$rc"
}

_run_conda_unpack_in_dir() {
  cd "$1" && PYTHONDONTWRITEBYTECODE=1 exec "$2" -B "$3"
}

run_conda_unpack_if_present() {
  local env_dir="$1"
  local py_override="${2:-}"
  local unpack_script="$env_dir/bin/conda-unpack"
  local py_bin="${py_override:-$env_dir/bin/python}"
  if [ ! -f "$unpack_script" ]; then
    return 0
  fi
  [ -x "$py_bin" ] || die "missing executable python for conda-unpack: $py_bin"
  run_interruptible _run_conda_unpack_in_dir "$env_dir" "$py_bin" "$unpack_script" \
    || die "conda-unpack failed for $env_dir"
}

parse_module_conda_envs() {
  local manifest_path="$1"
  [ -f "$manifest_path" ] || return 0
  awk '
  BEGIN { src = "" }
  { src = src $0 "\n" }
  function skip_ws() {
    while (pos <= len) {
      c = substr(src, pos, 1)
      if (c == " " || c == "\t" || c == "\n" || c == "\r") pos++
      else break
    }
  }
  function parse_str(    out, c, esc) {
    pos++; out = ""
    while (pos <= len) {
      c = substr(src, pos, 1); pos++
      if (c == "\"") return out
      if (c == "\\") { esc = substr(src, pos, 1); pos++; out = out esc }
      else out = out c
    }
    exit 0
  }
  function skip_val(    c) {
    skip_ws(); c = substr(src, pos, 1)
    if (c == "\"") { parse_str(); return }
    if (c == "{") {
      pos++; skip_ws()
      if (substr(src, pos, 1) == "}") { pos++; return }
      while (pos <= len) {
        skip_ws(); parse_str(); skip_ws(); pos++; skip_val(); skip_ws()
        c = substr(src, pos, 1)
        if (c == ",") { pos++; continue }
        if (c == "}") { pos++; return }
        exit 0
      }
    } else if (c == "[") {
      pos++; skip_ws()
      if (substr(src, pos, 1) == "]") { pos++; return }
      while (pos <= len) {
        skip_val(); skip_ws(); c = substr(src, pos, 1)
        if (c == ",") { pos++; continue }
        if (c == "]") { pos++; return }
        exit 0
      }
    } else {
      while (pos <= len && substr(src, pos, 1) !~ /[,}\][:space:]]/) pos++
    }
  }
  function is_safe_rel(rel,    n, i, segs) {
    if (rel == "" || substr(rel, 1, 1) == "/" || index(rel, "\\") > 0) return 0
    n = split(rel, segs, "/")
    for (i = 1; i <= n; i++) if (segs[i] == "" || segs[i] == "." || segs[i] == "..") return 0
    return 1
  }
  END {
    len = length(src); pos = 1; skip_ws()
    if (substr(src, pos, 1) != "{") exit 0
    pos++; skip_ws()
    if (substr(src, pos, 1) == "}") exit 0
    while (pos <= len) {
      skip_ws(); k = parse_str(); skip_ws()
      if (substr(src, pos, 1) != ":") exit 0
      pos++; skip_ws()
      if (k == "conda_envs" && substr(src, pos, 1) == "[") {
        pos++; skip_ws()
        if (substr(src, pos, 1) == "]") { pos++; break }
        while (pos <= len) {
          skip_ws()
          if (substr(src, pos, 1) != "\"") exit 1
          v = parse_str()
          if (!is_safe_rel(v)) { print "unsafe conda_envs path: " v > "/dev/stderr"; exit 1 }
          print v
          skip_ws(); c = substr(src, pos, 1)
          if (c == ",") { pos++; continue }
          if (c == "]") { pos++; break }
          exit 1
        }
        break
      } else {
        skip_val()
      }
      skip_ws(); c = substr(src, pos, 1)
      if (c == ",") { pos++; continue }
      if (c == "}") break
      exit 0
    }
  }
  ' "$manifest_path"
}

verify_sibling_bundle_digest() {
  local bundle_path="$1"
  local want_digest="$2"
  local got
  got="$(awk -F'"' '/"digest"[[:space:]]*:/ { print $4; exit }' "$bundle_path")"
  if [ "$got" != "$want_digest" ]; then
    die "bundle.json digest (${got:-missing}) does not match release.json runtime.digest (${want_digest})"
  fi
}

write_entrypoint_script() {
  local bin_dir="$1"
  local target="$2"
  mkdir -p "$bin_dir"
  local tmp_entry
  tmp_entry="$(mktemp "$bin_dir/.msryzen.tmp.XXXXXX")"
  cat > "$tmp_entry" <<'EOF'
#!/usr/bin/env bash
# msryzen-managed-entrypoint
set -euo pipefail

case "${XDG_DATA_HOME:-}" in
  /*) DATA_BASE="$XDG_DATA_HOME" ;;
  *) DATA_BASE="$HOME/.local/share" ;;
esac
DATA_DIR="${DATA_BASE}/msryzen"
CURRENT_JSON="${DATA_DIR}/current.json"

if [ ! -f "$CURRENT_JSON" ]; then
  printf 'msryzen: runtime pointer not found: %s\n' "$CURRENT_JSON" >&2
  exit 1
fi

CURRENT_NAME="$(awk '
  BEGIN { src = "" }
  { src = src $0 "\n" }
  function fail(m) { exit 1 }
  function ws() {
    while (p <= n) {
      c = substr(src, p, 1)
      if (c == " " || c == "\t" || c == "\n" || c == "\r") p++
      else break
    }
  }
  function str(    o, c, e) {
    if (substr(src, p, 1) != "\"") fail()
    p++; o = ""
    while (p <= n) {
      c = substr(src, p, 1); p++
      if (c == "\"") return o
      if (c == "\\") { e = substr(src, p, 1); p++; o = o e }
      else o = o c
    }
    fail()
  }
  END {
    n = length(src); p = 1; ws()
    if (substr(src, p, 1) != "{") fail()
    p++; ws()
    while (1) {
      ws(); k = str(); ws()
      if (substr(src, p, 1) != ":") fail()
      p++; ws()
      c = substr(src, p, 1)
      if (c == "\"") { t[k] = "s"; v[k] = str() }
      else if (substr(src, p, 4) == "null") { t[k] = "n"; p += 4 }
      else fail()
      ws(); c = substr(src, p, 1)
      if (c == ",") { p++; continue }
      if (c == "}") { p++; break }
      fail()
    }
    ws()
    if (p <= n || t["current"] != "s") fail()
    cur = v["current"]
    if (cur == "" || index(cur, "/") > 0 || index(cur, "\\") > 0 || cur == "." || cur == "..") fail()
    print cur
  }
' "$CURRENT_JSON")" || {
  printf 'msryzen: corrupt runtime pointer: %s\n' "$CURRENT_JSON" >&2
  exit 1
}

RUNTIME_DIR="${DATA_DIR}/${CURRENT_NAME}"
PYTHON_BIN="${RUNTIME_DIR}/core/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  printf 'msryzen: runtime python not found: %s\n' "$PYTHON_BIN" >&2
  exit 1
fi

if [ "${1:-}" = "start" ] && [ "$(id -u)" = "0" ]; then
  printf '%s\n' \
    'msryzen: cannot start as root; the bundled PostgreSQL refuses to run as root.' \
    'Install and run MSRyzen as a regular user, for example:' \
    '  useradd -m -s /bin/bash msr' \
    '  su - msr' >&2
  exit 1
fi

export PYTHONPATH="${RUNTIME_DIR}/app${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
# -P: keep the current directory off sys.path so a source checkout cannot shadow the runtime.
exec "$PYTHON_BIN" -P -m topdown_agent.launcher "$@"
EOF
  chmod 0755 "$tmp_entry"
  mv -f "$tmp_entry" "$target"
}

check_platform
check_tools
check_bwrap_sandbox

DATA_BASE="$(resolve_xdg_dir "${XDG_DATA_HOME:-}" "$HOME/.local/share")"
STATE_BASE="$(resolve_xdg_dir "${XDG_STATE_HOME:-}" "$HOME/.local/state")"
DATA_DIR="${DATA_BASE}/msryzen"
STATE_DIR="${STATE_BASE}/msryzen"
BIN_DIR="${HOME}/.local/bin"
ENTRY_SCRIPT="${BIN_DIR}/msryzen"

if [ -n "$OFFLINE_DIR" ]; then
  [ -d "$OFFLINE_DIR" ] || die "offline directory does not exist: $OFFLINE_DIR"
  OFFLINE_DIR="$(cd "$OFFLINE_DIR" && pwd)"
  BASE_URL=""
elif [ -n "$MIRROR_URL" ]; then
  BASE_URL="$MIRROR_URL"
else
  BASE_URL="${DEFAULT_RELEASE_BASE_URL%/}"
fi

# Verify entrypoint ownership early before modifying anything.
check_entrypoint_ownership "$ENTRY_SCRIPT"

mkdir -p "$DATA_DIR"
exec 9>"$DATA_DIR/.install.lock"
if ! flock -n 9; then
  die "another MSRyzen install or update is already in progress ($DATA_DIR/.install.lock)."
fi

# Fail closed if existing current.json or installed.json is corrupt.
OLD_CURRENT=""
OLD_PREVIOUS=""
if [ -e "$DATA_DIR/current.json" ]; then
  CUR_PARSED="$(parse_current_json "$DATA_DIR/current.json")" \
    || die "corrupt runtime pointer: $DATA_DIR/current.json"
  IFS=$'\t' read -r OLD_CURRENT OLD_PREVIOUS <<< "$CUR_PARSED"
fi

declare -A INSTALLED_DIGEST=()
declare -A INSTALLED_VERSION=()
if [ -e "$DATA_DIR/installed.json" ]; then
  INST_PARSED="$(parse_installed_json "$DATA_DIR/installed.json")" \
    || die "corrupt installed module registry: $DATA_DIR/installed.json"
  while IFS=$'\t' read -r m_name m_dig m_ver; do
    [ -n "$m_name" ] || continue
    INSTALLED_DIGEST["$m_name"]="$m_dig"
    INSTALLED_VERSION["$m_name"]="$m_ver"
  done <<< "$INST_PARSED"
fi

STAGE_DIR="$(mktemp -d "$DATA_DIR/.install-stage.XXXXXX")"
NEW_RUNTIME_CLEANUP=""
declare -a NEW_MODULE_CLEANUPS=()

cleanup() {
  local mdir
  stop_active_child
  if [ -n "$NEW_RUNTIME_CLEANUP" ] && [ -d "$NEW_RUNTIME_CLEANUP" ]; then
    rm -rf "$NEW_RUNTIME_CLEANUP"
  fi
  for mdir in "${NEW_MODULE_CLEANUPS[@]+"${NEW_MODULE_CLEANUPS[@]}"}"; do
    [ -d "$mdir" ] && rm -rf "$mdir"
  done
  if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap 'cleanup; exit 129' HUP

MANIFEST_FILE="$STAGE_DIR/release.json"
step "Fetching release information"
fetch_artifact "release.json" "$MANIFEST_FILE"
PARSED_MANIFEST="$(parse_release_json "$MANIFEST_FILE")" || die "invalid release.json"

PRODUCT_VERSION=""
RUNTIME_DIGEST=""
declare -a ARC_FILES=()
declare -a ARC_SIZES=()
declare -a ARC_SHAS=()
declare -a MOD_NAMES=()
declare -a MOD_VERSIONS=()
declare -a MOD_DIGESTS=()
declare -a MOD_FILES=()
declare -a MOD_SIZES=()
declare -a MOD_SHAS=()
declare -a MOD_VENDORS=()

while IFS=$'\t' read -r kind f1 f2 f3 f4 f5 f6 f7 _f8; do
  case "$kind" in
    META)
      PRODUCT_VERSION="$f1"
      RUNTIME_DIGEST="$f2"
      ;;
    ARCHIVE)
      ARC_FILES+=("$f1")
      ARC_SIZES+=("$f2")
      ARC_SHAS+=("$f3")
      ;;
    MODULE)
      MOD_NAMES+=("$f1")
      MOD_VERSIONS+=("$f2")
      MOD_DIGESTS+=("$f3")
      MOD_FILES+=("$f4")
      MOD_SIZES+=("$f5")
      MOD_SHAS+=("$f6")
      MOD_VENDORS+=("$f7")
      ;;
  esac
done <<< "$PARSED_MANIFEST"

[ -n "$PRODUCT_VERSION" ] && [ -n "$RUNTIME_DIGEST" ] || die "release.json missing metadata"
RUNTIME_NAME="runtime-${PRODUCT_VERSION}-${RUNTIME_DIGEST}"
FINAL_RUNTIME="${DATA_DIR}/${RUNTIME_NAME}"

# Determine which modules need installation vs can be skipped (already installed at same digest).
declare -a PENDING_MOD_IDXS=()
declare -a VENDOR_MOD_IDXS=()
if [ "${#MOD_NAMES[@]}" -gt 0 ]; then
  for idx in "${!MOD_NAMES[@]}"; do
    mn="${MOD_NAMES[$idx]}"
    md="${MOD_DIGESTS[$idx]}"
    if [ "${INSTALLED_DIGEST[$mn]:-}" = "$md" ] && [ -d "$DATA_DIR/modules/${mn}-${md}" ]; then
      continue
    fi
    PENDING_MOD_IDXS+=("$idx")
    if [ "${MOD_VENDORS[$idx]}" != "-" ]; then
      VENDOR_MOD_IDXS+=("$idx")
    fi
  done
fi

# Vendor license acceptance prompt before downloading/installing proprietary reader modules.
if [ "${#VENDOR_MOD_IDXS[@]}" -gt 0 ]; then
  printf 'The following modules include proprietary vendor reader libraries requiring license acceptance:\n'
  declare -A SEEN_VENDOR=()
  declare -a VENDOR_LIST=()
  for idx in "${VENDOR_MOD_IDXS[@]}"; do
    mn="${MOD_NAMES[$idx]}"
    mv="${MOD_VERSIONS[$idx]}"
    md="${MOD_DIGESTS[$idx]}"
    mvl="${MOD_VENDORS[$idx]}"
    declare -A MOD_SEEN_VENDOR=()
    mod_v_display=""
    IFS=',' read -r -a v_arr <<< "$mvl"
    for v in "${v_arr[@]}"; do
      if [ -z "${MOD_SEEN_VENDOR[$v]:-}" ]; then
        MOD_SEEN_VENDOR["$v"]=1
        mod_v_display="${mod_v_display:+${mod_v_display}, }${v}"
      fi
      if [ -z "${SEEN_VENDOR[$v]:-}" ]; then
        SEEN_VENDOR["$v"]=1
        VENDOR_LIST+=("$v")
      fi
    done
    unset MOD_SEEN_VENDOR
    printf '  - Module %s (%s): vendors [%s]\n' "$mn" "$mv" "$mod_v_display"
    printf '      vendor license texts: %s/modules/%s-%s/licenses/\n' "$DATA_DIR" "$mn" "$md"
  done
  printf 'Vendor licenses requiring acceptance:\n'
  for v in "${VENDOR_LIST[@]}"; do
    printf '  * %s: %s\n' "$v" "$(vendor_summary "$v")"
  done
  printf 'Open-source third-party notices: %s/app/licenses/THIRD-PARTY-NOTICES.txt\n' "$FINAL_RUNTIME"

  if [ "$ACCEPT_VENDOR_LICENSES" -eq 1 ]; then
    printf 'Vendor licenses accepted via --accept-vendor-licenses.\n'
  else
    ANSWER=""
    if [ -t 0 ]; then
      printf 'Do you accept these vendor licenses? [y/N]: '
      IFS= read -r ANSWER || ANSWER=""
    elif [ -t 1 ] && { exec 3</dev/tty; } 2>/dev/null; then
      printf 'Do you accept these vendor licenses? [y/N]: '
      IFS= read -r ANSWER <&3 || ANSWER=""
      exec 3<&-
    else
      die "refusing to install modules with vendor licenses in non-interactive mode. Pass --accept-vendor-licenses (for piped installs: curl -fsSL <base-url>/install.sh | bash -s -- --accept-vendor-licenses)."
    fi
    case "$ANSWER" in
      y|Y|yes|YES|Yes) ;;
      *) die "vendor licenses were not accepted; aborting installation." ;;
    esac
  fi
fi

# Reuse existing complete runtime when exact version+digest is already verified on disk.
REUSE_RUNTIME=0
if [ -d "$FINAL_RUNTIME" ] && [ -f "$FINAL_RUNTIME/release.json" ]; then
  if verify_files_sha256_manifest "$FINAL_RUNTIME" 2>/dev/null; then
    REUSE_RUNTIME=1
  fi
fi

if [ "$REUSE_RUNTIME" -eq 0 ]; then
  if [ -e "$FINAL_RUNTIME" ]; then
    if [ "$RUNTIME_NAME" = "$OLD_CURRENT" ] || [ "$RUNTIME_NAME" = "$OLD_PREVIOUS" ]; then
      die "active runtime directory is damaged: $FINAL_RUNTIME"
    fi
    rm -rf "$FINAL_RUNTIME"
  fi

  # Download and verify EVERY runtime file before unpacking anything.
  DL_DIR="$STAGE_DIR/downloads"
  mkdir -p "$DL_DIR"
  for idx in "${!ARC_FILES[@]}"; do
    af="${ARC_FILES[$idx]}"
    as="${ARC_SIZES[$idx]}"
    ah="${ARC_SHAS[$idx]}"
    local_file="$DL_DIR/$af"
    step "Downloading $af ($(mib "$as")) [$((idx + 1))/${#ARC_FILES[@]}]"
    fetch_artifact "$af" "$local_file"
    verify_file_size_and_sha256 "$local_file" "$af" "$as" "$ah"
    case "$af" in
      *.tar.gz) verify_tar_paths "$local_file" ;;
    esac
  done

  step "Unpacking runtime"
  RT_STAGE="$STAGE_DIR/runtime"
  mkdir -p "$RT_STAGE"
  for idx in "${!ARC_FILES[@]}"; do
    af="${ARC_FILES[$idx]}"
    local_file="$DL_DIR/$af"
    case "$af" in
      *.tar.gz)
        stem="${af%.tar.gz}"
        mkdir -p "$RT_STAGE/$stem"
        run_interruptible tar -xzf "$local_file" -C "$RT_STAGE/$stem"
        ;;
      *)
        mkdir -p "$(dirname "$RT_STAGE/$af")"
        cp -f "$local_file" "$RT_STAGE/$af"
        ;;
    esac
  done

  if [ ! -f "$RT_STAGE/bundle.json" ]; then
    fetch_artifact "bundle.json" "$RT_STAGE/bundle.json"
    verify_sibling_bundle_digest "$RT_STAGE/bundle.json" "$RUNTIME_DIGEST"
  fi
  if [ ! -f "$RT_STAGE/files.sha256" ]; then
    fetch_artifact "files.sha256" "$RT_STAGE/files.sha256"
  fi

  NEW_RUNTIME_CLEANUP="$FINAL_RUNTIME"
  mv "$RT_STAGE" "$FINAL_RUNTIME"

  step "Relocating Python environments and verifying files"
  run_conda_unpack_if_present "$FINAL_RUNTIME/core"
  run_conda_unpack_if_present "$FINAL_RUNTIME/viewer-env"
  verify_files_sha256_manifest "$FINAL_RUNTIME"

  TMP_REL="$(mktemp "$FINAL_RUNTIME/.release.json.XXXXXX")"
  cp -f "$MANIFEST_FILE" "$TMP_REL"
  chmod 0644 "$TMP_REL"
  mv -f "$TMP_REL" "$FINAL_RUNTIME/release.json"
fi

# Fetch, verify, and unpack pending modules.
mkdir -p "$DATA_DIR/modules"
for idx in "${PENDING_MOD_IDXS[@]+"${PENDING_MOD_IDXS[@]}"}"; do
  mn="${MOD_NAMES[$idx]}"
  mv_ver="${MOD_VERSIONS[$idx]}"
  md="${MOD_DIGESTS[$idx]}"
  mf="${MOD_FILES[$idx]}"
  ms="${MOD_SIZES[$idx]}"
  mh="${MOD_SHAS[$idx]}"
  final_mod="$DATA_DIR/modules/${mn}-${md}"

  if [ ! -d "$final_mod" ]; then
    local_mod="$STAGE_DIR/downloads/modules/$mf"
    step "Installing module $mn $mv_ver ($(mib "$ms"))"
    fetch_artifact "$mf" "$local_mod"
    verify_file_size_and_sha256 "$local_mod" "$mf" "$ms" "$mh"
    verify_tar_paths "$local_mod"
    mod_stage="$STAGE_DIR/modules/${mn}-${md}"
    mkdir -p "$mod_stage"
    run_interruptible tar -xzf "$local_mod" -C "$mod_stage"
    NEW_MODULE_CLEANUPS+=("$final_mod")
    mv "$mod_stage" "$final_mod"
    MOD_CONDA_ENVS="$(parse_module_conda_envs "$final_mod/manifest.json")" \
      || die "invalid conda_envs in $final_mod/manifest.json"
    if [ -n "$MOD_CONDA_ENVS" ]; then
      while IFS= read -r env_rel; do
        [ -n "$env_rel" ] || continue
        run_conda_unpack_if_present "$final_mod/$env_rel" "$FINAL_RUNTIME/core/bin/python"
      done <<< "$MOD_CONDA_ENVS"
    fi
    run_conda_unpack_if_present "$final_mod" "$FINAL_RUNTIME/core/bin/python"
  fi
  INSTALLED_DIGEST["$mn"]="$md"
  INSTALLED_VERSION["$mn"]="$mv_ver"
done

# Atomically write installed.json.
TMP_INST="$(mktemp "$DATA_DIR/.installed.json.XXXXXX")"
{
  printf '{\n  "schema": 1,\n  "modules": {'
  first=1
  if [ "${#INSTALLED_DIGEST[@]}" -gt 0 ]; then
    while IFS= read -r mn; do
      [ -n "$mn" ] || continue
      if [ "$first" -eq 1 ]; then
        printf '\n'
        first=0
      else
        printf ',\n'
      fi
      printf '    "%s": {\n      "digest": "%s",\n      "version": "%s"\n    }' \
        "$(json_escape "$mn")" \
        "$(json_escape "${INSTALLED_DIGEST[$mn]}")" \
        "$(json_escape "${INSTALLED_VERSION[$mn]}")"
    done < <(printf '%s\n' "${!INSTALLED_DIGEST[@]}" | LC_ALL=C sort)
  fi
  if [ "$first" -eq 1 ]; then
    printf '}\n}\n'
  else
    printf '\n  }\n}\n'
  fi
} > "$TMP_INST"
chmod 0600 "$TMP_INST"
mv -f "$TMP_INST" "$DATA_DIR/installed.json"

# Atomically write source.json for subsequent update / tools install calls.
TMP_SRC="$(mktemp "$DATA_DIR/.source.json.XXXXXX")"
if [ -n "$OFFLINE_DIR" ]; then
  printf '{\n  "base_url": null,\n  "offline_dir": "%s"\n}\n' "$(json_escape "$OFFLINE_DIR")" > "$TMP_SRC"
else
  printf '{\n  "base_url": "%s",\n  "offline_dir": null\n}\n' "$(json_escape "$BASE_URL")" > "$TMP_SRC"
fi
chmod 0600 "$TMP_SRC"
mv -f "$TMP_SRC" "$DATA_DIR/source.json"

# Atomically switch current.json (keep previous generation).
if [ -z "$OLD_CURRENT" ]; then
  NEW_PREVIOUS=""
elif [ "$OLD_CURRENT" = "$RUNTIME_NAME" ]; then
  NEW_PREVIOUS="$OLD_PREVIOUS"
else
  NEW_PREVIOUS="$OLD_CURRENT"
fi

TMP_CUR="$(mktemp "$DATA_DIR/.current.json.XXXXXX")"
if [ -n "$NEW_PREVIOUS" ]; then
  printf '{\n  "current": "%s",\n  "previous": "%s"\n}\n' \
    "$(json_escape "$RUNTIME_NAME")" "$(json_escape "$NEW_PREVIOUS")" > "$TMP_CUR"
else
  printf '{\n  "current": "%s",\n  "previous": null\n}\n' \
    "$(json_escape "$RUNTIME_NAME")" > "$TMP_CUR"
fi
chmod 0600 "$TMP_CUR"
mv -f "$TMP_CUR" "$DATA_DIR/current.json"

# Installation is committed; do not roll back staged directories in cleanup trap.
NEW_RUNTIME_CLEANUP=""
NEW_MODULE_CLEANUPS=()

# Install managed entrypoint script.
write_entrypoint_script "$BIN_DIR" "$ENTRY_SCRIPT"

# Import bundled offline tool packs (situation-1 path) when shipped in the runtime bundle.
PACKS_OFFLINE_DIR=""
if [ -d "$FINAL_RUNTIME/packs-offline" ]; then
  PACKS_OFFLINE_DIR="$FINAL_RUNTIME/packs-offline"
elif [ -d "$FINAL_RUNTIME/app/packs-offline" ]; then
  PACKS_OFFLINE_DIR="$FINAL_RUNTIME/app/packs-offline"
fi
if [ -n "$PACKS_OFFLINE_DIR" ] && [ -f "$PACKS_OFFLINE_DIR/manifest-linux-64.json" ] && [ -x "$FINAL_RUNTIME/core/bin/python" ]; then
  step "Importing bundled offline tool packs"
  PYTHONPATH="$FINAL_RUNTIME/app" \
  PYTHONDONTWRITEBYTECODE=1 \
  MSRYZEN_DATA_DIR="$DATA_DIR" \
  STUDIO_STATE_DIR="$STATE_DIR" \
    "$FINAL_RUNTIME/core/bin/python" -P -m topdown_agent.service.tool_supply \
    import-offline "$PACKS_OFFLINE_DIR" \
    --state-dir "$STATE_DIR" \
    --tools-root "$DATA_DIR/tools" \
    --platform linux-64
fi

printf 'Installed MSRyzen %s (%s) into %s\n' "$PRODUCT_VERSION" "$RUNTIME_NAME" "$DATA_DIR"
printf 'Entrypoint installed at %s\n' "$ENTRY_SCRIPT"
case ":${PATH:-}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    printf '\nNote: %s is not on your PATH.\n' "$BIN_DIR"
    printf 'Add the following line to your ~/.bashrc or ~/.profile:\n'
    printf '  export PATH="%s:$PATH"\n' "$BIN_DIR"
    ;;
esac
}
