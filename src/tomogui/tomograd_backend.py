"""tomograd-native mode: schema model and config helpers (no Qt).

Everything here is derived at runtime from tomograd's public introspection API
(``tomograd.agent.tools``: ``config_schema``, ``list_methods``, ``describe``,
``default_config``, ``validate_config``, ...), so a method or option added to
tomograd shows up in TomoGUI without code changes.

TomoGUI runs in the same conda env as tomograd for this mode. When tomograd
cannot be imported (e.g. the TomoCuPy-env install), :func:`available` returns
False and the GUI simply does not offer the tomograd mode.
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

UNSET = object()          # "leave at the default" (widget empty)

_tools = None
_import_error: Optional[str] = None


def tools():
    """``tomograd.agent.tools`` (imported lazily), or None if unavailable."""
    global _tools, _import_error
    if _tools is None and _import_error is None:
        try:
            from tomograd.agent import tools as t   # public API only
            _tools = t
        except Exception as e:                      # pragma: no cover - env dependent
            _import_error = f"{type(e).__name__}: {e}"
    return _tools


def available() -> bool:
    return tools() is not None


def import_error() -> Optional[str]:
    tools()
    return _import_error


def runner_exe() -> str:
    """Executable that the Try / Full buttons call in tomograd mode.

    ``tomogui-tomograd`` (console script of this package) from the env TomoGUI
    runs in, else from PATH."""
    cand = os.path.join(os.path.dirname(sys.executable), "tomogui-tomograd")
    if os.name == "nt":
        cand = os.path.join(os.path.dirname(sys.executable), "Scripts", "tomogui-tomograd.exe")
    if os.path.exists(cand):
        return cand
    return shutil.which("tomogui-tomograd") or "tomogui-tomograd"


# ---------------------------------------------------------------------------
# Field model
# ---------------------------------------------------------------------------

@dataclass
class FieldSpec:
    key: str                         # dotted config key (or param name for method params)
    label: str
    kind: str                        # bool | int | float | str | choice | text | group | method
    default: Any = None
    choices: List[Any] = field(default_factory=list)
    nullable: bool = False
    required: bool = False
    unit: Optional[str] = None
    description: str = ""
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    children: List["FieldSpec"] = field(default_factory=list)   # kind == group
    method_kind: Optional[str] = None                           # kind == method
    scale: float = 1.0               # config value = shown value * scale (e.g. mm shown, m stored)
    config_unit: Optional[str] = None
    editable: bool = False           # choice that also accepts typed values (e.g. Union[bool, str])
    # kind == group: an optional object (anyOf[object, null|bool]) is a checkable group box
    optional: bool = False
    default_on: bool = True          # checked at the default
    off_value: Any = None            # config value when unchecked (None or False)
    length: Optional[int] = None     # kind == numbers: required number of elements (None: any)
    item_type: str = "number"        # kind == numbers: number | integer
    is_path: bool = False            # a file / directory path: browse button, made absolute

    def numbers_hint(self) -> str:
        """Element order of a fixed-length number list (e.g. ASTRA vector rows)."""
        if self.length == 12:
            return "rx ry rz | dx dy dz | ux uy uz | vx vy vz (ASTRA order)"
        if self.length == 3:
            return "x, y, z"
        if self.length == 2:
            return "u, v" if self.key.endswith(("_px", "_mm")) else "2 numbers"
        return "numbers, comma separated"

    def tooltip(self) -> str:
        parts = [f"<b>{self.key}</b>"]
        if self.description:
            parts.append(self.description)
        meta = []
        if self.unit:
            meta.append(f"unit: {self.unit}" + (f" (stored in {self.config_unit})" if self.config_unit else ""))
        if self.default is not None or self.nullable:
            meta.append(f"default: {self.default!r}")
        if self.minimum is not None or self.maximum is not None:
            meta.append(f"range: [{'' if self.minimum is None else self.minimum}, "
                        f"{'' if self.maximum is None else self.maximum}]")
        if self.choices:
            meta.append("choices: " + ", ".join(str(c) for c in self.choices))
        if self.required:
            meta.append("required")
        if meta:
            parts.append("; ".join(meta))
        return "<br>".join(parts)


def _types(p: Dict[str, Any]) -> List[str]:
    t = p.get("type")
    if t is None:
        return []
    return list(t) if isinstance(t, list) else [t]


def _is_method_obj(v: Dict[str, Any]) -> bool:
    props = v.get("properties") or {}
    return v.get("type") == "object" and "method" in props and "params" in props


# number lists whose length tomograd does not declare (minItems / maxItems) yet
_KNOWN_LENGTHS = {"geometry.vector": 12, "geometry.axis": 3}
_PATH_SUFFIXES = ("_file", "_path", "_dir")


def is_path_key(key: str) -> bool:
    """Config keys / method parameters that hold a file or directory path."""
    name = key.rsplit(".", 1)[-1]
    return name.endswith(_PATH_SUFFIXES) or key in ("geometry.angles", "input.mosaic.pattern")


def _numbers_spec(key, name, v, default, nullable, unit, desc):
    it = (v.get("items") or {}).get("type")
    it = [t for t in (it if isinstance(it, list) else [it]) if t != "null"]
    if it not in (["number"], ["integer"]):
        return None
    n = v.get("maxItems") if v.get("minItems") == v.get("maxItems") else None
    if n is None:
        n = _KNOWN_LENGTHS.get(key)
    if n is None and isinstance(default, list) and default and v.get("type") == "array" and not nullable:
        n = len(default)
    return FieldSpec(key, name, "numbers", default=default, nullable=nullable, unit=unit, description=desc,
                     length=n, item_type=it[0])


def field_from_schema(key: str, p: Dict[str, Any]) -> Optional[FieldSpec]:
    """FieldSpec of one JSON-schema property (None: not representable)."""
    f = _field_from_schema(key, p)
    if f is not None and f.kind in ("str", "text") and is_path_key(key):
        f.is_path = True
    return f


def _field_from_schema(key: str, p: Dict[str, Any]) -> Optional[FieldSpec]:
    name = key.rsplit(".", 1)[-1]
    desc = p.get("description", "") or ""
    unit = p.get("x-unit")
    default = p.get("default")
    if "anyOf" in p:
        variants = p["anyOf"]
        for v in variants:
            if _is_method_obj(v):
                choices = list(v["properties"]["method"].get("enum", []))
                d = v["properties"]["method"].get("default", "none")
                return FieldSpec(key, name, "method", default=d, choices=choices,
                                 description=desc or v.get("description", ""),
                                 method_kind=name)
        has_null = any(v.get("type") == "null" for v in variants)
        has_bool = any(v.get("type") == "boolean" for v in variants)
        for v in variants:
            # an object variant becomes a sub-form only when the default is that
            # object (outliers, multiscale); otherwise (e.g. geometry.angles:
            # path | list | {start, stop, count}) a YAML text field is clearer
            vdef = default if isinstance(default, dict) else v.get("default")
            if v.get("type") == "object" and v.get("properties") and isinstance(vdef, dict):
                f = field_from_schema(key, dict(v, default=vdef,
                                                description=desc or v.get("description", "")))
                if f is not None:
                    f.nullable = has_null
                    if isinstance(default, dict) and (has_null or has_bool):
                        # e.g. output.multiscale: {levels, downsample} | false -> checked group, unchecked = false
                        f.optional, f.default_on, f.off_value = True, True, (False if has_bool else None)
                return f
            # anyOf[object, null] with a null default (input.mosaic): a checkable group, unchecked = null
            if (v.get("type") == "object" and v.get("properties") and default is None
                    and all(x is v or x.get("type") == "null" for x in variants)):
                f = field_from_schema(key, dict(v, description=desc or v.get("description", "")))
                if f is not None:
                    f.nullable = True
                    f.optional, f.default_on, f.off_value = True, False, None
                return f
        # [numbers] | null (input.rows, geometry.volume_shape_yx, geometry.vector ...): comma-separated numbers
        arrays = [v for v in variants if v.get("type") == "array"]
        if len(arrays) == 1 and all(v is arrays[0] or v.get("type") == "null" for v in variants):
            f = _numbers_spec(key, name, arrays[0], default, True, unit, desc)
            if f is not None:
                return f
        consts = [v["const"] for v in variants if "const" in v]
        nullable = has_null or default is None
        # const strings and booleans only (e.g. input.mosaic.refine: auto | true | false) -> a choice
        if consts and has_bool and all("const" in v or v.get("type") in ("boolean", "null") for v in variants):
            return FieldSpec(key, name, "choice", default=default, choices=consts + [True, False],
                             nullable=has_null, unit=unit, description=desc)
        return FieldSpec(key, name, "text", default=default, nullable=nullable, unit=unit,
                         description=desc + (f" (also: {', '.join(map(str, consts))})" if consts else ""))
    if "enum" in p:
        choices = list(p["enum"])
        nullable = None in choices
        return FieldSpec(key, name, "choice", default=default,
                         choices=[c for c in choices if c is not None], nullable=nullable,
                         unit=unit if unit and "|" not in str(unit) else None, description=desc)
    types = _types(p)
    nullable = "null" in types
    core = [t for t in types if t != "null"]
    lo = p.get("minimum", p.get("exclusiveMinimum"))
    hi = p.get("maximum", p.get("exclusiveMaximum"))
    if core == ["object"]:
        props = p.get("properties")
        if not props:                        # free-form dict (e.g. input.raw): YAML text
            return FieldSpec(key, name, "text", default=default, nullable=nullable or default is None,
                             unit=unit, description=desc + " (YAML mapping, e.g. {key: value})")
        children = []
        for k, sub in props.items():
            if "default" not in sub and isinstance(default, dict) and k in default:
                sub = dict(sub, default=default[k])
            f = field_from_schema(f"{key}.{k}", sub)
            if f is not None:
                children.append(f)
        return FieldSpec(key, name, "group", default=default, children=children, description=desc)
    if core == ["boolean"]:
        return FieldSpec(key, name, "bool", default=bool(default) if default is not None else False,
                         description=desc)
    if core == ["array"]:
        f = _numbers_spec(key, name, p, default, nullable, unit, desc)
        if f is not None:
            return f
    if sorted(core) == ["boolean", "string"]:
        # Union[bool, str] (e.g. output.fsync: auto | true | false): a choice that also takes other strings
        choices = ([default] if isinstance(default, str) else []) + [True, False]
        return FieldSpec(key, name, "choice", default=default, choices=choices, nullable=nullable,
                         unit=unit, description=desc, editable=True)
    if core == ["integer"] and not nullable:
        return FieldSpec(key, name, "int", default=default, unit=unit, description=desc,
                         minimum=lo, maximum=hi)
    if core in (["integer"], ["number"]):
        return FieldSpec(key, name, "float" if core == ["number"] else "int", default=default,
                         nullable=nullable, unit=unit, description=desc, minimum=lo, maximum=hi)
    if core == ["string"]:
        return FieldSpec(key, name, "str", default=default, nullable=nullable, unit=unit,
                         description=desc)
    return FieldSpec(key, name, "text", default=default, nullable=True, unit=unit, description=desc)


def display_unit(name: str, unit: Optional[str]):
    """(shown unit, scale) for metre-valued parameters: ``*distance*`` in mm, pixel/voxel sizes in µm."""
    if unit != "m":
        return None
    n = name.lower()
    if "distance" in n or n in ("dist", "z", "z1", "z2"):
        return "mm", 1e-3
    if "pixel" in n or "voxel" in n or n.endswith("size"):
        return "µm", 1e-6
    return None


def field_from_param(p: Dict[str, Any], key: Optional[str] = None,
                     default_override: Any = UNSET) -> FieldSpec:
    """FieldSpec of one method parameter from ``describe(kind:name)['params']``."""
    name = p["name"]
    default = p.get("default") if default_override is UNSET else default_override
    types = p.get("type")
    types = list(types) if isinstance(types, list) else [types]
    nullable = "null" in types or (default is None and not p.get("required"))
    core = [t for t in types if t not in ("null", None)]
    common = dict(unit=p.get("unit"), description=p.get("description", "") or "",
                  required=bool(p.get("required")), minimum=p.get("min"), maximum=p.get("max"))
    # beamline units in the GUI (as on the TomoCuPy tabs): distances in mm and pixel sizes in µm, stored in metres
    disp = display_unit(name, p.get("unit"))
    if disp is not None:
        u, sc = disp
        common.update(unit=u, config_unit=p.get("unit"), scale=sc,
                      minimum=None if p.get("min") is None else p["min"] / sc,
                      maximum=None if p.get("max") is None else p["max"] / sc)
    if p.get("choices"):
        choices = list(p["choices"])
        if default is not None and default not in choices:
            choices.insert(0, default)
        return FieldSpec(key or name, name, "choice", default=default, choices=choices,
                         nullable=nullable, **common)
    if core == ["boolean"]:
        return FieldSpec(key or name, name, "bool", default=bool(default), **common)
    if sorted(core) == ["boolean", "string"]:
        choices = ([default] if isinstance(default, str) else []) + [True, False]
        return FieldSpec(key or name, name, "choice", default=default, choices=choices,
                         nullable=nullable, editable=True, **common)
    if core == ["integer"]:
        return FieldSpec(key or name, name, "int", default=default,
                         nullable=nullable or default is None, **common)
    if core == ["number"]:
        return FieldSpec(key or name, name, "float", default=default, nullable=nullable, **common)
    if core == ["string"]:
        return FieldSpec(key or name, name, "str", default=default, nullable=nullable,
                         is_path=is_path_key(name), **common)
    return FieldSpec(key or name, name, "text", default=default, nullable=True, **common)


def normalize_path(v: Any) -> Any:
    """A typed / pasted path as an absolute path: quotes and file:// removed, ~ expanded. Relative paths are
    taken from TomoGUI's working directory, as the in-GUI checks see them (tomograd itself would resolve them
    against the directory of the config file, which for Full is the Recon Folder)."""
    if not isinstance(v, str) or not v.strip() or v.strip().lower() in ("default", "auto", "none", "null"):
        return v
    t = v.strip().strip("'\"")
    if t.startswith("file://"):
        t = t[len("file://"):]
    if any(c in t for c in "*?["):                 # glob pattern (input.mosaic.pattern): only expand ~
        return os.path.expanduser(t)
    return os.path.abspath(os.path.expanduser(t))


# ---------------------------------------------------------------------------
# Schema access (cached)
# ---------------------------------------------------------------------------

_cache: Dict[str, Any] = {}


def schema() -> Dict[str, Any]:
    if "schema" not in _cache:
        r = tools().config_schema()
        _cache["schema"] = r["schema"] if r.get("ok") else {"properties": {}}
    return _cache["schema"]


def section_props(section: str) -> Dict[str, Any]:
    return (schema().get("properties", {}).get(section) or {}).get("properties", {}) or {}


def method_summaries(kind: str) -> Dict[str, str]:
    key = f"methods:{kind}"
    if key not in _cache:
        r = tools().list_methods(kind)
        out = {}
        if r.get("ok"):
            for m in (r.get("kinds", {}).get(kind) or r.get("methods") or []):
                out[m["name"]] = m.get("summary", "")
        _cache[key] = out
    return _cache[key]


def describe(kind: str, name: str) -> Dict[str, Any]:
    """``describe('kind:name')['description']`` or {} (unknown / no params)."""
    key = f"describe:{kind}:{name}"
    if key not in _cache:
        r = tools().describe(f"{kind}:{name}")
        _cache[key] = r.get("description", {}) if r.get("ok") else {}
    return _cache[key]


def algorithm_param_key(algo_desc: Dict[str, Any], pname: str) -> str:
    """Config key of an algorithm parameter (``config`` mapping of describe())."""
    cfgmap = algo_desc.get("config") or {}
    if pname == "iterations" and cfgmap.get("iterations"):
        return cfgmap["iterations"]
    target = cfgmap.get("params", "reconstruction.params")
    if target.endswith(".*"):
        sec = target[:-2]
        if pname in section_props(sec.split(".")[0]):
            return f"{sec}.{pname}"
        return f"{sec}.params.{pname}"
    return f"{target}.{pname}"


def schema_default(dotted: str) -> Any:
    parts = dotted.split(".")
    node = schema()
    for p in parts:
        props = node.get("properties") if isinstance(node, dict) else None
        if props is None or p not in props:
            # pick the object variant of an anyOf
            if isinstance(node, dict) and "anyOf" in node:
                for v in node["anyOf"]:
                    if v.get("properties") and p in v["properties"]:
                        node = v["properties"][p]
                        break
                else:
                    return None
                continue
            return None
        node = props[p]
    return node.get("default") if isinstance(node, dict) else None


# ---------------------------------------------------------------------------
# Dotted-key helpers
# ---------------------------------------------------------------------------

def get_path(d: Dict[str, Any], dotted: str, default: Any = UNSET) -> Any:
    node: Any = d
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def set_path(d: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = d
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def expand(overrides: Dict[str, Any]) -> Dict[str, Any]:
    """{'a.b': 1, 'a.c': 2} -> {'a': {'b': 1, 'c': 2}}."""
    out: Dict[str, Any] = {}
    for k in sorted(overrides):
        set_path(out, k, copy.deepcopy(overrides[k]))
    return out


def deep_merge(base: Dict[str, Any], top: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (top or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "params":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def normalize_method(v: Any) -> Dict[str, Any]:
    """Method-selector config value -> {'method': str, 'params': dict}."""
    if v is None or v is False:
        return {"method": "none", "params": {}}
    if isinstance(v, str):
        return {"method": v, "params": {}}
    if isinstance(v, dict):
        return {"method": v.get("method", "none") or "none", "params": dict(v.get("params") or {})}
    return {"method": "none", "params": {}}


def build_config(input_path: str, output_path: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Complete config via ``tools.default_config`` (raises RuntimeError on failure)."""
    r = tools().default_config(input_path, output_path, overrides=dict(overrides or {}))
    if not r.get("ok"):
        err = r.get("error", {})
        raise RuntimeError(f"{err.get('message')} ({err.get('hint')})")
    return r["config"]


def match_issue_key(issue: str, keys: List[str]) -> Optional[str]:
    """Longest widget key that an issue message starts with (``'a.b: ...'``)."""
    best = None
    for k in keys:
        if issue.startswith(k) and (len(issue) == len(k) or issue[len(k)] in " :.[,=<>"):
            if best is None or len(k) > len(best):
                best = k
    return best


def keys_mentioned(issue: str, keys: List[str]) -> List[str]:
    """Widget keys named anywhere in an issue message (whole dotted names)."""
    import re
    return [k for k in keys if re.search(r"(?<![\w.])" + re.escape(k) + r"(?![\w])", issue)]


def format_find_center(r: Dict[str, Any]) -> str:
    """One readable paragraph of a ``find_center`` result."""
    if not r.get("ok"):
        e = r.get("error", {})
        return f"find_center failed: {e.get('message')} - {e.get('hint')}"
    used = r.get("method_used") or r.get("method")
    meth = f"{used}" + (f", requested {r.get('method')}" if r.get("method") and used != r.get("method") else "")
    lines = [f"centre {r.get('center'):.2f} px  (method {meth}, "
             f"confidence {r.get('confidence', '?')}, score {r.get('confidence_score', '?')})"]
    if r.get("note"):
        lines.append(f"note: {r['note']}")
    if r.get("warning"):
        lines.append(f"warning: {r['warning']}")
    cc = r.get("cross_check") or {}
    if cc:
        lines.append(f"cross-check pc: {cc.get('pc')}  (difference {cc.get('difference_px')} px)")
    byrow = r.get("center_by_row") or {}
    if byrow:
        lines.append("by row: " + ", ".join(f"{k}: {v}" for k, v in byrow.items()))
    spread = r.get("row_spread_px")
    if spread is not None and spread > 1.0:
        lines.append(f"WARNING: centre varies by {spread:.1f} px between rows - tilted rotation axis?")
    for w in (r.get("warnings") or []):
        lines.append(f"warning: {w}")
    if r.get("hint"):
        lines.append(f"hint: {r['hint']}")
    return "\n".join(lines)


# what to do for the common tomograd failures (error code -> advice shown with the message)
ERROR_ADVICE = {
    "output_exists": "the output exists from a run with a different config: choose a new Recon Folder / output "
                     "path, or tick 'Overwrite existing outputs' (Output tab) to replace it",
    "output_not_allowed": "the output directory is not writable or not allowed: choose another Recon Folder",
    "output_inside_input": "the output must not be inside the raw-data directory: choose another Recon Folder",
    "resource_insufficient": "not enough memory or disk (disk full?): free space, choose another Recon Folder, "
                             "or lower reconstruction.output_chunk_slices / enable tiling",
}
EXIT_ADVICE = {2: "configuration or output-path problem (see the message above; output exists / not writable: "
                  "new Recon Folder or 'Overwrite existing outputs')",
               3: "input data problem (file unreadable or inconsistent)",
               4: "resource problem (memory or disk full): free space or use a smaller chunk / tiling",
               75: "stopped before the time limit: run Full again to resume"}


def error_advice(code) -> str:
    """Advice for an error code (string) or a process exit code (int); '' when there is none."""
    return (ERROR_ADVICE.get(code) if isinstance(code, str) else EXIT_ADVICE.get(code)) or ""


def format_verify(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        e = r.get("error", {})
        return f"verify failed: {e.get('message')}\nhint: {e.get('hint')}"
    lines = [f"verification: {str(r.get('status')).upper()}"]
    for k, v in (r.get("checks") or {}).items():
        lines.append(f"  {k}: {v.get('status', v) if isinstance(v, dict) else v}")
    if r.get("rerun_chunks"):
        lines.append(f"chunks to re-run: {r['rerun_chunks']}")
    for a in r.get("actions") or []:
        lines.append(f"action: {a}")
    return "\n".join(lines)


def format_estimate(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        e = r.get("error", {})
        return f"estimate_resources failed: {e.get('message')} - {e.get('hint')}"
    mem = r.get("memory", {})
    disk = r.get("disk", {})
    t = r.get("time", {})
    ch = r.get("chunking", {})

    def gib(b):
        return "?" if b is None else f"{b / 2**30:.2f} GiB"
    lines = [
        f"output {r.get('output', {}).get('volume_shape_zyx')} {r.get('output', {}).get('dtype')} "
        f"-> {r.get('output', {}).get('format')}",
        f"device memory per chunk {gib(mem.get('device_bytes_per_chunk'))}, host {gib(mem.get('host_bytes'))}"
        f" (devices {r.get('devices')})",
        f"disk (uncompressed bound) {gib(disk.get('output_bytes_uncompressed'))}, free {gib(disk.get('free_bytes'))}"
        + ("" if disk.get("sufficient", True) else "  ** NOT ENOUGH DISK **"),
        f"time ~{t.get('estimated_seconds', 0):.1f} s ({t.get('confidence', 'rough')})",
    ]
    if ch.get("plan_text"):
        lines.append(ch["plan_text"])
    return "\n".join(lines)
