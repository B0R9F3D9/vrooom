#!/usr/bin/env python3

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spec-driven SPIR-V Rust grammar & decoder-table generator for VROOOM.

Consumes KhronosGroup/SPIRV-Headers JSON grammars:
  - third_party/SPIRV-Headers/include/spirv/unified1/spirv.core.grammar.json
  - third_party/SPIRV-Headers/include/spirv/unified1/extinst.glsl.std.450.grammar.json

Emits:
  - crates/vrooom-spirv/src/generated/grammar.rs
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPIRV_DIR = REPO_ROOT / "third_party" / "SPIRV-Headers" / "include" / "spirv" / "unified1"
CORE_JSON = SPIRV_DIR / "spirv.core.grammar.json"
GLSL450_JSON = SPIRV_DIR / "extinst.glsl.std.450.grammar.json"
OUT_FILE = REPO_ROOT / "crates" / "vrooom-spirv" / "src" / "generated" / "grammar.rs"

# ValueEnums to emit as strongly-typed #[repr(u32)] enums (with duplicate aliases as assoc consts)
VALUE_ENUMS = [
    "SourceLanguage",
    "ExecutionModel",
    "AddressingModel",
    "MemoryModel",
    "ExecutionMode",
    "StorageClass",
    "Dim",
    "SamplerAddressingMode",
    "SamplerFilterMode",
    "ImageFormat",
    "FPRoundingMode",
    "LinkageType",
    "AccessQualifier",
    "Decoration",
    "BuiltIn",
    "Scope",
    "GroupOperation",
    "Capability",
]

# BitEnums to emit as #[repr(transparent)] bitflag structs
BIT_ENUMS = [
    "ImageOperands",
    "FPFastMathMode",
    "SelectionControl",
    "LoopControl",
    "FunctionControl",
    "MemorySemantics",
    "MemoryAccess",
]


def sanitize_variant(name: str) -> str:
    """Turn a SPIR-V enumerant name into a valid Rust PascalCase identifier."""
    if name[0].isdigit():
        name = "Dim" + name if name in ("1D", "2D", "3D") else "V" + name
    # Replace non-alphanumeric chars
    name = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return name


def sanitize_const(name: str) -> str:
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^A-Za-z0-9_]", "_", s).upper()
    if s[0].isdigit():
        s = "V_" + s
    return s


def emit_value_enum(lines: list[str], kind_name: str, enumerants: list[dict]) -> None:
    seen_values: dict[int, str] = {}
    canonical: list[tuple[str, int]] = []
    aliases: list[tuple[str, str]] = []
    used_names: set[str] = set()

    for e in enumerants:
        val = int(e["value"], 0) if isinstance(e["value"], str) else int(e["value"])
        vname = sanitize_variant(e["enumerant"])
        if vname in used_names:
            continue
        used_names.add(vname)
        if val in seen_values:
            aliases.append((vname, seen_values[val]))
        else:
            seen_values[val] = vname
            canonical.append((vname, val))

    lines.extend([
        "#[repr(u32)]",
        "#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]",
        f"pub enum {kind_name} {{",
    ])
    for vname, val in canonical:
        lines.append(f"    {vname} = {val},")
    lines.append("}")
    lines.append("")
    lines.append(f"impl {kind_name} {{")
    for alias_name, target_name in aliases:
        const_name = sanitize_const(alias_name)
        lines.append(f"    pub const {const_name}: Self = Self::{target_name};")
    if aliases:
        lines.append("")
    lines.append("    pub const fn from_u32(v: u32) -> Option<Self> {")
    lines.append("        match v {")
    for vname, val in canonical:
        lines.append(f"            {val} => Some(Self::{vname}),")
    lines.append("            _ => None,")
    lines.append("        }")
    lines.append("    }")
    lines.append("}")
    lines.append("")


def emit_bit_enum(lines: list[str], kind_name: str, enumerants: list[dict]) -> None:
    lines.extend([
        "#[repr(transparent)]",
        "#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]",
        f"pub struct {kind_name}(pub u32);",
        "",
        f"impl {kind_name} {{",
    ])
    used: set[str] = set()
    for e in enumerants:
        val = int(e["value"], 0) if isinstance(e["value"], str) else int(e["value"])
        cname = sanitize_const(e["enumerant"])
        if cname in used:
            continue
        used.add(cname)
        lines.append(f"    pub const {cname}: Self = Self(0x{val:08X});")
    lines.extend([
        "",
        "    pub const fn contains(self, other: Self) -> bool {",
        "        (self.0 & other.0) == other.0",
        "    }",
        "}",
        "",
    ])


def main() -> None:
    core = json.loads(CORE_JSON.read_text())
    glsl450 = json.loads(GLSL450_JSON.read_text())

    magic = int(core["magic_number"], 0)
    major = int(core["major_version"])
    minor = int(core["minor_version"])
    rev = int(core["revision"])

    lines: list[str] = [
        "// Copyright 2026 Google LLC",
        "//",
        '// Licensed under the Apache License, Version 2.0 (the "License");',
        "// you may not use this file except in compliance with the License.",
        "// You may obtain a copy of the License at",
        "//",
        "//     https://www.apache.org/licenses/LICENSE-2.0",
        "//",
        "// Unless required by applicable law or agreed to in writing, software",
        '// distributed under the License is distributed on an "AS IS" BASIS,',
        "// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
        "// See the License for the specific language governing permissions and",
        "// limitations under the License.",
        "",
        "// @generated by scripts/gen_spirv.py from third_party/SPIRV-Headers JSON grammars",
        "// DO NOT EDIT BY HAND.",
        "#![allow(dead_code, non_camel_case_types, non_upper_case_globals, clippy::all)]",
        "",
        f"pub const SPIRV_MAGIC: u32 = 0x{magic:08X};",
        f"pub const SPIRV_VERSION_MAJOR: u32 = {major};",
        f"pub const SPIRV_VERSION_MINOR: u32 = {minor};",
        f"pub const SPIRV_VERSION_REVISION: u32 = {rev};",
        "",
        "/// Metadata for zero-allocation SPIR-V instruction decoding.",
        "#[derive(Copy, Clone, Debug)]",
        "pub struct OpInfo {",
        "    pub op: Op,",
        "    pub name: &'static str,",
        "    pub has_result_type: bool,",
        "    pub has_result_id: bool,",
        "    pub fixed_operand_count: u8,",
        "}",
        "",
    ]

    # Emit Op enum (deduplicating aliased opcodes)
    seen_ops: dict[int, str] = {}
    canonical_ops: list[tuple[str, int, dict]] = []
    op_aliases: list[tuple[str, str]] = []
    used_op_names: set[str] = set()

    for inst in core["instructions"]:
        code = int(inst["opcode"])
        raw_name = inst["opname"]
        vname = raw_name[2:] if raw_name.startswith("Op") else raw_name
        vname = sanitize_variant(vname)
        if vname in used_op_names:
            continue
        used_op_names.add(vname)
        if code in seen_ops:
            op_aliases.append((vname, seen_ops[code]))
        else:
            seen_ops[code] = vname
            canonical_ops.append((vname, code, inst))

    lines.extend([
        "#[repr(u16)]",
        "#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]",
        "pub enum Op {",
    ])
    for vname, code, _ in canonical_ops:
        lines.append(f"    {vname} = {code},")
    lines.append("}")
    lines.append("")
    lines.append("impl Op {")
    for alias_name, target_name in op_aliases:
        lines.append(f"    pub const {sanitize_const(alias_name)}: Self = Self::{target_name};")
    if op_aliases:
        lines.append("")
    lines.append("    pub const fn from_u16(raw: u16) -> Option<Self> {")
    lines.append("        match raw {")
    for vname, code, _ in canonical_ops:
        lines.append(f"            {code} => Some(Self::{vname}),")
    lines.append("            _ => None,")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    pub const fn info(self) -> &'static OpInfo {")
    lines.append("        match self {")
    for idx, (vname, _, _) in enumerate(canonical_ops):
        lines.append(f"            Self::{vname} => &OP_INFO_TABLE[{idx}],")
    lines.append("        }")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    lines.append(f"pub static OP_INFO_TABLE: [OpInfo; {len(canonical_ops)}] = [")
    for vname, _, inst in canonical_ops:
        operands = inst.get("operands", [])
        has_rt = any(o.get("kind") == "IdResultType" for o in operands)
        has_rid = any(o.get("kind") == "IdResult" for o in operands)
        fixed_ops = sum(1 for o in operands if o.get("quantifier") is None)
        lines.extend([
            "    OpInfo {",
            f"        op: Op::{vname},",
            f'        name: "{inst["opname"]}",',
            f"        has_result_type: {'true' if has_rt else 'false'},",
            f"        has_result_id: {'true' if has_rid else 'false'},",
            f"        fixed_operand_count: {fixed_ops},",
            "    },",
        ])
    lines.append("];")
    lines.append("")

    # Emit selected ValueEnums and BitEnums from operand_kinds
    kinds_by_name = {k["kind"]: k for k in core["operand_kinds"]}
    for name in VALUE_ENUMS:
        if name in kinds_by_name:
            emit_value_enum(lines, name, kinds_by_name[name]["enumerants"])
    for name in BIT_ENUMS:
        if name in kinds_by_name:
            emit_bit_enum(lines, name, kinds_by_name[name]["enumerants"])

    # Emit GLSL.std.450 extended instruction enum
    glsl_ops = []
    seen_glsl: dict[int, str] = {}
    for inst in glsl450["instructions"]:
        code = int(inst["opcode"])
        vname = sanitize_variant(inst["opname"])
        if code not in seen_glsl:
            seen_glsl[code] = vname
            glsl_ops.append((vname, code, inst["opname"]))

    lines.extend([
        "/// GLSL.std.450 extended instruction opcodes.",
        "#[repr(u32)]",
        "#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]",
        "pub enum GlslStd450Op {",
    ])
    for vname, code, _ in glsl_ops:
        lines.append(f"    {vname} = {code},")
    lines.extend([
        "}",
        "",
        "impl GlslStd450Op {",
        "    pub const fn from_u32(v: u32) -> Option<Self> {",
        "        match v {",
    ])
    for vname, code, _ in glsl_ops:
        lines.append(f"            {code} => Some(Self::{vname}),")
    lines.extend([
        "            _ => None,",
        "        }",
        "    }",
        "",
        "    pub const fn name(self) -> &'static str {",
        "        match self {",
    ])
    for vname, _, raw in glsl_ops:
        lines.append(f'            Self::{vname} => "{raw}",')
    lines.extend([
        "        }",
        "    }",
        "}",
    ])

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("\n".join(lines) + "\n")
    print(
        f"[gen_spirv] Generated SPIR-V {major}.{minor}r{rev} ({len(canonical_ops)} ops, "
        f"{len(glsl_ops)} GLSL.std.450 ops) into {OUT_FILE}"
    )


if __name__ == "__main__":
    main()
