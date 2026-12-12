#!/usr/bin/env bash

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

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p crates/vrooom-vk/src/generated
mkdir -p crates/vrooom-spirv/src/generated

echo "[codegen] Running bindgen on Vulkan-Headers (vulkan.h + vk_icd.h)..."
bindgen scripts/wrapper.h \
  --output crates/vrooom-vk/src/generated/sys.rs \
  --allowlist-file '.*/Vulkan-Headers/include/vulkan/.*' \
  --allowlist-file '.*/Vulkan-Headers/include/vk_video/.*' \
  --no-prepend-enum-name \
  --with-derive-default \
  --no-layout-tests \
  --raw-line '#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]' \
  -- -Ithird_party/Vulkan-Headers/include

# Prepend Apache 2.0 license header to bindgen output.
tmp_sys="$(mktemp)"
cat - crates/vrooom-vk/src/generated/sys.rs > "$tmp_sys" <<'EOF'
// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

EOF
mv "$tmp_sys" crates/vrooom-vk/src/generated/sys.rs

echo "[codegen] Running Khronos BaseGenerator (scripts/gen_vk.py)..."
python3 scripts/gen_vk.py

echo "[codegen] Running SPIR-V grammar generator (scripts/gen_spirv.py)..."
python3 scripts/gen_spirv.py

if command -v rustfmt >/dev/null 2>&1; then
  echo "[codegen] Formatting generated Rust sources..."
  rustfmt --edition 2021 \
    crates/vrooom-vk/src/generated/dispatch.rs \
    crates/vrooom-vk/src/generated/cmd_opcodes.rs \
    crates/vrooom-vk/src/generated/formats.rs \
    crates/vrooom-vk/src/generated/extensions.rs \
    crates/vrooom-vk/src/generated/handles.rs \
    crates/vrooom-spirv/src/generated/grammar.rs
fi

echo "[codegen] Done!"
