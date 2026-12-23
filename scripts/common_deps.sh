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

# Shared sibling-repo discovery and helpful clone/build hints for VROOOM scripts.

default_lavapipe_icd() {
    local root="$1"
    local sibling="$root/../mesa/install-lavapipe/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if [[ -f "$sibling" ]]; then
        echo "$sibling"
    elif [[ -f "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json" ]]; then
        echo "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    else
        echo "$sibling"
    fi
}

require_lavapipe_icd() {
    local icd="$1"
    local root="$2"
    if [[ -f "$icd" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: Lavapipe ICD manifest not found: $icd

To compare against Mesa Lavapipe, either install your distro's mesa-vulkan-drivers
package (providing /usr/share/vulkan/icd.d/lvp_icd.x86_64.json), set LAVAPIPE_ICD,
or clone and build Mesa Lavapipe as a sibling repository:

  git clone --depth=1 https://gitlab.freedesktop.org/mesa/mesa.git "$root/../mesa"
  cd "$root/../mesa"
  meson setup build-lavapipe \\
      --prefix="\$PWD/install-lavapipe" \\
      --buildtype=release \\
      -Dplatforms=x11,wayland \\
      -Dgallium-drivers=llvmpipe \\
      -Dvulkan-drivers=swrast \\
      -Dglx=disabled -Degl=disabled -Dgles1=disabled -Dgles2=disabled
  ninja -C build-lavapipe install
EOF
    exit 1
}

default_swiftshader_icd() {
    local root="$1"
    local rel="$root/../SwiftShader/build-release/Linux/vk_swiftshader_icd.json"
    local def="$root/../SwiftShader/build/Linux/vk_swiftshader_icd.json"
    if [[ -f "$rel" ]]; then
        echo "$rel"
    elif [[ -f "$def" ]]; then
        echo "$def"
    elif [[ -f "/usr/share/vulkan/icd.d/vk_swiftshader_icd.json" ]]; then
        echo "/usr/share/vulkan/icd.d/vk_swiftshader_icd.json"
    else
        echo "$rel"
    fi
}

require_swiftshader_icd() {
    local icd="$1"
    local root="$2"
    if [[ -f "$icd" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: SwiftShader ICD manifest not found: $icd

To compare against SwiftShader, set SWIFTSHADER_ICD (or pass --swiftshader-icd)
or clone and build SwiftShader as a sibling repository:

  git clone --depth=1 https://swiftshader.googlesource.com/SwiftShader "$root/../SwiftShader"
  cmake -G Ninja -S "$root/../SwiftShader" -B "$root/../SwiftShader/build-release" \\
      -DCMAKE_BUILD_TYPE=Release \\
      -DSWIFTSHADER_BUILD_TESTS=OFF \\
      -DSWIFTSHADER_BUILD_BENCHMARKS=OFF \\
      -DSWIFTSHADER_BUILD_PVR=OFF \\
      -DSWIFTSHADER_WARNINGS_AS_ERRORS=OFF
  ninja -C "$root/../SwiftShader/build-release" -j"\$(nproc)" vk_swiftshader
EOF
    exit 1
}

# SwiftShader reads SwiftShader.ini from the current working directory.
# Write a minimal Processor/ThreadCount config into <dir>/SwiftShader.ini.
write_swiftshader_ini() {
    local dir="$1"
    local threads="$2"
    if [[ -n "$threads" ]]; then
        cat > "$dir/SwiftShader.ini" <<EOF
[Processor]
ThreadCount=$threads
EOF
    fi
}

require_gfxrecon() {
    local build_dir="$1"
    local target_path="$2"
    local root="$3"
    if [[ -e "$target_path" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: GFXReconstruct artifact not found: $target_path

To capture or replay traces, set GFXRECON_BUILD or clone and build GFXReconstruct
as a sibling repository:

  git clone --recursive https://github.com/LunarG/gfxreconstruct.git "$root/../gfxreconstruct"
  cmake -S "$root/../gfxreconstruct" -B "$root/../gfxreconstruct/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$root/../gfxreconstruct/build" -j"\$(nproc)"
EOF
    exit 1
}

require_vkquake() {
    local bin="$1"
    local basedir="$2"
    local root="$3"
    if [[ ! -x "$bin" ]]; then
        cat >&2 <<EOF
ERROR: vkQuake binary not found or not executable: $bin

Set VKQUAKE_BIN (or --bin) or clone and build vkQuake as a sibling repository:

  git clone https://github.com/Novum/vkQuake.git "$root/../vkQuake"
  cd "$root/../vkQuake"
  meson setup build --buildtype=release
  ninja -C build
EOF
        exit 1
    fi
    if [[ ! -f "$basedir/id1/pak0.pak" ]]; then
        cat >&2 <<EOF
ERROR: Quake data file not found: $basedir/id1/pak0.pak

Place Quake data (e.g., id1/pak0.pak) in "$root/../origin-quake/id1/" or pass
QUAKE_BASEDIR=/path/to/quake (or --basedir).
EOF
        exit 1
    fi
}

require_shadertoy_launcher() {
    local launcher_dir="$1"
    local bin="$2"
    local root="$3"
    if [[ -x "$bin" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: vulkan-shadertoy-launcher binary not found or not executable: $bin

Set SHADERTOY_LAUNCHER_DIR (or --launcher-dir) or clone and build it as a sibling repository:

  git clone https://github.com/danilw/vulkan-shadertoy-launcher.git "$root/../vulkan-shadertoy-launcher"
  cd "$root/../vulkan-shadertoy-launcher"
  make -C launcher
EOF
    exit 1
}

require_vkoverhead() {
    local vkoverhead_dir="$1"
    local bin="$2"
    local root="$3"
    if [[ -x "$bin" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: vkoverhead binary not found or not executable: $bin

Set VKOVERHEAD_DIR / VKOVERHEAD_BIN (or pass --dir / --bin), or clone and build
vkoverhead as a sibling repository (or re-run with --build once cloned):

  git clone https://github.com/zmike/vkoverhead.git "$root/../vkoverhead"
  cd "$root/../vkoverhead"
  meson setup build --buildtype=release
  ninja -C build
EOF
    exit 1
}

require_vkmark() {
    local vkmark_dir="$1"
    local bin="$2"
    local root="$3"
    if [[ -x "$bin" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: vkmark binary not found or not executable: $bin

Set VKMARK_DIR / VKMARK_BIN (or pass --dir / --bin), or clone and build vkmark
as a sibling repository (or re-run with --build once cloned):

  # Prerequisites (Debian/Ubuntu): sudo apt-get install libglm-dev libassimp-dev libxcb-icccm4-dev
  git clone https://github.com/vkmark/vkmark.git "$root/../vkmark"
  cd "$root/../vkmark"
  meson setup build --buildtype=release
  ninja -C build
EOF
    exit 1
}

require_vkquake2() {
    local vkq2_dir="$1"
    local bin="$2"
    local pak="$3"
    local root="$4"
    if [[ ! -x "$bin" ]]; then
        cat >&2 <<EOF
ERROR: vkQuake2 binary not found or not executable: $bin

Set VKQUAKE2_DIR (or pass --dir), or clone and build vkQuake2 as a sibling
repository (or re-run with --build once cloned):

  # Prerequisites (Debian/Ubuntu): sudo apt-get install libxxf86dga-dev libxxf86vm-dev libasound2-dev
  git clone https://github.com/kondrak/vkQuake2.git "$root/../vkQuake2"
  cmake -S "$root/../vkQuake2" -B "$root/../vkQuake2/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$root/../vkQuake2/build" -j"\$(nproc)"
EOF
        exit 1
    fi
    if [[ ! -f "$pak" ]]; then
        cat >&2 <<EOF
ERROR: Quake II data file not found: $pak

Place Quake II data (baseq2/pak0.pak) in "$root/../q2_demo/baseq2/" or pass
QUAKE2_BASEDIR=/path/to/q2data (or --basedir).
EOF
        exit 1
    fi
}

require_quake3e() {
    local q3_dir="$1"
    local bin="$2"
    local basepath="$3"
    local basegame="$4"
    local root="$5"
    if [[ ! -x "$bin" ]]; then
        cat >&2 <<EOF
ERROR: Quake3e binary not found or not executable: $bin

Set QUAKE3E_DIR (or pass --dir), or clone and build Quake3e with Vulkan as a
sibling repository (or re-run with --build once cloned):

  git clone https://github.com/ec-/Quake3e.git "$root/../Quake3e"
  make -C "$root/../Quake3e" -j"\$(nproc)" USE_CURL=0 USE_VULKAN=1 \\
      USE_OPENGL=0 USE_OPENGL_API=0 RENDERER_DEFAULT=vulkan BUILD_SERVER=0
EOF
        exit 1
    fi
    if [[ ! -d "$basepath/$basegame" ]]; then
        cat >&2 <<EOF
ERROR: Quake3e game data directory not found: $basepath/$basegame

Install openarena-data (providing /usr/share/games/openarena/baseoa) or pass
--basepath /path/to/data --basegame <baseoa|baseq3>.
EOF
        exit 1
    fi
}

require_vk_gl_cts() {
    local cts_dir="$1"
    local bin="$2"
    local root="$3"
    if [[ -x "$bin" ]]; then
        return 0
    fi
    cat >&2 <<EOF
ERROR: Vulkan CTS deqp-vk binary not found or not executable: $bin

Set VK_GL_CTS_DIR / DEQP_BIN (or pass --dir / --bin), or clone and build
KhronosGroup/VK-GL-CTS as a sibling repository (or re-run with --build):

  git clone https://github.com/KhronosGroup/VK-GL-CTS.git "$root/../VK-GL-CTS"
  cd "$root/../VK-GL-CTS"
  git checkout vulkan-cts-1.4.7.2
  python3 external/fetch_sources.py
  cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DDEQP_TARGET=default
  ninja -C build -j"\$(nproc)" deqp-vk
EOF
    exit 1
}
