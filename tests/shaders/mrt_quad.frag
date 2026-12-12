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

#version 460
layout(constant_id = 0) const float K_FS_BOOST = 0.0;

layout(push_constant) uniform PC {
    float depth_z;
    float mode; // 0.0 = first draw, 1.0 = second draw (tests depth clear!)
} pc;

layout(location = 0) in vec2 vUV;

layout(location = 0) out vec4 outRT0; // RGBA8_UNORM
layout(location = 1) out vec4 outRT1; // BGRA8_UNORM
layout(location = 2) out vec4 outRT2; // RGBA16F (HDR > 1.0!)
layout(location = 3) out vec4 outRT3; // RGBA8_UNORM (independent blend + R|B write mask!)

vec4 compute_rt0(float mode) {
    if (mode > 0.5) {
        return vec4(0.0, 1.0, 0.0, 1.0); // bright green on second draw
    }
    return vec4(0.25 + K_FS_BOOST, 0.5, 0.75, 1.0);
}

void main() {
    outRT0 = compute_rt0(pc.mode);
    outRT1 = vec4(0.8, 0.4, 0.2, 1.0);
    outRT2 = vec4(2.5, -1.25, 4.0 + K_FS_BOOST, 1.0);
    outRT3 = vec4(1.0, 1.0, 0.5, 0.5); // 50% alpha, G/A masked off by colorWriteMask!
}
