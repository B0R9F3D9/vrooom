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

#version 450
layout(set = 0, binding = 0) uniform sampler2D uMain;
layout(set = 0, binding = 1) uniform texture2D uSepTex;
layout(set = 0, binding = 2) uniform sampler uSepSamp;

layout(push_constant) uniform PC {
    float uv_scale;
    float mix_sep;
} pc;

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 a = texture(uMain, vUv);
    vec4 b = texture(sampler2D(uSepTex, uSepSamp), vUv);
    outColor = mix(a, b, pc.mix_sep);
}
