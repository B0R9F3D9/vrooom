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
layout(set = 0, binding = 1) uniform sampler2D uAlbedo;

layout(location = 0) in vec2 vUv;
layout(location = 1) in vec3 vEyeNormal;
layout(location = 2) in vec3 vEyePos;
layout(location = 3) in vec3 vTint;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 tex = texture(uAlbedo, vUv);
    vec3 n = normalize(vEyeNormal);
    vec3 l = normalize(vec3(3.0, 4.0, 10.0) - vEyePos);
    vec3 v = normalize(-vEyePos);
    vec3 h = normalize(l + v);

    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, h), 0.0), 32.0) * 0.45;
    vec3 base = tex.rgb * mix(vec3(1.0), vTint, 0.25);
    vec3 lit = base * (0.22 + 0.85 * diff) + vec3(spec);
    outColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
