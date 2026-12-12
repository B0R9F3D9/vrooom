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

layout(location = 0) in vec2 inPos;
layout(location = 1) in vec3 inColor;

layout(location = 0) out vec3 fragColor;

layout(push_constant) uniform PushConstants {
    float angle;
} pc;

void main() {
    float c = cos(pc.angle);
    float s = sin(pc.angle);
    vec2 rot = vec2(inPos.x * c - inPos.y * s, inPos.x * s + inPos.y * c);
    gl_Position = vec4(rot, 0.5, 1.0);
    fragColor = inColor;
}
