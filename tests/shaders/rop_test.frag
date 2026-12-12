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

layout(push_constant) uniform PC {
    vec4 color0;
    vec4 color1;
    vec4 color2;
    float z_val;
} pc;

layout(location = 0) out vec4 out_c0;
layout(location = 1) out vec4 out_c1;
layout(location = 2) out vec4 out_c2;

void main() {
    out_c0 = pc.color0;
    out_c1 = pc.color1;
    out_c2 = pc.color2;
}
