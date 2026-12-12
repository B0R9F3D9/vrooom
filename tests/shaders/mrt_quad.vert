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
layout(push_constant) uniform PC {
    float depth_z;
    float mode;
} pc;

layout(location = 0) out vec2 vUV;

void main() {
    // Fullscreen quad via 2 triangles (6 vertices)
    vec2 pos[6] = vec2[6](
        vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
        vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
    );
    vec2 p = pos[gl_VertexIndex % 6];
    gl_Position = vec4(p, pc.depth_z, 1.0);
    vUV = p * 0.5 + 0.5;
}
