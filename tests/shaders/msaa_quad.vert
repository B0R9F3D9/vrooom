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
    vec4 rect;   // (x0, y0, x1, y1) in NDC
    vec4 color;
} pc;

void main() {
    vec2 pos[6] = vec2[](
        vec2(pc.rect.x, pc.rect.y),
        vec2(pc.rect.z, pc.rect.y),
        vec2(pc.rect.z, pc.rect.w),
        vec2(pc.rect.x, pc.rect.y),
        vec2(pc.rect.z, pc.rect.w),
        vec2(pc.rect.x, pc.rect.w)
    );
    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
}
