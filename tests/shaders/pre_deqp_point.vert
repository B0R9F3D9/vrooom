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
    vec4 pos_size; // (x, y, z, point_size)
} pc;

void main() {
    gl_Position = vec4(pc.pos_size.xyz, 1.0);
    gl_PointSize = pc.pos_size.w;
}
