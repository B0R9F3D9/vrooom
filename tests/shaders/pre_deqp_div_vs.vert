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

layout(location = 0) out vec4 v_color;

void main() {
    // Divergent per-vertex branches writing gl_Position and v_color test
    // exec-masked VS output stores across the SIMD vertex wave.
    if (gl_VertexIndex == 0) {
        gl_Position = vec4(-1.0, -1.0, 0.5, 1.0);
        v_color = vec4(2.0, -1.5, 0.5, 1.5);
    } else if (gl_VertexIndex == 1) {
        gl_Position = vec4(3.0, -1.0, 0.5, 1.0);
        v_color = vec4(2.0, -1.5, 0.5, 1.5);
    } else {
        gl_Position = vec4(-1.0, 3.0, 0.5, 1.0);
        v_color = vec4(2.0, -1.5, 0.5, 1.5);
    }
    // Read back gl_Position to exercise VS BuiltIn::Position load_from_ptr.
    if (gl_Position.w < 0.5) {
        v_color = vec4(0.0);
    }
}
