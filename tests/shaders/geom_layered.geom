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
layout(points, invocations = 2) in;
layout(triangle_strip, max_vertices = 4) out;
layout(location = 0) in vec4 vColor[];
layout(location = 0) out vec4 gColor;

void main() {
    vec2 center = (gl_InvocationID == 0) ? vec2(-0.5, 0.0) : vec2(0.5, 0.0);
    vec2 hs = vec2(0.4, 0.4);
    vec2 offs[4] = vec2[4](
        vec2(-hs.x, -hs.y),
        vec2( hs.x, -hs.y),
        vec2(-hs.x,  hs.y),
        vec2( hs.x,  hs.y)
    );
    vec4 col = (gl_InvocationID == 0) ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 1.0, 0.0, 1.0);
    for (int i = 0; i < 4; ++i) {
        gl_Position = vec4(center + offs[i], 0.5, 1.0);
        gl_Layer = gl_InvocationID;
        gl_PrimitiveID = 7 + gl_InvocationID;
        gColor = col;
        EmitVertex();
    }
    EndPrimitive();
}
