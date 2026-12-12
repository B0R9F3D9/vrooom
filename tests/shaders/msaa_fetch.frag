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
layout(set = 0, binding = 0) uniform sampler2DMS uMsTex;
layout(location = 0) out vec4 outColor;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int s = clamp(p.x / 16, 0, 3);
    int n = textureSamples(uMsTex);
    vec4 c = texelFetch(uMsTex, ivec2(16, 16), s);
    outColor = vec4(c.r, c.g, c.b, float(n) / 4.0);
}
