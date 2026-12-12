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
layout(std140, set = 0, binding = 0) uniform CubeUbo {
    mat4 modelView;
    mat4 mvp;
    mat4 normalMat;
};

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec3 inTint;

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec3 vEyeNormal;
layout(location = 2) out vec3 vEyePos;
layout(location = 3) out vec3 vTint;

void main() {
    vec4 p = vec4(inPos, 1.0);
    gl_Position = mvp * p;
    vec4 eyeP = modelView * p;
    vEyePos = eyeP.xyz;
    vEyeNormal = normalize((normalMat * vec4(inNormal, 0.0)).xyz);
    vUv = inUv;
    vTint = inTint;
}
