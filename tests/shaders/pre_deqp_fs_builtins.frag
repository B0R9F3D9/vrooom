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
#extension GL_EXT_demote_to_helper_invocation : require

layout(set = 0, binding = 0) buffer FsCounters {
    uint non_helper_cnt;
    uint post_demote_uncond_cnt;
    uint seen_helper_cnt;
    uint pad;
};

layout(location = 0) in vec4 in_color;
layout(location = 0) out vec4 out_color;

void main() {
    // Track whether any quad had helper lanes (expected on diagonal/partial edges).
    if (gl_HelperInvocation) {
        // NOTE: in VROOOM, helper lanes are masked on SSBO atomics too, so test demote below.
    }
    if (gl_FragCoord.x < 16.0) {
        demote;
    }
    if (!gl_HelperInvocation) {
        atomicAdd(non_helper_cnt, 1u);
    }
    // Unconditional atomicAdd AFTER conditional demote: must NEVER count demoted or helper lanes!
    atomicAdd(post_demote_uncond_cnt, 1u);

    float ff = gl_FrontFacing ? 1.0 : 0.0;
    float pid = float(gl_PrimitiveID + 1) * 0.25;
    out_color = vec4(ff, pid, in_color.b, 1.0);
}
