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

layout(location = 0) in vec4 in_pos_snorm;   // R8G8B8A8_SNORM
layout(location = 1) in vec2 in_rg_unorm16;  // R16G16_UNORM
layout(location = 2) in vec4 in_a2b10g10r10; // A2B10G10R10_UNORM_PACK32
layout(location = 3) in vec4 in_uscaled8;    // R8G8B8A8_USCALED
layout(location = 4) in ivec2 in_sint16;     // R16G16_SINT
layout(location = 5) in uvec4 in_uint32_pad; // R32G32_UINT (z=0, w=1 defaults!)

layout(location = 0) out vec4 out_color;

struct VertexRecord {
    vec4 pos_snorm;
    vec4 unorm16_and_a2b10;
    vec4 uscaled8;
    ivec4 sint16_and_params; // (sint16.x, sint16.y, BaseVertex, BaseInstance)
    uvec4 uint32_pad;
    uint draw_id;
    uint vert_id;
    uint inst_id;
    uint written_magic;
};

layout(std430, set = 0, binding = 0) buffer OutRecords {
    VertexRecord recs[16];
};

void main() {
    uint slot = uint(gl_DrawID) * 4u + uint(gl_VertexIndex - gl_BaseVertex);
    if (slot < 16u) {
        recs[slot].pos_snorm = in_pos_snorm;
        recs[slot].unorm16_and_a2b10 = vec4(in_rg_unorm16.x, in_rg_unorm16.y, in_a2b10g10r10.r, in_a2b10g10r10.g);
        recs[slot].uscaled8 = in_uscaled8;
        recs[slot].sint16_and_params = ivec4(in_sint16.x, in_sint16.y, gl_BaseVertex, gl_BaseInstance);
        recs[slot].uint32_pad = in_uint32_pad;
        recs[slot].draw_id = uint(gl_DrawID);
        recs[slot].vert_id = uint(gl_VertexIndex);
        recs[slot].inst_id = uint(gl_InstanceIndex);
        recs[slot].written_magic = 0xA5A55A5Au;
    }
    gl_Position = vec4(in_pos_snorm.xy, 0.5, 1.0);
    out_color = vec4(in_rg_unorm16.x, in_a2b10g10r10.g, float(gl_DrawID) * 0.5 + 0.25, 1.0);
}
