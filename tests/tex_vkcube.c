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

// Textured spinning 3D cube demo for VROOOM!
//
// Showcases:
//   - Zero-copy Wayland VK_KHR_swapchain (udmabuf/zwp_linux_dmabuf_v1 + wl_shm fallback)
//   - VK_FORMAT_D24_UNORM_S8_UINT depth buffer + Early-Z + per-8x8-tile Hi-Z
//   - Procedural 256x256 mipmapped textures uploaded via vkCmdCopyBufferToImage
//     with full 9-level mipmap chains generated on-device via vkCmdBlitImage(LINEAR)
//   - Two distinct texture formats (RGBA8_UNORM + BGRA8_UNORM) hot-swapped across
//     cube faces on the SAME VkPipeline (0 shader recompile via SamplerHelperCache!)
//   - Trilinear mipmapped sampling + perspective-correct UVs + Blinn-Phong lighting
//
// Usage:
//   tex_vkcube <tex_cube.vert.spv> <tex_cube.frag.spv>
//              [--frames N] [--width W] [--height H] [--nearest] [--headless out.ppm]
#define VK_USE_PLATFORM_WAYLAND_KHR
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wayland-client.h>
#include <vulkan/vulkan.h>

#include "xdg-shell-client-protocol.h"

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, _res);            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

typedef struct {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
    float tr, tg, tb;
} CubeVertex;

typedef struct {
    float modelView[16];
    float mvp[16];
    float normalMat[16];
} CubeUbo;

// ---- Tiny column-major 4x4 matrix math ----
static void mat4_identity(float m[16]) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat4_mul(float out[16], const float a[16], const float b[16]) {
    float r[16];
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r[c * 4 + row] = a[0 * 4 + row] * b[c * 4 + 0] +
                             a[1 * 4 + row] * b[c * 4 + 1] +
                             a[2 * 4 + row] * b[c * 4 + 2] +
                             a[3 * 4 + row] * b[c * 4 + 3];
        }
    }
    memcpy(out, r, sizeof(r));
}

static void mat4_rotate_x(float m[16], float a) {
    mat4_identity(m);
    float c = cosf(a), s = sinf(a);
    m[5] = c;  m[9] = -s;
    m[6] = s;  m[10] = c;
}

static void mat4_rotate_y(float m[16], float a) {
    mat4_identity(m);
    float c = cosf(a), s = sinf(a);
    m[0] = c;  m[8] = s;
    m[2] = -s; m[10] = c;
}

static void mat4_rotate_z(float m[16], float a) {
    mat4_identity(m);
    float c = cosf(a), s = sinf(a);
    m[0] = c;  m[4] = -s;
    m[1] = s;  m[5] = c;
}

static void mat4_translate(float m[16], float x, float y, float z) {
    mat4_identity(m);
    m[12] = x; m[13] = y; m[14] = z;
}

// Vulkan clip-space perspective (Y down, Z in [0, 1])
static void mat4_perspective_vk(float m[16], float fovy_rad, float aspect, float zn, float zf) {
    memset(m, 0, 16 * sizeof(float));
    float f = 1.0f / tanf(fovy_rad * 0.5f);
    m[0] = f / aspect;
    m[5] = -f; // Vulkan Y-down clip space
    m[10] = zf / (zn - zf);
    m[11] = -1.0f;
    m[14] = (zf * zn) / (zn - zf);
}

// ---- Wayland xdg-shell glue ----
typedef struct {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_compositor *compositor;
    struct xdg_wm_base *xdg_wm_base;
    struct wl_surface *surface;
    struct xdg_surface *xdg_surface;
    struct xdg_toplevel *xdg_toplevel;
    int configured;
    int closed;
    uint32_t width;
    uint32_t height;
} WlApp;

static void xdg_wm_base_ping(void *data, struct xdg_wm_base *wm, uint32_t serial) {
    (void)data;
    xdg_wm_base_pong(wm, serial);
}
static const struct xdg_wm_base_listener kWmListener = {.ping = xdg_wm_base_ping};

static void xdg_surface_configure(void *data, struct xdg_surface *surf, uint32_t serial) {
    WlApp *app = (WlApp *)data;
    xdg_surface_ack_configure(surf, serial);
    app->configured = 1;
}
static const struct xdg_surface_listener kXdgSurfListener = {.configure = xdg_surface_configure};

static void xdg_toplevel_configure(
    void *data, struct xdg_toplevel *tl, int32_t w, int32_t h, struct wl_array *states) {
    (void)tl; (void)states;
    WlApp *app = (WlApp *)data;
    if (w > 0 && h > 0) {
        app->width = (uint32_t)w;
        app->height = (uint32_t)h;
    }
}
static void xdg_toplevel_close(void *data, struct xdg_toplevel *tl) {
    (void)tl;
    ((WlApp *)data)->closed = 1;
}
static const struct xdg_toplevel_listener kToplevelListener = {
    .configure = xdg_toplevel_configure,
    .close = xdg_toplevel_close,
};

static void reg_global(
    void *data, struct wl_registry *reg, uint32_t id, const char *iface, uint32_t ver) {
    WlApp *app = (WlApp *)data;
    if (strcmp(iface, wl_compositor_interface.name) == 0) {
        uint32_t v = ver < 4 ? ver : 4;
        app->compositor = (struct wl_compositor *)wl_registry_bind(
            reg, id, &wl_compositor_interface, v);
    } else if (strcmp(iface, xdg_wm_base_interface.name) == 0) {
        app->xdg_wm_base = (struct xdg_wm_base *)wl_registry_bind(
            reg, id, &xdg_wm_base_interface, 1);
        xdg_wm_base_add_listener(app->xdg_wm_base, &kWmListener, app);
    }
}
static void reg_remove(void *data, struct wl_registry *reg, uint32_t id) {
    (void)data; (void)reg; (void)id;
}
static const struct wl_registry_listener kRegListener = {
    .global = reg_global,
    .global_remove = reg_remove,
};

// ---- Helpers ----
static uint32_t *read_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
} BufAlloc;

static BufAlloc create_buf(VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage) {
    BufAlloc b = {0};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    assert(vkCreateBuffer(dev, &bci, NULL, &b.buf) == VK_SUCCESS);
    VkMemoryRequirements req = {0};
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(dev, &mai, NULL, &b.mem) == VK_SUCCESS);
    assert(vkBindBufferMemory(dev, b.buf, b.mem, 0) == VK_SUCCESS);
    assert(vkMapMemory(dev, b.mem, 0, size, 0, &b.mapped) == VK_SUCCESS);
    return b;
}

static void destroy_buf(VkDevice dev, BufAlloc *b) {
    vkUnmapMemory(dev, b->mem);
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

typedef struct {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
} ImageAlloc;

static ImageAlloc create_image_2d(
    VkDevice dev, uint32_t w, uint32_t h, uint32_t mips, VkFormat fmt,
    VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    ImageAlloc out = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = mips,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    assert(vkCreateImage(dev, &ici, NULL, &out.image) == VK_SUCCESS);
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(dev, out.image, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(dev, &mai, NULL, &out.mem) == VK_SUCCESS);
    assert(vkBindImageMemory(dev, out.image, out.mem, 0) == VK_SUCCESS);
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = mips,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    assert(vkCreateImageView(dev, &ivci, NULL, &out.view) == VK_SUCCESS);
    return out;
}

static void destroy_image_2d(VkDevice dev, ImageAlloc *img) {
    vkDestroyImageView(dev, img->view, NULL);
    vkDestroyImage(dev, img->image, NULL);
    vkFreeMemory(dev, img->mem, NULL);
}

// ---- Procedural 256x256 Textures ----
// Texture A (RGBA8): VROOOM beveled tech tile with crisp checkerboard, cyan/gold accents & ring emblem
static void fill_tech_tile_rgba8(uint8_t *dst, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float u = ((float)x + 0.5f) / (float)w;
            float v = ((float)y + 0.5f) / (float)h;
            float cx = u - 0.5f;
            float cy = v - 0.5f;
            float dist = sqrtf(cx * cx + cy * cy);

            int checker = ((x / 32) + (y / 32)) & 1;
            float r = checker ? 0.14f : 0.24f;
            float g = checker ? 0.22f : 0.38f;
            float b = checker ? 0.42f : 0.66f;

            // Fine grid lines every 32px
            if ((x % 32) < 2 || (y % 32) < 2) {
                r += 0.12f; g += 0.20f; b += 0.26f;
            }
            // Gold beveled outer frame
            int border = (x < 14 || y < 14 || x >= w - 14 || y >= h - 14);
            int inner_trim = (x >= 14 && x < 20) || (y >= 14 && y < 20) ||
                             (x >= w - 20 && x < w - 14) || (y >= h - 20 && y < h - 14);
            if (border) {
                float grad = 0.72f + 0.28f * (1.0f - v);
                r = 0.92f * grad; g = 0.66f * grad; b = 0.18f * grad;
            } else if (inner_trim) {
                r = 0.10f; g = 0.12f; b = 0.18f;
            }
            // Glowing cyan center ring + stylized "V" emblem
            if (fabsf(dist - 0.24f) < 0.032f) {
                r = 0.18f; g = 0.94f; b = 0.98f;
            } else if (dist < 0.205f) {
                r = 0.08f; g = 0.14f; b = 0.26f;
                // Bold "V" inside emblem
                float vx = fabsf(cx);
                float target = 0.11f - (cy + 0.11f) * 0.50f;
                if (cy > -0.11f && cy < 0.12f && fabsf(vx - target) < 0.028f) {
                    r = 1.0f; g = 0.82f; b = 0.24f;
                }
            }
            // Corner rivets
            float rx = fabsf(cx) - 0.38f;
            float ry = fabsf(cy) - 0.38f;
            if (rx * rx + ry * ry < 0.0014f) {
                r = 0.95f; g = 0.98f; b = 1.0f;
            }

            uint32_t idx = (y * w + x) * 4;
            dst[idx + 0] = (uint8_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f + 0.5f);
            dst[idx + 1] = (uint8_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f + 0.5f);
            dst[idx + 2] = (uint8_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f + 0.5f);
            dst[idx + 3] = 255;
        }
    }
}

// Texture B (BGRA8!): Vibrant warm coral/emerald/amber quadrant checker to verify
// BGRA8 format decoding & hot-swapping on the same VkPipeline!
static void fill_uv_pattern_bgra8(uint8_t *dst, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float u = ((float)x + 0.5f) / (float)w;
            float v = ((float)y + 0.5f) / (float)h;
            int qx = (x >= w / 2) ? 1 : 0;
            int qy = (y >= h / 2) ? 1 : 0;
            int sub = ((x / 16) + (y / 16)) & 1;

            float r, g, b;
            if (qx == 0 && qy == 0) {
                r = sub ? 0.95f : 0.72f; g = sub ? 0.32f : 0.16f; b = sub ? 0.24f : 0.18f;
            } else if (qx == 1 && qy == 0) {
                r = sub ? 0.16f : 0.10f; g = sub ? 0.84f : 0.58f; b = sub ? 0.52f : 0.36f;
            } else if (qx == 0 && qy == 1) {
                r = sub ? 0.96f : 0.74f; g = sub ? 0.76f : 0.52f; b = sub ? 0.18f : 0.12f;
            } else {
                r = sub ? 0.62f : 0.40f; g = sub ? 0.28f : 0.18f; b = sub ? 0.92f : 0.68f;
            }

            // Crisp white diagonal cross & border
            if (fabsf(u - v) < 0.025f || fabsf((1.0f - u) - v) < 0.025f ||
                x < 10 || y < 10 || x >= w - 10 || y >= h - 10) {
                r = 0.96f; g = 0.96f; b = 0.98f;
            }
            if ((x >= 10 && x < 14) || (y >= 10 && y < 14) ||
                (x >= w - 14 && x < w - 10) || (y >= h - 14 && y < h - 10)) {
                r = 0.12f; g = 0.12f; b = 0.16f;
            }

            // Store in B, G, R, A byte order (VK_FORMAT_B8G8R8A8_UNORM)!
            uint32_t idx = (y * w + x) * 4;
            dst[idx + 0] = (uint8_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f + 0.5f);
            dst[idx + 1] = (uint8_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f + 0.5f);
            dst[idx + 2] = (uint8_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f + 0.5f);
            dst[idx + 3] = 255;
        }
    }
}

static void generate_mipmaps(
    VkCommandBuffer cmd, VkImage img, uint32_t w, uint32_t h, uint32_t mips) {
    int32_t mw = (int32_t)w, mh = (int32_t)h;
    for (uint32_t m = 1; m < mips; ++m) {
        int32_t nw = mw > 1 ? mw / 2 : 1;
        int32_t nh = mh > 1 ? mh / 2 : 1;
        VkImageBlit blit = {
            .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = m - 1, .baseArrayLayer = 0, .layerCount = 1},
            .srcOffsets = {{0, 0, 0}, {mw, mh, 1}},
            .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = m, .baseArrayLayer = 0, .layerCount = 1},
            .dstOffsets = {{0, 0, 0}, {nw, nh, 1}},
        };
        vkCmdBlitImage(
            cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        mw = nw;
        mh = nh;
    }
}

// 6 faces * 6 vertices = 36 vertices (CCW front faces when viewed from outside)
// First 18 verts = Front, Right, Top (Texture A: RGBA8 tech tile)
// Next  18 verts = Back, Left, Bottom (Texture B: BGRA8 quadrant pattern)
static const CubeVertex kCubeVerts[36] = {
    // +Z (Front)
    {-1,-1, 1,  0, 0, 1,  0,1,  1.0f,1.0f,1.0f},
    { 1,-1, 1,  0, 0, 1,  1,1,  1.0f,1.0f,1.0f},
    { 1, 1, 1,  0, 0, 1,  1,0,  1.0f,1.0f,1.0f},
    {-1,-1, 1,  0, 0, 1,  0,1,  1.0f,1.0f,1.0f},
    { 1, 1, 1,  0, 0, 1,  1,0,  1.0f,1.0f,1.0f},
    {-1, 1, 1,  0, 0, 1,  0,0,  1.0f,1.0f,1.0f},
    // +X (Right)
    { 1,-1, 1,  1, 0, 0,  0,1,  0.85f,1.0f,0.95f},
    { 1,-1,-1,  1, 0, 0,  1,1,  0.85f,1.0f,0.95f},
    { 1, 1,-1,  1, 0, 0,  1,0,  0.85f,1.0f,0.95f},
    { 1,-1, 1,  1, 0, 0,  0,1,  0.85f,1.0f,0.95f},
    { 1, 1,-1,  1, 0, 0,  1,0,  0.85f,1.0f,0.95f},
    { 1, 1, 1,  1, 0, 0,  0,0,  0.85f,1.0f,0.95f},
    // +Y (Top)
    {-1, 1, 1,  0, 1, 0,  0,1,  1.0f,0.95f,0.85f},
    { 1, 1, 1,  0, 1, 0,  1,1,  1.0f,0.95f,0.85f},
    { 1, 1,-1,  0, 1, 0,  1,0,  1.0f,0.95f,0.85f},
    {-1, 1, 1,  0, 1, 0,  0,1,  1.0f,0.95f,0.85f},
    { 1, 1,-1,  0, 1, 0,  1,0,  1.0f,0.95f,0.85f},
    {-1, 1,-1,  0, 1, 0,  0,0,  1.0f,0.95f,0.85f},

    // -Z (Back)
    { 1,-1,-1,  0, 0,-1,  0,1,  1.0f,1.0f,1.0f},
    {-1,-1,-1,  0, 0,-1,  1,1,  1.0f,1.0f,1.0f},
    {-1, 1,-1,  0, 0,-1,  1,0,  1.0f,1.0f,1.0f},
    { 1,-1,-1,  0, 0,-1,  0,1,  1.0f,1.0f,1.0f},
    {-1, 1,-1,  0, 0,-1,  1,0,  1.0f,1.0f,1.0f},
    { 1, 1,-1,  0, 0,-1,  0,0,  1.0f,1.0f,1.0f},
    // -X (Left)
    {-1,-1,-1, -1, 0, 0,  0,1,  1.0f,1.0f,1.0f},
    {-1,-1, 1, -1, 0, 0,  1,1,  1.0f,1.0f,1.0f},
    {-1, 1, 1, -1, 0, 0,  1,0,  1.0f,1.0f,1.0f},
    {-1,-1,-1, -1, 0, 0,  0,1,  1.0f,1.0f,1.0f},
    {-1, 1, 1, -1, 0, 0,  1,0,  1.0f,1.0f,1.0f},
    {-1, 1,-1, -1, 0, 0,  0,0,  1.0f,1.0f,1.0f},
    // -Y (Bottom)
    {-1,-1,-1,  0,-1, 0,  0,1,  1.0f,1.0f,1.0f},
    { 1,-1,-1,  0,-1, 0,  1,1,  1.0f,1.0f,1.0f},
    { 1,-1, 1,  0,-1, 0,  1,0,  1.0f,1.0f,1.0f},
    {-1,-1,-1,  0,-1, 0,  0,1,  1.0f,1.0f,1.0f},
    { 1,-1, 1,  0,-1, 0,  1,0,  1.0f,1.0f,1.0f},
    {-1,-1, 1,  0,-1, 0,  0,0,  1.0f,1.0f,1.0f},
};

static void update_cube_ubo(CubeUbo *ubo, float t, float aspect) {
    float rx[16], ry[16], rz[16], rot[16], tmp[16], trans[16], proj[16];
    mat4_rotate_x(rx, 0.55f + t * 0.75f);
    mat4_rotate_y(ry, 0.72f + t * 1.15f);
    mat4_rotate_z(rz, t * 0.35f);
    mat4_mul(tmp, ry, rx);
    mat4_mul(rot, rz, tmp);
    mat4_translate(trans, 0.0f, 0.0f, -4.6f);
    mat4_mul(ubo->modelView, trans, rot);
    // Rotation is orthonormal so normalMat == rot!
    memcpy(ubo->normalMat, rot, sizeof(rot));
    mat4_perspective_vk(proj, 0.72f, aspect, 0.1f, 32.0f);
    mat4_mul(ubo->mvp, proj, ubo->modelView);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <tex_cube.vert.spv> <tex_cube.frag.spv> [--frames N] [--width W] [--height H] [--nearest] [--headless out.ppm]\n", argv[0]);
        return 1;
    }
    uint32_t max_frames = 0; // 0 = run until window closed
    uint32_t width = 640, height = 640;
    int use_nearest = 0;
    const char *headless_ppm = NULL;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            max_frames = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            width = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            height = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--nearest") == 0) {
            use_nearest = 1;
        } else if (strcmp(argv[i], "--headless") == 0 && i + 1 < argc) {
            headless_ppm = argv[++i];
        }
    }

    WlApp wl = {0};
    wl.width = width;
    wl.height = height;
    if (!headless_ppm) {
        wl.display = wl_display_connect(NULL);
        if (!wl.display) {
            fprintf(stderr, "Failed to connect to Wayland display (use --headless out.ppm for offscreen)\n");
            return 1;
        }
        wl.registry = wl_display_get_registry(wl.display);
        wl_registry_add_listener(wl.registry, &kRegListener, &wl);
        wl_display_roundtrip(wl.display);
        if (!wl.compositor || !wl.xdg_wm_base) {
            fprintf(stderr, "Missing wl_compositor or xdg_wm_base\n");
            return 1;
        }
        wl.surface = wl_compositor_create_surface(wl.compositor);
        wl.xdg_surface = xdg_wm_base_get_xdg_surface(wl.xdg_wm_base, wl.surface);
        xdg_surface_add_listener(wl.xdg_surface, &kXdgSurfListener, &wl);
        wl.xdg_toplevel = xdg_surface_get_toplevel(wl.xdg_surface);
        xdg_toplevel_add_listener(wl.xdg_toplevel, &kToplevelListener, &wl);
        xdg_toplevel_set_title(wl.xdg_toplevel, "VROOOM — Textured vkcube (Mipmaps + Sampler Cache)");
        xdg_toplevel_set_app_id(wl.xdg_toplevel, "vrooom.tex_vkcube");
        wl_surface_commit(wl.surface);
        while (!wl.configured && !wl.closed) {
            wl_display_dispatch(wl.display);
        }
        width = wl.width;
        height = wl.height;
    }

    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_tex_vkcube",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = headless_ppm ? 0 : 2,
        .ppEnabledExtensionNames = headless_ppm ? NULL : inst_exts,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!headless_ppm) {
        VkWaylandSurfaceCreateInfoKHR wsci = {
            .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
            .display = wl.display,
            .surface = wl.surface,
        };
        VK_CHECK(vkCreateWaylandSurfaceKHR(inst, &wsci, NULL, &surface));
    }

    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));
    VkPhysicalDeviceProperties props = {0};
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("[tex-vkcube] Device: %s (%ux%u, filter=%s, mode=%s)\n",
           props.deviceName, width, height,
           use_nearest ? "NEAREST" : "TRILINEAR",
           headless_ppm ? "headless" : "wayland");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = headless_ppm ? 0 : 1,
        .ppEnabledExtensionNames = headless_ppm ? NULL : dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // Swapchain (Wayland) or offscreen color image (headless)
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t sc_img_count = 1;
    VkImage sc_images[8] = {0};
    VkImageView sc_views[8] = {0};
    ImageAlloc offscreen_color = {0};

    if (!headless_ppm) {
        uint32_t fmt_count = 8;
        VkSurfaceFormatKHR fmts[8];
        VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmt_count, fmts));
        color_fmt = fmts[0].format;
        VkSwapchainCreateInfoKHR scci = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface = surface,
            .minImageCount = 3,
            .imageFormat = color_fmt,
            .imageColorSpace = fmts[0].colorSpace,
            .imageExtent = {width, height},
            .imageArrayLayers = 1,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            .presentMode = VK_PRESENT_MODE_FIFO_KHR,
            .clipped = VK_TRUE,
        };
        VK_CHECK(vkCreateSwapchainKHR(dev, &scci, NULL, &swapchain));
        sc_img_count = 8;
        VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sc_img_count, sc_images));
        for (uint32_t i = 0; i < sc_img_count; ++i) {
            VkImageViewCreateInfo ivci = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = sc_images[i],
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = color_fmt,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &sc_views[i]));
        }
    } else {
        offscreen_color = create_image_2d(
            dev, width, height, 1, color_fmt,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        sc_images[0] = offscreen_color.image;
        sc_views[0] = offscreen_color.view;
    }

    // D24_UNORM_S8_UINT depth/stencil buffer!
    ImageAlloc depth_img = create_image_2d(
        dev, width, height, 1, VK_FORMAT_D24_UNORM_S8_UINT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);

    // Procedural 256x256 mipmapped textures: Tex A (RGBA8) + Tex B (BGRA8)
    const uint32_t TW = 256, TH = 256, TMIPS = 9;
    ImageAlloc tex_a = create_image_2d(
        dev, TW, TH, TMIPS, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    ImageAlloc tex_b = create_image_2d(
        dev, TW, TH, TMIPS, VK_FORMAT_B8G8R8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    BufAlloc stage_a = create_buf(dev, TW * TH * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    BufAlloc stage_b = create_buf(dev, TW * TH * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    fill_tech_tile_rgba8((uint8_t *)stage_a.mapped, TW, TH);
    fill_uv_pattern_bgra8((uint8_t *)stage_b.mapped, TW, TH);

    BufAlloc vb = create_buf(dev, sizeof(kCubeVerts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb.mapped, kCubeVerts, sizeof(kCubeVerts));
    BufAlloc ubo_buf = create_buf(dev, sizeof(CubeUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

    // Sampler
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = use_nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
        .minFilter = use_nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
        .mipmapMode = use_nearest ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = (float)(TMIPS - 1),
    };
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci, NULL, &sampler));

    // Descriptor layout, pool & 2 descriptor sets (RGBA8 tex_a vs BGRA8 tex_b on SAME pipeline!)
    VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl));

    VkDescriptorPoolSize psizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 4,
        .poolSizeCount = 2,
        .pPoolSizes = psizes,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetLayout dsls[2] = {dsl, dsl};
    VkDescriptorSet dsets[2] = {0};
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 2,
        .pSetLayouts = dsls,
    };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));

    VkDescriptorBufferInfo bi_ubo = {ubo_buf.buf, 0, sizeof(CubeUbo)};
    VkDescriptorImageInfo ii_a = {sampler, tex_a.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_b = {sampler, tex_b.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[4] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[0], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[0], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_a},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[1], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[1], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_b},
    };
    vkUpdateDescriptorSets(dev, 4, writes, 0, NULL);

    // RenderPass & Framebuffers
    VkAttachmentDescription atts[2] = {
        {
            .format = color_fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        },
        {
            .format = VK_FORMAT_D24_UNORM_S8_UINT,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };
    VkAttachmentReference cref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &cref,
        .pDepthStencilAttachment = &dref,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = atts,
        .subpassCount = 1,
        .pSubpasses = &subpass,
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

    VkFramebuffer fbs[8] = {0};
    for (uint32_t i = 0; i < sc_img_count; ++i) {
        VkImageView fb_atts[2] = {sc_views[i], depth_img.view};
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rp,
            .attachmentCount = 2,
            .pAttachments = fb_atts,
            .width = width,
            .height = height,
            .layers = 1,
        };
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fbs[i]));
    }

    // Pipeline
    size_t vs_sz = 0, fs_sz = 0;
    uint32_t *vs_words = read_spv(argv[1], &vs_sz);
    uint32_t *fs_words = read_spv(argv[2], &fs_sz);
    VkShaderModule sm_vs = VK_NULL_HANDLE, sm_fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = vs_sz; smci.pCode = vs_words;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm_vs));
    smci.codeSize = fs_sz; smci.pCode = fs_words;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm_fs));

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_fs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(CubeVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[4] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CubeVertex, px)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CubeVertex, nx)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(CubeVertex, u)},
        {3, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CubeVertex, tr)},
    };
    VkPipelineVertexInputStateCreateInfo vis = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 4,
        .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ias = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = {0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {width, height}};
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp,
        .scissorCount = 1, .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineDepthStencilStateCreateInfo dss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    VkPipelineColorBlendAttachmentState cb_att = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cb_att,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vis,
        .pInputAssemblyState = &ias,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pDepthStencilState = &dss,
        .pColorBlendState = &cbs,
        .layout = pl,
        .renderPass = rp,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

    // Command pool & buffer
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    // One-time upload of both 256x256 textures + on-device mipmap blit chains!
    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
    VkBufferImageCopy bic = {
        .bufferOffset = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {TW, TH, 1},
    };
    vkCmdCopyBufferToImage(cmd, stage_a.buf, tex_a.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    vkCmdCopyBufferToImage(cmd, stage_b.buf, tex_b.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    generate_mipmaps(cmd, tex_a.image, TW, TH, TMIPS);
    generate_mipmaps(cmd, tex_b.image, TW, TH, TMIPS);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo up_si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    VK_CHECK(vkQueueSubmit(queue, 1, &up_si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // Sync objects
    VkSemaphoreCreateInfo sem_ci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore img_avail = VK_NULL_HANDLE, render_done = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &sem_ci, NULL, &img_avail));
    VK_CHECK(vkCreateSemaphore(dev, &sem_ci, NULL, &render_done));

    VkClearValue clears[2] = {
        {.color = {.float32 = {0.06f, 0.08f, 0.13f, 1.0f}}},
        {.depthStencil = {1.0f, 0}},
    };

    if (headless_ppm) {
        // Render 1 crisp frame showing 3 faces (both RGBA8 tech tile + BGRA8 pattern!)
        update_cube_ubo((CubeUbo *)ubo_buf.mapped, 2.05f, (float)width / (float)height);
        BufAlloc rb = create_buf(dev, (VkDeviceSize)width * height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp,
            .framebuffer = fbs[0],
            .renderArea = {{0, 0}, {width, height}},
            .clearValueCount = 2,
            .pClearValues = clears,
        };
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize vb_off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vb.buf, &vb_off);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[0], 0, NULL);
        vkCmdDraw(cmd, 18, 1, 0, 0);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[1], 0, NULL);
        vkCmdDraw(cmd, 18, 1, 18, 0);
        vkCmdEndRenderPass(cmd);

        VkBufferImageCopy copy_reg = {
            .bufferOffset = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {width, height, 1},
        };
        vkCmdCopyImageToBuffer(cmd, sc_images[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &copy_reg);
        VK_CHECK(vkEndCommandBuffer(cmd));

        double t0 = now_sec();
        VK_CHECK(vkQueueSubmit(queue, 1, &up_si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        double ms = (now_sec() - t0) * 1000.0;

        FILE *f = fopen(headless_ppm, "wb");
        assert(f != NULL);
        fprintf(f, "P6\n%u %u\n255\n", width, height);
        const uint8_t *px = (const uint8_t *)rb.mapped;
        for (uint32_t i = 0; i < width * height; ++i) {
            fwrite(px + i * 4, 1, 3, f);
        }
        fclose(f);
        printf("[tex-vkcube] Wrote %ux%u headless frame to %s in %.2f ms\n", width, height, headless_ppm, ms);
        destroy_buf(dev, &rb);
    } else {
        double t_start = now_sec();
        uint32_t frame = 0;
        while (!wl.closed && (max_frames == 0 || frame < max_frames)) {
            wl_display_dispatch_pending(wl.display);
            uint32_t img_idx = 0;
            VkResult acq = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, img_avail, VK_NULL_HANDLE, &img_idx);
            if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
                break;
            }
            float t = (float)(now_sec() - t_start);
            update_cube_ubo((CubeUbo *)ubo_buf.mapped, t, (float)width / (float)height);

            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
            VkRenderPassBeginInfo rpbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fbs[img_idx],
                .renderArea = {{0, 0}, {width, height}},
                .clearValueCount = 2,
                .pClearValues = clears,
            };
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize vb_off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb.buf, &vb_off);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[0], 0, NULL);
            vkCmdDraw(cmd, 18, 1, 0, 0);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[1], 0, NULL);
            vkCmdDraw(cmd, 18, 1, 18, 0);
            vkCmdEndRenderPass(cmd);
            VK_CHECK(vkEndCommandBuffer(cmd));

            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &img_avail,
                .pWaitDstStageMask = &wait_stage,
                .commandBufferCount = 1,
                .pCommandBuffers = &cmd,
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &render_done,
            };
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));

            VkPresentInfoKHR pi = {
                .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &render_done,
                .swapchainCount = 1,
                .pSwapchains = &swapchain,
                .pImageIndices = &img_idx,
            };
            VK_CHECK(vkQueuePresentKHR(queue, &pi));
            frame++;
        }
        double elapsed = now_sec() - t_start;
        printf("[tex-vkcube] Rendered %u frames in %.2fs (%.1f FPS)\n",
               frame, elapsed, elapsed > 0.0 ? (double)frame / elapsed : 0.0);
    }

    VK_CHECK(vkDeviceWaitIdle(dev));
    vkDestroySemaphore(dev, render_done, NULL);
    vkDestroySemaphore(dev, img_avail, NULL);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyShaderModule(dev, sm_vs, NULL);
    vkDestroyShaderModule(dev, sm_fs, NULL);
    for (uint32_t i = 0; i < sc_img_count; ++i) {
        vkDestroyFramebuffer(dev, fbs[i], NULL);
        if (!headless_ppm) {
            vkDestroyImageView(dev, sc_views[i], NULL);
        }
    }
    vkDestroyRenderPass(dev, rp, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroySampler(dev, sampler, NULL);
    destroy_buf(dev, &ubo_buf);
    destroy_buf(dev, &vb);
    destroy_buf(dev, &stage_b);
    destroy_buf(dev, &stage_a);
    destroy_image_2d(dev, &tex_b);
    destroy_image_2d(dev, &tex_a);
    destroy_image_2d(dev, &depth_img);
    if (headless_ppm) {
        destroy_image_2d(dev, &offscreen_color);
    } else {
        vkDestroySwapchainKHR(dev, swapchain, NULL);
        vkDestroySurfaceKHR(inst, surface, NULL);
    }
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    if (!headless_ppm) {
        xdg_toplevel_destroy(wl.xdg_toplevel);
        xdg_surface_destroy(wl.xdg_surface);
        wl_surface_destroy(wl.surface);
        xdg_wm_base_destroy(wl.xdg_wm_base);
        wl_compositor_destroy(wl.compositor);
        wl_registry_destroy(wl.registry);
        wl_display_disconnect(wl.display);
    }
    free(vs_words);
    free(fs_words);
    return 0;
}
