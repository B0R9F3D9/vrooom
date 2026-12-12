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

// Live Wayland Vulkan Swapchain demo for VROOOM!
// Opens a real xdg_toplevel window, creates a VK_KHR_wayland_surface +
// VK_KHR_swapchain (zero-copy udmabuf/zwp_linux_dmabuf_v1 with wl_shm fallback),
// and renders a smoothly spinning RGB triangle via Cranelift wide-wave JIT.
//
// Usage:
//   wayland_window <spin_tri.vert.spv> <tri.frag.spv> [--frames N]
//   (--frames 0 runs interactively until you close the window!)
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
    float x, y;
    float r, g, b;
} Vertex;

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
static const struct xdg_wm_base_listener kWmListener = {
    .ping = xdg_wm_base_ping,
};

static void xdg_surface_configure(void *data, struct xdg_surface *surf, uint32_t serial) {
    WlApp *app = (WlApp *)data;
    xdg_surface_ack_configure(surf, serial);
    app->configured = 1;
}
static const struct xdg_surface_listener kXdgSurfListener = {
    .configure = xdg_surface_configure,
};

static void xdg_toplevel_configure(
    void *data, struct xdg_toplevel *tl, int32_t w, int32_t h, struct wl_array *states) {
    (void)tl;
    (void)states;
    WlApp *app = (WlApp *)data;
    if (w > 0 && h > 0) {
        app->width = (uint32_t)w;
        app->height = (uint32_t)h;
    }
}
static void xdg_toplevel_close(void *data, struct xdg_toplevel *tl) {
    (void)tl;
    WlApp *app = (WlApp *)data;
    app->closed = 1;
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

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <spin_tri.vert.spv> <tri.frag.spv> [--frames N]\n", argv[0]);
        return 1;
    }
    uint32_t max_frames = 180;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            max_frames = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
    }

    // 1. Connect to Wayland compositor and open an xdg_toplevel window
    WlApp wl = {0};
    wl.width = 640;
    wl.height = 640;
    wl.display = wl_display_connect(NULL);
    if (!wl.display) {
        fprintf(stderr, "Failed to connect to Wayland display\n");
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
    xdg_toplevel_set_title(wl.xdg_toplevel, "VROOOM — Vulkan Rust Out-of-Order Machine");
    xdg_toplevel_set_app_id(wl.xdg_toplevel, "vrooom.demo");
    wl_surface_commit(wl.surface);
    while (!wl.configured && !wl.closed) {
        wl_display_dispatch(wl.display);
    }

    // 2. Vulkan Instance + Wayland Surface + Device
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_wayland_window",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkWaylandSurfaceCreateInfoKHR wsci = {
        .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
        .display = wl.display,
        .surface = wl.surface,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(vkCreateWaylandSurfaceKHR(inst, &wsci, NULL, &surface));

    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));

    VkPhysicalDeviceProperties props = {0};
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("[wayland-demo] Device: %s (%ux%u)\n", props.deviceName, wl.width, wl.height);

    VkBool32 supported = VK_FALSE;
    VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pd, 0, surface, &supported));
    assert(supported == VK_TRUE);

    VkSurfaceCapabilitiesKHR caps = {0};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps));

    uint32_t fmt_count = 0;
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmt_count, NULL));
    assert(fmt_count > 0);
    VkSurfaceFormatKHR formats[8];
    if (fmt_count > 8) fmt_count = 8;
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmt_count, formats));
    VkSurfaceFormatKHR chosen_fmt = formats[0];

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
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // 3. Swapchain + ImageViews + RenderPass + Framebuffers
    VkSwapchainCreateInfoKHR scci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = 3,
        .imageFormat = chosen_fmt.format,
        .imageColorSpace = chosen_fmt.colorSpace,
        .imageExtent = {wl.width, wl.height},
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &scci, NULL, &swapchain));

    uint32_t img_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &img_count, NULL));
    assert(img_count >= 2 && img_count <= 8);
    VkImage sc_images[8];
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &img_count, sc_images));

    VkAttachmentDescription att = {
        .format = chosen_fmt.format,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    };
    VkAttachmentReference color_ref = {
        .attachment = 0,
        .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
    };
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &render_pass));

    VkImageView sc_views[8];
    VkFramebuffer sc_fbs[8];
    for (uint32_t i = 0; i < img_count; i++) {
        VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = sc_images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = chosen_fmt.format,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &sc_views[i]));
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = render_pass,
            .attachmentCount = 1,
            .pAttachments = &sc_views[i],
            .width = wl.width,
            .height = wl.height,
            .layers = 1,
        };
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &sc_fbs[i]));
    }

    // 4. Vertex buffer + Graphics Pipeline
    const Vertex verts[3] = {
        { 0.0f,  -0.75f, 1.0f, 0.15f, 0.15f},
        {-0.65f,  0.55f, 0.15f, 1.0f, 0.25f},
        { 0.65f,  0.55f, 0.15f, 0.45f, 1.0f},
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sizeof(verts),
        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer vb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &vb));
    VkMemoryRequirements req = {0};
    vkGetBufferMemoryRequirements(dev, vb, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &vb_mem));
    VK_CHECK(vkBindBufferMemory(dev, vb, vb_mem, 0));
    void *vb_ptr = NULL;
    VK_CHECK(vkMapMemory(dev, vb_mem, 0, sizeof(verts), 0, &vb_ptr));
    memcpy(vb_ptr, verts, sizeof(verts));
    vkUnmapMemory(dev, vb_mem);

    size_t vs_sz = 0, fs_sz = 0;
    uint32_t *vs_code = read_spv(argv[1], &vs_sz);
    uint32_t *fs_code = read_spv(argv[2], &fs_sz);
    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = vs_sz, .pCode = vs_code,
    };
    VkShaderModuleCreateInfo fs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = fs_sz, .pCode = fs_code,
    };
    VK_CHECK(vkCreateShaderModule(dev, &vs_ci, NULL, &vs_mod));
    VK_CHECK(vkCreateShaderModule(dev, &fs_ci, NULL, &fs_mod));
    free(vs_code);
    free(fs_code);

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0,
        .size = sizeof(float),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pipe_layout));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {
        .binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    VkVertexInputAttributeDescription vattrs[2] = {
        {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0},
        {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 8},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = {0.0f, 0.0f, (float)wl.width, (float)wl.height, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {wl.width, wl.height}};
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp,
        .scissorCount = 1, .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cbs,
        .layout = pipe_layout,
        .renderPass = render_pass,
        .subpass = 0,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));

    // 5. Command Pool, Buffers & Sync Objects
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cmd_pool));

    VkCommandBuffer cbs_arr[8];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = img_count,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cbs_arr));

    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore img_avail = VK_NULL_HANDLE, render_done = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &img_avail));
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &render_done));

    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    VkFence frame_fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &frame_fence));

    // 6. Live Present Loop!
    double start_t = now_sec();
    uint32_t frame = 0;
    while (!wl.closed && (max_frames == 0 || frame < max_frames)) {
        wl_display_dispatch_pending(wl.display);
        wl_display_flush(wl.display);

        VK_CHECK(vkWaitForFences(dev, 1, &frame_fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &frame_fence));

        uint32_t img_idx = 0;
        VkResult acq = vkAcquireNextImageKHR(
            dev, swapchain, UINT64_MAX, img_avail, VK_NULL_HANDLE, &img_idx);
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            fprintf(stderr, "vkAcquireNextImageKHR failed: %d\n", acq);
            break;
        }

        double t = now_sec() - start_t;
        float angle = (float)(t * 1.4);
        float bg_r = 0.08f + 0.04f * sinf(angle);
        float bg_g = 0.10f + 0.04f * cosf(angle * 0.7f);
        float bg_b = 0.18f;

        VkCommandBuffer cb = cbs_arr[img_idx];
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));

        VkClearValue clear_val = {.color = {.float32 = {bg_r, bg_g, bg_b, 1.0f}}};
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = render_pass,
            .framebuffer = sc_fbs[img_idx],
            .renderArea = {{0, 0}, {wl.width, wl.height}},
            .clearValueCount = 1,
            .pClearValues = &clear_val,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize vb_off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb, &vb_off);
        vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &angle);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHECK(vkEndCommandBuffer(cb));

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &img_avail,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &render_done,
        };
        VK_CHECK(vkQueueSubmit(queue, 1, &si, frame_fence));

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

    double elapsed = now_sec() - start_t;
    printf("[wayland-demo] Presented %u frames in %.2f s (%.1f FPS)\n",
           frame, elapsed, elapsed > 0.0 ? (double)frame / elapsed : 0.0);

    vkDeviceWaitIdle(dev);
    vkDestroyFence(dev, frame_fence, NULL);
    vkDestroySemaphore(dev, render_done, NULL);
    vkDestroySemaphore(dev, img_avail, NULL);
    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    vkDestroyBuffer(dev, vb, NULL);
    vkFreeMemory(dev, vb_mem, NULL);
    for (uint32_t i = 0; i < img_count; i++) {
        vkDestroyFramebuffer(dev, sc_fbs[i], NULL);
        vkDestroyImageView(dev, sc_views[i], NULL);
    }
    vkDestroyRenderPass(dev, render_pass, NULL);
    vkDestroySwapchainKHR(dev, swapchain, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroySurfaceKHR(inst, surface, NULL);
    vkDestroyInstance(inst, NULL);

    xdg_toplevel_destroy(wl.xdg_toplevel);
    xdg_surface_destroy(wl.xdg_surface);
    wl_surface_destroy(wl.surface);
    xdg_wm_base_destroy(wl.xdg_wm_base);
    wl_compositor_destroy(wl.compositor);
    wl_registry_destroy(wl.registry);
    wl_display_disconnect(wl.display);
    return 0;
}
