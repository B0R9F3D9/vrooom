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

// End-to-end Milestone 2 Vulkan 1.3 Graphics Pipeline smoke test linked against
// the real system Khronos Vulkan Loader (libvulkan.so.1) with
// VK_DRIVER_FILES=./vrooom_icd.json.
//
// Renders 3 triangles using VK_KHR_dynamic_rendering + Cranelift wide-wave VS/FS +
// pull-model barycentric interpolation + lock-free 64^3 TileRunScheduler:
//   1. Large interpolated RGB triangle at z = 0.5
//   2. Overlapping Yellow triangle at z = 0.5 (tests strict per-tile FIFO painter's order!)
//   3. Cyan wing triangle at z = 0.8 (passes depth outside RGB tri, rejected behind RGB tri!)
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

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

static uint32_t* read_spv(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V file: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    size_t n = fread(buf, 1, (size_t)sz, f);
    assert(n == (size_t)sz);
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

typedef struct {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
} ImageAlloc;

static ImageAlloc create_image_2d(
    VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
    VkImageAspectFlags aspect) {
    ImageAlloc out = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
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
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    assert(vkCreateImageView(dev, &ivci, NULL, &out.view) == VK_SUCCESS);
    return out;
}

static void destroy_image_2d(VkDevice dev, ImageAlloc* img) {
    vkDestroyImageView(dev, img->view, NULL);
    vkDestroyImage(dev, img->image, NULL);
    vkFreeMemory(dev, img->mem, NULL);
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;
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

static void destroy_buf(VkDevice dev, BufAlloc* b) {
    vkUnmapMemory(dev, b->mem);
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

static void pixel_at(const uint8_t* rgba, uint32_t w, uint32_t x, uint32_t y, uint8_t out[4]) {
    const uint8_t* p = rgba + ((size_t)y * w + x) * 4;
    out[0] = p[0];
    out[1] = p[1];
    out[2] = p[2];
    out[3] = p[3];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <tri.vert.spv> <tri.frag.spv> [out.ppm]\n", argv[0]);
        return 1;
    }
    const char* out_ppm = (argc >= 4) ? argv[3] : "/tmp/vrooom_triangle.ppm";
    const uint32_t W = 512;
    const uint32_t H = 512;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_triangle_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));

    VkPhysicalDeviceProperties props = {0};
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("[graphics] Device: %s\n", props.deviceName);

    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f13,
    };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    assert(f13.dynamicRendering == VK_TRUE);
    assert(f13.synchronization2 == VK_TRUE);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceDynamicRenderingFeatures drf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .dynamicRendering = VK_TRUE,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &drf,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // Create color + depth images and readback buffer
    ImageAlloc color_img = create_image_2d(
        dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    ImageAlloc depth_img = create_image_2d(
        dev, W, H, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    BufAlloc readback = create_buf(
        dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Vertex buffer: 3 triangles (9 vertices)
    const Vertex verts[9] = {
        // Tri 0: Big interpolated RGB triangle (z = 0.5)
        { 0.0f, -0.8f,  1.0f, 0.0f, 0.0f}, // Red apex   -> (256.0,  51.2)
        {-0.8f,  0.8f,  0.0f, 1.0f, 0.0f}, // Green left -> ( 51.2, 460.8)
        { 0.8f,  0.8f,  0.0f, 0.0f, 1.0f}, // Blue right -> (460.8, 460.8)

        // Tri 1: Overlapping Yellow triangle at exact same z = 0.5 (tests strict tile FIFO!)
        { 0.0f, -0.2f,  1.0f, 1.0f, 0.0f}, // (256.0, 204.8)
        {-0.25f, 0.25f, 1.0f, 1.0f, 0.0f}, // (192.0, 320.0)
        { 0.25f, 0.25f, 1.0f, 1.0f, 0.0f}, // (320.0, 320.0)

        // Tri 2: Cyan wing triangle at z = 0.8 (visible outside Tri 0, rejected behind Tri 0!)
        {-0.9f,  0.40f, 0.0f, 1.0f, 1.0f}, // ( 25.6, 358.4)
        {-0.9f,  0.65f, 0.0f, 1.0f, 1.0f}, // ( 25.6, 422.4)
        { 0.9f,  0.525f,0.0f, 1.0f, 1.0f}, // (486.4, 390.4)
    };
    BufAlloc vb = create_buf(dev, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb.mapped, verts, sizeof(verts));

    // Load SPIR-V shaders
    size_t vs_sz = 0, fs_sz = 0;
    uint32_t* vs_code = read_spv(argv[1], &vs_sz);
    uint32_t* fs_code = read_spv(argv[2], &fs_sz);

    VkShaderModuleCreateInfo vs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = vs_sz,
        .pCode = vs_code,
    };
    VkShaderModuleCreateInfo fs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = fs_sz,
        .pCode = fs_code,
    };
    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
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
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs_mod,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs_mod,
            .pName = "main",
        },
    };
    VkVertexInputBindingDescription vbind = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    VkVertexInputAttributeDescription vattrs[2] = {
        {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0},
        {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 8},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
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
    VkPipelineDepthStencilStateCreateInfo dss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dyn_states,
    };
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_fmt,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &prci,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &dss,
        .pColorBlendState = &cbs,
        .pDynamicState = &dyn,
        .layout = pipe_layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));

    // Command pool & buffer
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cmd_pool));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = color_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.1f, 0.15f, 0.25f, 1.0f}}},
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };
    vkCmdBeginRendering(cb, &ri);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);

    VkDeviceSize vb_off = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &vb_off);

    // Draw 1: Big RGB triangle at z = 0.5
    float z0 = 0.5f;
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z0);
    vkCmdDraw(cb, 3, 1, 0, 0);

    // Draw 2: Overlapping Yellow triangle at same z = 0.5 (must strictly overwrite via FIFO!)
    float z1 = 0.5f;
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z1);
    vkCmdDraw(cb, 3, 1, 3, 0);

    // Draw 3: Cyan wing triangle at z = 0.8 (passes outside RGB tri, rejected behind RGB tri!)
    float z2 = 0.8f;
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z2);
    vkCmdDraw(cb, 3, 1, 6, 0);

    vkCmdEndRendering(cb);

    VkBufferImageCopy region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset = {0, 0, 0},
        .imageExtent = {W, H, 1},
    };
    vkCmdCopyImageToBuffer(
        cb, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;

    const uint8_t* rgba = (const uint8_t*)readback.mapped;

    // Save PPM for visual inspection
    FILE* ppm = fopen(out_ppm, "wb");
    if (ppm) {
        fprintf(ppm, "P6\n%u %u\n255\n", W, H);
        for (uint32_t i = 0; i < W * H; i++) {
            fputc(rgba[i * 4 + 0], ppm);
            fputc(rgba[i * 4 + 1], ppm);
            fputc(rgba[i * 4 + 2], ppm);
        }
        fclose(ppm);
    }

    // 1. Verify exact background clear color (26, 38, 64, 255) on all 4 corners
    uint32_t corners[4][2] = {{4, 4}, {W - 5, 4}, {4, H - 5}, {W - 5, H - 5}};
    for (int i = 0; i < 4; i++) {
        uint8_t px[4];
        pixel_at(rgba, W, corners[i][0], corners[i][1], px);
        if (px[0] != 26 || px[1] != 38 || px[2] != 64 || px[3] != 255) {
            fprintf(stderr, "FAIL: corner (%u,%u) got (%u,%u,%u,%u) expected (26,38,64,255)\n",
                    corners[i][0], corners[i][1], px[0], px[1], px[2], px[3]);
            return 1;
        }
    }

    // 2. Verify RGB triangle corners & pull-model barycentric interpolation
    uint8_t p_red[4], p_green[4], p_blue[4];
    pixel_at(rgba, W, 256, 70, p_red);
    pixel_at(rgba, W, 80, 445, p_green);
    pixel_at(rgba, W, 432, 445, p_blue);
    printf("[graphics] RGB probes: apex=(%u,%u,%u) left=(%u,%u,%u) right=(%u,%u,%u)\n",
           p_red[0], p_red[1], p_red[2],
           p_green[0], p_green[1], p_green[2],
           p_blue[0], p_blue[1], p_blue[2]);
    assert(p_red[0] > 235 && p_red[1] < 20 && p_red[2] < 20 && p_red[3] == 255);
    assert(p_green[1] > 215 && p_green[0] < 20 && p_green[2] < 35 && p_green[3] == 255);
    assert(p_blue[2] > 215 && p_blue[0] < 20 && p_blue[1] < 35 && p_blue[3] == 255);

    // Check smooth barycentric sum R + G + B == 255 across lower RGB scanline y = 435
    int prev_b = -1;
    for (uint32_t x = 100; x <= 412; x++) {
        uint8_t px[4];
        pixel_at(rgba, W, x, 435, px);
        int sum = (int)px[0] + (int)px[1] + (int)px[2];
        if (abs(sum - 255) > 3) {
            fprintf(stderr, "FAIL: barycentric sum at (%u,435) = %d (%u,%u,%u)\n",
                    x, sum, px[0], px[1], px[2]);
            return 1;
        }
        if (prev_b >= 0 && (int)px[2] < prev_b - 1) {
            fprintf(stderr, "FAIL: non-monotonic B gradient at (%u,435): %u < %d\n",
                    x, px[2], prev_b);
            return 1;
        }
        prev_b = (int)px[2];
    }

    // 3. Verify strict per-tile FIFO painter's order across interior 64x40 block of Yellow Tri 1
    uint32_t yellow_checked = 0;
    for (uint32_t y = 265; y < 310; y++) {
        for (uint32_t x = 224; x < 288; x++) {
            uint8_t px[4];
            pixel_at(rgba, W, x, y, px);
            if (px[0] != 255 || px[1] != 255 || px[2] != 0 || px[3] != 255) {
                fprintf(stderr, "FAIL: FIFO painter order violated at (%u,%u): got (%u,%u,%u,%u) expected Yellow\n",
                        x, y, px[0], px[1], px[2], px[3]);
                return 1;
            }
            yellow_checked++;
        }
    }

    // 4. Verify depth test: Cyan Tri 2 at z = 0.8 passes outside Tri 0, rejected behind Tri 0!
    uint8_t p_cyan[4], p_occluded[4];
    pixel_at(rgba, W, 45, 390, p_cyan);
    pixel_at(rgba, W, 256, 390, p_occluded);
    printf("[graphics] Depth probes: cyan_wing=(%u,%u,%u) behind_rgb=(%u,%u,%u)\n",
           p_cyan[0], p_cyan[1], p_cyan[2],
           p_occluded[0], p_occluded[1], p_occluded[2]);
    assert(p_cyan[0] == 0 && p_cyan[1] == 255 && p_cyan[2] == 255 && p_cyan[3] == 255);
    // At (256, 390), Tri 0 (z=0.5) must win over Tri 2 (z=0.8): R ~ 44, G ~ 105, B ~ 105!
    assert(p_occluded[0] > 30 && p_occluded[0] < 65);
    assert(p_occluded[1] > 90 && p_occluded[1] < 125);
    assert(p_occluded[2] > 90 && p_occluded[2] < 125);

    printf("PASS: 512x512 RGB+FIFO+Depth rendered & verified (%u FIFO overlap px) in %.2f ms -> %s\n",
           yellow_checked, elapsed_ms, out_ppm);

    // Clean teardown
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    destroy_buf(dev, &vb);
    destroy_buf(dev, &readback);
    destroy_image_2d(dev, &depth_img);
    destroy_image_2d(dev, &color_img);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
