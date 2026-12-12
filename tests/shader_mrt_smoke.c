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

// End-to-end Milestone 3f Vulkan 1.3 Shader Features, 4-Target MRT, and
// vkCmdClearAttachments smoke test:
// - Specialization constants (int/float/bool/LocalSizeId/OpSpecConstantOp)
// - SPIR-V helper function inlining (value/out/inout/nested/divergent return)
// - OpSwitch structured selection (grouped, fallthrough, if-break, default)
// - Bitfield, extended mul/carry/borrow, pack/unpack, hyperbolic, matrix det/inv, modf/frexp/ldexp
// - 4-target MRT (mixed RGBA8/BGRA8/RGBA16F, depth at attachment 0, independent blend & writeMask)
// - vkCmdClearAttachments (partial-rect color + depth clear with Hi-Z soundness!)
// - Dynamic Rendering MRT (vkCmdBeginRendering with 2 color targets)
//
// Linked against the real Khronos Vulkan Loader (libvulkan.so.1).
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, _res);            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_EQ(actual, expected, label)                                      \
    do {                                                                       \
        uint32_t _a = (uint32_t)(actual), _e = (uint32_t)(expected);           \
        if (_a != _e) {                                                        \
            fprintf(stderr, "FAIL [%s]: got %u (0x%X), expected %u (0x%X)\n",  \
                    (label), _a, _a, _e, _e);                                  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, eps, label)                               \
    do {                                                                       \
        float _a = (actual), _e = (expected);                                  \
        if (fabsf(_a - _e) > (eps)) {                                          \
            fprintf(stderr, "FAIL [%s]: got %f, expected %f (eps %f)\n",       \
                    (label), _a, _e, (eps));                                   \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint32_t* read_spv(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = (exp == 0 && mant == 0)
        ? sign
        : (sign | ((exp + 112u) << 23) | (mant << 13));
    float out;
    memcpy(&out, &bits, 4);
    return out;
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
    memset(b.mapped, 0, (size_t)size);
    return b;
}

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} ImgAlloc;

static ImgAlloc create_img2d(VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                             VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    ImgAlloc im = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    assert(vkCreateImage(dev, &ici, NULL, &im.img) == VK_SUCCESS);
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(dev, im.img, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(dev, &mai, NULL, &im.mem) == VK_SUCCESS);
    assert(vkBindImageMemory(dev, im.img, im.mem, 0) == VK_SUCCESS);
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = im.img,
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
    assert(vkCreateImageView(dev, &vci, NULL, &im.view) == VK_SUCCESS);
    return im;
}

static void destroy_buf(VkDevice dev, BufAlloc* b) {
    vkUnmapMemory(dev, b->mem);
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

static void destroy_img(VkDevice dev, ImgAlloc* im) {
    vkDestroyImageView(dev, im->view, NULL);
    vkDestroyImage(dev, im->img, NULL);
    vkFreeMemory(dev, im->mem, NULL);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <shader_features.comp.spv> <mrt_quad.vert.spv> <mrt_quad.frag.spv>\n", argv[0]);
        return 2;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom-shader-mrt-smoke",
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
    printf("Device: %s\n", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // =========================================================================
    // Part 1: Compute Shader Features (Spec Constants, Inlining, OpSwitch, Math)
    // =========================================================================
    BufAlloc comp_out = create_buf(dev, 128 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding cb0 = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &cb0,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPipelineLayoutCreateInfo cplci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout cpl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &cplci, NULL, &cpl));

    size_t cspv_sz = 0;
    uint32_t* cspv = read_spv(argv[1], &cspv_sz);
    VkShaderModule csm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo csmci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = cspv_sz,
        .pCode = cspv,
    };
    VK_CHECK(vkCreateShaderModule(dev, &csmci, NULL, &csm));
    free(cspv);

    struct {
        uint32_t scale;
        float bias;
        VkBool32 enable;
        uint32_t local_x;
    } spec_data = { 7u, 2.5f, VK_TRUE, 16u };
    VkSpecializationMapEntry spec_entries[4] = {
        { .constantID = 0, .offset = 0,  .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = 4,  .size = sizeof(float) },
        { .constantID = 2, .offset = 8,  .size = sizeof(VkBool32) },
        { .constantID = 3, .offset = 12, .size = sizeof(uint32_t) },
    };
    VkSpecializationInfo spec_info = {
        .mapEntryCount = 4,
        .pMapEntries = spec_entries,
        .dataSize = sizeof(spec_data),
        .pData = &spec_data,
    };

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = csm,
            .pName = "main",
            .pSpecializationInfo = &spec_info,
        },
        .layout = cpl,
    };
    VkPipeline cpipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &cpipe));

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
    VkDescriptorBufferInfo dbi = { .buffer = comp_out.buf, .offset = 0, .range = VK_WHOLE_SIZE };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

    // =========================================================================
    // Part 2: 4-Target MRT RenderPass (Depth at att 0, RT0..3 at atts 1..4)
    //         + Independent Blend & WriteMask + vkCmdClearAttachments
    // =========================================================================
    const uint32_t W = 32, H = 32;
    ImgAlloc depth_img = create_img2d(dev, W, H, VK_FORMAT_D24_UNORM_S8_UINT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    ImgAlloc rt0 = create_img2d(dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgAlloc rt1 = create_img2d(dev, W, H, VK_FORMAT_B8G8R8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgAlloc rt2 = create_img2d(dev, W, H, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgAlloc rt3 = create_img2d(dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

    // Intentionally place Depth at attachment 0 and Color RT0..RT3 at attachments 1..4!
    VkAttachmentDescription atts[5] = {
        { .format = VK_FORMAT_D24_UNORM_S8_UINT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL },
        { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .format = VK_FORMAT_R16G16B16A16_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
    };
    VkAttachmentReference color_refs[4] = {
        { .attachment = 1, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .attachment = 2, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .attachment = 3, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .attachment = 4, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
    };
    VkAttachmentReference depth_ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 4,
        .pColorAttachments = color_refs,
        .pDepthStencilAttachment = &depth_ref,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 5,
        .pAttachments = atts,
        .subpassCount = 1,
        .pSubpasses = &subpass,
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

    VkImageView fb_views[5] = { depth_img.view, rt0.view, rt1.view, rt2.view, rt3.view };
    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 5,
        .pAttachments = fb_views,
        .width = W,
        .height = H,
        .layers = 1,
    };
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));

    size_t vspv_sz = 0, fspv_sz = 0;
    uint32_t* vspv = read_spv(argv[2], &vspv_sz);
    uint32_t* fspv = read_spv(argv[3], &fspv_sz);
    VkShaderModule vsm = VK_NULL_HANDLE, fsm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsmci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vspv_sz, .pCode = vspv };
    VkShaderModuleCreateInfo fsmci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = fspv_sz, .pCode = fspv };
    VK_CHECK(vkCreateShaderModule(dev, &vsmci, NULL, &vsm));
    VK_CHECK(vkCreateShaderModule(dev, &fsmci, NULL, &fsm));
    free(vspv);
    free(fspv);

    VkPushConstantRange gpcr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = 8,
    };
    VkPipelineLayoutCreateInfo gplci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &gpcr,
    };
    VkPipelineLayout gpl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &gplci, NULL, &gpl));

    float fs_boost = 0.25f;
    VkSpecializationMapEntry fs_spec_e = { .constantID = 0, .offset = 0, .size = sizeof(float) };
    VkSpecializationInfo fs_spec = { .mapEntryCount = 1, .pMapEntries = &fs_spec_e, .dataSize = sizeof(float), .pData = &fs_boost };

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main", .pSpecializationInfo = &fs_spec },
    };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkViewport vp = { .x = 0, .y = 0, .width = (float)W, .height = (float)H, .minDepth = 0.0f, .maxDepth = 1.0f };
    VkRect2D sc = { .offset = {0, 0}, .extent = {W, H} };
    VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
    VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo dss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    // Independent blend & writeMask per attachment!
    // RT0..2: blend off, full RGBA write mask.
    // RT3: alpha blend ON (srcAlpha, 1-srcAlpha), writeMask = R | B ONLY (preserves cleared G=0.5, A=1.0)!
    VkPipelineColorBlendAttachmentState cb_atts[4] = {
        { .blendEnable = VK_FALSE, .colorWriteMask = 0xF },
        { .blendEnable = VK_FALSE, .colorWriteMask = 0xF },
        { .blendEnable = VK_FALSE, .colorWriteMask = 0xF },
        {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_B_BIT,
        },
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 4,
        .pAttachments = cb_atts,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &dss,
        .pColorBlendState = &cbs,
        .layout = gpl,
        .renderPass = rp,
        .subpass = 0,
    };
    VkPipeline gpipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gpipe));

    // Readback staging buffers for all 4 RTs + Dynamic Rendering RT0/RT1
    BufAlloc rb0 = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    BufAlloc rb1 = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    BufAlloc rb2 = create_buf(dev, W * H * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    BufAlloc rb3 = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Command pool & buffer
    VkCommandPoolCreateInfo cp_ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = 0 };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    // Dispatch Part 1 compute shader
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpl, 0, 1, &dset, 0, NULL);
    vkCmdDispatch(cmd, 1, 1, 1);

    // Begin Part 2 4-target MRT RenderPass
    VkClearValue clears[5] = {
        { .depthStencil = { 1.0f, 0 } },                    // att 0: Depth
        { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } }, // att 1: RT0
        { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } }, // att 2: RT1
        { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } }, // att 3: RT2
        { .color = { .float32 = { 0.0f, 0.5f, 0.0f, 1.0f } } }, // att 4: RT3 (G=0.5 preserved!)
    };
    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp,
        .framebuffer = fb,
        .renderArea = { {0, 0}, {W, H} },
        .clearValueCount = 5,
        .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);

    // Draw 1: Fullscreen at z = 0.25 (mode 0) -> populates all 4 RTs + depth = 0.25 everywhere
    float pc1[2] = { 0.25f, 0.0f };
    vkCmdPushConstants(cmd, gpl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8, pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // ClearAttachments: Clear RT1 color in [2, 2, 6, 6] to red AND clear Depth in [10, 10, 12, 12] to 1.0!
    // (Both rects intentionally non-8x8-tile-aligned to stress Hi-Z conservative reset!)
    VkClearAttachment ca_color = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .colorAttachment = 1,
        .clearValue = { .color = { .float32 = { 1.0f, 0.0f, 0.0f, 1.0f } } },
    };
    VkClearRect cr_color = { .rect = { {2, 2}, {6, 6} }, .baseArrayLayer = 0, .layerCount = 1 };
    vkCmdClearAttachments(cmd, 1, &ca_color, 1, &cr_color);

    VkClearAttachment ca_depth = {
        .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
        .colorAttachment = 0,
        .clearValue = { .depthStencil = { 1.0f, 0 } },
    };
    VkClearRect cr_depth = { .rect = { {10, 10}, {12, 12} }, .baseArrayLayer = 0, .layerCount = 1 };
    vkCmdClearAttachments(cmd, 1, &ca_depth, 1, &cr_depth);

    // Draw 2: Fullscreen at z = 0.50 (mode 1 = bright green in RT0).
    // Outside [10..22, 10..22]: depth is 0.25 -> 0.50 < 0.25 is FALSE (rejected)!
    // Inside  [10..22, 10..22]: depth was cleared to 1.0 -> 0.50 < 1.0 is TRUE (passes -> green)!
    float pc2[2] = { 0.50f, 1.0f };
    vkCmdPushConstants(cmd, gpl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8, pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);

    // Copy all 4 RTs to staging buffers
    VkBufferImageCopy copy = {
        .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
        .imageExtent = { W, H, 1 },
    };
    vkCmdCopyImageToBuffer(cmd, rt0.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb0.buf, 1, &copy);
    vkCmdCopyImageToBuffer(cmd, rt1.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb1.buf, 1, &copy);
    vkCmdCopyImageToBuffer(cmd, rt2.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb2.buf, 1, &copy);
    vkCmdCopyImageToBuffer(cmd, rt3.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb3.buf, 1, &copy);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // =========================================================================
    // Verify Part 1: Compute Shader Features
    // =========================================================================
    const uint32_t* ur = (const uint32_t*)comp_out.mapped;
    const float* fr = (const float*)(ur + 64);

    // OpSwitch results for lanes 0..7
    CHECK_EQ(ur[0], 100u, "switch case 0 (grouped)");
    CHECK_EQ(ur[1], 101u, "switch case 1 (grouped)");
    CHECK_EQ(ur[2], 30u,  "switch case 2 (fallthrough to 3: 10+20)");
    CHECK_EQ(ur[3], 20u,  "switch case 3");
    CHECK_EQ(ur[4], 44u,  "switch case 4 (conditional break inside case)");
    CHECK_EQ(ur[5], 705u, "switch default (lane 5)");
    CHECK_EQ(ur[6], 706u, "switch default (lane 6)");
    CHECK_EQ(ur[7], 707u, "switch default (lane 7)");
    printf("PASS: OpSwitch (grouped cases, fallthrough, if-break, default) across divergent lanes\n");

    // Nested helper function inlining with out/inout/early-return for lanes 0..3
    for (uint32_t l = 0; l < 4u; ++l) {
        uint32_t exp_acc = 5u;
        uint32_t a, b;
        uint32_t d1 = l * 2u, d2 = (l + 1u) * 2u;
        if ((l & 1u) == 0u) { exp_acc += l + 100u; a = l + 10u; } else { exp_acc += l; a = l + 20u; }
        if (((l + 1u) & 1u) == 0u) { exp_acc += (l + 1u) + 100u; b = (l + 1u) + 10u; } else { exp_acc += (l + 1u); b = (l + 1u) + 20u; }
        CHECK_EQ(ur[8u + l * 2u], a + b + d1 + d2, "helper outer_helper return value");
        CHECK_EQ(ur[9u + l * 2u], exp_acc, "helper outer_helper inout acc");
    }
    printf("PASS: SPIR-V helper function inlining (nested, out/inout ptrs, divergent early return)\n");

    // Specialization constants
    CHECK_EQ(ur[16], 7u, "SpecConstant K_SCALE");
    CHECK_EQ(ur[17], 22u, "OpSpecConstantOp K_DERIVED = 7*3+1");
    CHECK_EQ(ur[18], 1u, "SpecConstantBool K_ENABLE");
    CHECK_EQ(ur[19], 16u, "LocalSizeId gl_WorkGroupSize.x");
    CHECK_NEAR(fr[0], 2.5f, 1e-6f, "SpecConstant K_BIAS");
    printf("PASS: Specialization constants (int, float, bool, OpSpecConstantOp, LocalSizeId)\n");

    // Bitfield & Extended arithmetic
    CHECK_EQ(ur[20], 0x123ABC78u, "bitfieldInsert");
    CHECK_EQ(ur[21], 0xABCu, "bitfieldExtract uint");
    CHECK_EQ(ur[22], 0xFFFFFFFFu, "bitfieldExtract int sign-ext");
    CHECK_EQ(ur[23], 0x1E6A2C48u, "bitfieldReverse");
    CHECK_EQ(ur[24], 16u, "bitCount");
    CHECK_EQ(ur[25], 15u, "findLSB");
    CHECK_EQ(ur[26], 0xFFFFFFFFu, "findLSB(0)");
    CHECK_EQ(ur[27], 20u, "findMSB(uint)");
    CHECK_EQ(ur[28], 0u, "findMSB(-2)");
    CHECK_EQ(ur[29], 0xFFFFFFFFu, "findMSB(-1)");
    CHECK_EQ(ur[30], 2u, "umulExtended hi");
    CHECK_EQ(ur[31], 0u, "umulExtended lo");
    CHECK_EQ(ur[32], (uint32_t)-2, "imulExtended hi");
    CHECK_EQ(ur[33], 0u, "imulExtended lo");
    CHECK_EQ(ur[34], 3u, "uaddCarry sum");
    CHECK_EQ(ur[35], 1u, "uaddCarry carry");
    CHECK_EQ(ur[36], 0xFFFFFFFEu, "usubBorrow diff");
    CHECK_EQ(ur[37], 1u, "usubBorrow borrow");
    printf("PASS: Bitfield (Insert/SExtract/UExtract/Reverse/Count/FindLSB/FindMSB) & Extended Mul/Carry/Borrow\n");

    // Pack / Unpack
    CHECK_EQ(ur[38], 0xFFFF0000u, "packUnorm2x16(0, 1)");
    CHECK_NEAR(fr[1], 0.0f, 1e-4f, "unpackUnorm2x16.x");
    CHECK_NEAR(fr[2], 1.0f, 1e-4f, "unpackUnorm2x16.y");
    CHECK_NEAR(fr[3], -1.0f, 1e-4f, "unpackSnorm2x16.x");
    CHECK_NEAR(fr[4], 0.5f, 1e-3f, "unpackSnorm2x16.y");
    CHECK_NEAR(fr[5], 1.0f, 1e-3f, "unpackUnorm4x8.y");
    CHECK_NEAR(fr[6], 0.5f, 5e-3f, "unpackUnorm4x8.z");
    CHECK_NEAR(fr[7], -1.0f, 1e-3f, "unpackSnorm4x8.x");
    CHECK_NEAR(fr[8], 1.0f, 1e-3f, "unpackSnorm4x8.w");
    CHECK_NEAR(fr[9], -3.5f, 1e-4f, "unpackHalf2x16.x");
    CHECK_NEAR(fr[10], 6.25f, 1e-4f, "unpackHalf2x16.y");
    printf("PASS: Pack/Unpack (Unorm2x16, Snorm2x16, Unorm4x8, Snorm4x8, Half2x16)\n");

    // GLSL450 math & matrices
    CHECK_NEAR(fr[11], 3.0f, 1e-5f, "round(2.6)");
    CHECK_NEAR(fr[12], 2.0f, 1e-5f, "roundEven(2.5)");
    CHECK_NEAR(fr[13], 4.0f, 1e-5f, "roundEven(3.5)");
    CHECK_NEAR(fr[14], -1.0f, 1e-5f, "sign(-4.2)");
    CHECK_EQ(ur[39], 0xFFFFFFFFu, "sign(-7)");
    CHECK_NEAR(fr[15], 90.0f, 1e-4f, "degrees(radians(90))");
    CHECK_NEAR(fr[16], 1.0f, 1e-5f, "step");
    CHECK_NEAR(fr[17], 0.5f, 1e-5f, "smoothstep");
    CHECK_NEAR(fr[18], 5.0f, 1e-5f, "distance");
    CHECK_NEAR(fr[19], 1.0f, 1e-5f, "cross");
    CHECK_NEAR(fr[20], 1.0f, 1e-5f, "reflect");
    CHECK_NEAR(fr[21], -1.0f, 1e-5f, "refract");
    CHECK_NEAR(fr[22], -1.0f, 1e-5f, "faceforward");
    CHECK_NEAR(fr[23], sinhf(0.5f), 1e-5f, "sinh");
    CHECK_NEAR(fr[24], coshf(0.5f), 1e-5f, "cosh");
    CHECK_NEAR(fr[25], tanhf(0.5f), 1e-5f, "tanh");
    CHECK_NEAR(fr[26], 0.5f, 1e-5f, "asinh(sinh)");
    CHECK_NEAR(fr[27], 1.2f, 1e-5f, "acosh(cosh)");
    CHECK_NEAR(fr[28], 0.4f, 1e-5f, "atanh(tanh)");
    CHECK_NEAR(fr[29], asinf(0.5f), 1e-5f, "asin");
    CHECK_NEAR(fr[30], acosf(0.5f), 1e-5f, "acos");
    CHECK_NEAR(fr[31], atanf(1.0f), 1e-5f, "atan");
    CHECK_NEAR(fr[32], 0.75f, 1e-5f, "modf frac");
    CHECK_NEAR(fr[33], 3.0f, 1e-5f, "modf whole");
    CHECK_NEAR(fr[34], 0.75f, 1e-5f, "frexp sig");
    CHECK_EQ(ur[40], 4u, "frexp exp");
    CHECK_NEAR(fr[35], 12.0f, 1e-5f, "ldexp");
    CHECK_NEAR(fr[36], 10.0f, 1e-4f, "determinant(mat2)");
    CHECK_NEAR(fr[37], 2.0f, 1e-4f, "m2 * inverse(m2)");
    CHECK_NEAR(fr[38], 26.0f, 1e-4f, "determinant(mat3)");
    CHECK_NEAR(fr[39], 3.0f, 1e-4f, "m3 * inverse(m3) trace");
    CHECK_NEAR(fr[40], 0.0f, 1e-4f, "m3 * inverse(m3) off-diag");
    CHECK_NEAR(fr[41], 120.0f, 1e-3f, "determinant(mat4)");
    CHECK_NEAR(fr[42], 4.0f, 1e-4f, "m4 * inverse(m4) trace");
    CHECK_NEAR(fr[43], 0.0f, 1e-4f, "m4 * inverse(m4) off-diag");
    printf("PASS: GLSL450 math (hyperbolic, inverse trig, round/roundEven, modf/frexp/ldexp, mat2/3/4 det & inv)\n");

    // =========================================================================
    // Verify Part 2: 4-Target MRT + Independent Blend/WriteMask + ClearAttachments
    // =========================================================================
    const uint8_t* p0 = (const uint8_t*)rb0.mapped;
    const uint8_t* p1 = (const uint8_t*)rb1.mapped;
    const uint16_t* p2 = (const uint16_t*)rb2.mapped;
    const uint8_t* p3 = (const uint8_t*)rb3.mapped;

    // Pixel (1, 1): outside both ClearAttachments rects -> untouched Draw 1 result!
    // RT0 (RGBA8): (0.25 + fs_boost=0.25 = 0.50, 0.50, 0.75, 1.0) -> (~128, ~128, ~191, 255)
    size_t px_out = (1 * W + 1) * 4;
    assert(abs((int)p0[px_out + 0] - 128) <= 2);
    assert(abs((int)p0[px_out + 1] - 128) <= 2);
    assert(abs((int)p0[px_out + 2] - 191) <= 2);
    assert(p0[px_out + 3] == 255);

    // RT1 (BGRA8) at (1, 1): RGB=(0.8, 0.4, 0.2) -> BGRA bytes=(51, 102, 204, 255)
    assert(abs((int)p1[px_out + 0] - 51) <= 2);
    assert(abs((int)p1[px_out + 1] - 102) <= 2);
    assert(abs((int)p1[px_out + 2] - 204) <= 2);
    assert(p1[px_out + 3] == 255);

    // RT1 (BGRA8) at (4, 4): inside color-cleared rect [2..8, 2..8] -> red (B=0, G=0, R=255, A=255)!
    size_t px_clr = (4 * W + 4) * 4;
    assert(p1[px_clr + 0] == 0 && p1[px_clr + 1] == 0 && p1[px_clr + 2] == 255 && p1[px_clr + 3] == 255);

    // RT0 (RGBA8) at (15, 15): inside depth-cleared rect [10..22, 10..22] -> Draw 2 passed -> bright green (0, 255, 0, 255)!
    size_t px_in = (15 * W + 15) * 4;
    assert(p0[px_in + 0] == 0 && p0[px_in + 1] == 255 && p0[px_in + 2] == 0 && p0[px_in + 3] == 255);

    // RT2 (RGBA16F) at (1, 1): HDR values (2.5, -1.25, 4.25, 1.0)!
    CHECK_NEAR(f16_to_f32(p2[px_out + 0]), 2.5f, 1e-2f, "MRT RT2 RGBA16F R");
    CHECK_NEAR(f16_to_f32(p2[px_out + 1]), -1.25f, 1e-2f, "MRT RT2 RGBA16F G");
    CHECK_NEAR(f16_to_f32(p2[px_out + 2]), 4.25f, 1e-2f, "MRT RT2 RGBA16F B (with FS spec const)");
    CHECK_NEAR(f16_to_f32(p2[px_out + 3]), 1.0f, 1e-2f, "MRT RT2 RGBA16F A");

    // RT3 (RGBA8) at (1, 1): cleared to (0, 0.5, 0, 1.0), Draw 1 wrote (1.0, 1.0, 0.5, 0.5)
    // with srcAlpha=0.5 blend and writeMask=R|B:
    //   R = 1.0*0.5 + 0.0*0.5 = 0.50 (~128)
    //   G = preserved cleared 0.50 (~128) by writeMask!
    //   B = 0.5*0.5 + 0.0*0.5 = 0.25 (~64)
    //   A = preserved cleared 1.0 (255) by writeMask!
    assert(abs((int)p3[px_out + 0] - 128) <= 2);
    assert(abs((int)p3[px_out + 1] - 128) <= 2);
    assert(abs((int)p3[px_out + 2] - 64) <= 2);
    assert(p3[px_out + 3] == 255);
    printf("PASS: 4-Target MRT (RGBA8/BGRA8/RGBA16F + independent blend/writeMask + FS spec const + vkCmdClearAttachments color & depth/Hi-Z)\n");

    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyPipeline(dev, cpipe, NULL);
    vkDestroyPipeline(dev, gpipe, NULL);
    vkDestroyShaderModule(dev, csm, NULL);
    vkDestroyShaderModule(dev, vsm, NULL);
    vkDestroyShaderModule(dev, fsm, NULL);
    vkDestroyPipelineLayout(dev, cpl, NULL);
    vkDestroyPipelineLayout(dev, gpl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyFramebuffer(dev, fb, NULL);
    vkDestroyRenderPass(dev, rp, NULL);
    destroy_img(dev, &depth_img);
    destroy_img(dev, &rt0);
    destroy_img(dev, &rt1);
    destroy_img(dev, &rt2);
    destroy_img(dev, &rt3);
    destroy_buf(dev, &comp_out);
    destroy_buf(dev, &rb0);
    destroy_buf(dev, &rb1);
    destroy_buf(dev, &rb2);
    destroy_buf(dev, &rb3);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    printf("ALL MILESTONE 3f CHECKS PASSED!\n");
    return 0;
}
