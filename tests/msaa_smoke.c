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

// End-to-end 4x MSAA + VK_EXT_sample_locations + sampleRateShading + alphaToCoverage/alphaToOne +
// pSampleMask + sampler2DMS texelFetch/textureSamples smoke test.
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

typedef struct {
    float rect[4];
    float color[4];
} PushData;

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

static VkShaderModule make_sm(VkDevice dev, const char* path) {
    size_t bytes = 0;
    uint32_t* words = read_spv(path, &bytes);
    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode = words,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &ci, NULL, &sm);
    free(words);
    assert(r == VK_SUCCESS);
    return sm;
}

static uint32_t find_mem_type(
    VkPhysicalDevice pd, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return 0;
}

static void create_image_2d(
    VkPhysicalDevice pd, VkDevice dev, uint32_t w, uint32_t h,
    VkSampleCountFlagBits samples, VkImageUsageFlags usage,
    VkImage* out_img, VkDeviceMemory* out_mem, VkImageView* out_view) {
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    assert(vkCreateImage(dev, &ici, NULL, out_img) == VK_SUCCESS);
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, *out_img, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    assert(vkAllocateMemory(dev, &mai, NULL, out_mem) == VK_SUCCESS);
    assert(vkBindImageMemory(dev, *out_img, *out_mem, 0) == VK_SUCCESS);
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    assert(vkCreateImageView(dev, &vci, NULL, out_view) == VK_SUCCESS);
}

static void check_rgba(
    const uint8_t* buf, uint32_t w, uint32_t x, uint32_t y,
    int er, int eg, int eb, int ea, int tol, const char* label) {
    const uint8_t* p = buf + ((size_t)y * w + x) * 4;
    if (abs((int)p[0] - er) > tol || abs((int)p[1] - eg) > tol ||
        abs((int)p[2] - eb) > tol || abs((int)p[3] - ea) > tol) {
        fprintf(stderr,
                "FAIL [%s] at (%u,%u): got (%u,%u,%u,%u) expected (%d,%d,%d,%d) +/- %d\n",
                label, x, y, p[0], p[1], p[2], p[3], er, eg, eb, ea, tol);
        exit(1);
    }
}

static void readback_image(
    VkDevice dev, VkQueue queue, VkCommandBuffer cb,
    VkImage img, VkBuffer staging, uint32_t w, uint32_t h) {
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkResetCommandBuffer(cb, 0) == VK_SUCCESS);
    assert(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
    VkBufferImageCopy reg = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {w, h, 1},
    };
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, &reg);
    assert(vkEndCommandBuffer(cb) == VK_SUCCESS);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(vkQueueWaitIdle(queue) == VK_SUCCESS);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <quad.vert.spv> <solid.frag.spv> <sr.frag.spv> <fetch.frag.spv>\n", argv[0]);
        return 1;
    }
    const uint32_t W = 64, H = 64;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_msaa_smoke",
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

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    assert((props.limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0);
    assert((props.limits.sampledImageColorSampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0);

    VkPhysicalDeviceFeatures feats = {0};
    vkGetPhysicalDeviceFeatures(pd, &feats);
    assert(feats.sampleRateShading == VK_TRUE);
    assert(feats.alphaToOne == VK_TRUE);

    // Check VK_EXT_sample_locations availability
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, NULL);
    VkExtensionProperties* exts = (VkExtensionProperties*)calloc(ext_cnt, sizeof(*exts));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, exts);
    int has_sample_locs = 0;
    for (uint32_t i = 0; i < ext_cnt; ++i) {
        if (strcmp(exts[i].extensionName, VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME) == 0) {
            has_sample_locs = 1;
        }
    }
    free(exts);
    if (strstr(props.deviceName, "VROOOM") != NULL) {
        assert(has_sample_locs == 1);
        assert(props.limits.subPixelPrecisionBits >= 8);
    }

    if (has_sample_locs) {
        VkPhysicalDeviceSampleLocationsPropertiesEXT sl_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT,
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sl_props,
        };
        vkGetPhysicalDeviceProperties2(pd, &p2);
        assert((sl_props.sampleLocationSampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0);
        assert(sl_props.maxSampleLocationGridSize.width >= 1);
        assert(sl_props.maxSampleLocationGridSize.height >= 1);

        PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT pfn_ms_props =
            (PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT)vkGetInstanceProcAddr(
                inst, "vkGetPhysicalDeviceMultisamplePropertiesEXT");
        assert(pfn_ms_props != NULL);
        VkMultisamplePropertiesEXT mp4 = {.sType = VK_STRUCTURE_TYPE_MULTISAMPLE_PROPERTIES_EXT};
        pfn_ms_props(pd, VK_SAMPLE_COUNT_4_BIT, &mp4);
        assert(mp4.maxSampleLocationGridSize.width >= 1);
    }

    const char* enabled_exts[1] = {VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME};
    VkPhysicalDeviceFeatures enable_feats = {0};
    enable_feats.sampleRateShading = VK_TRUE;
    enable_feats.alphaToOne = VK_TRUE;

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
        .enabledExtensionCount = has_sample_locs ? 1 : 0,
        .ppEnabledExtensionNames = has_sample_locs ? enabled_exts : NULL,
        .pEnabledFeatures = &enable_feats,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    PFN_vkCmdSetSampleLocationsEXT pfn_set_sl = NULL;
    if (has_sample_locs) {
        pfn_set_sl = (PFN_vkCmdSetSampleLocationsEXT)vkGetDeviceProcAddr(
            dev, "vkCmdSetSampleLocationsEXT");
        assert(pfn_set_sl != NULL);
    }

    // Images: 4x MSAA color (sampled + attachment), 1x resolved color (transfer_src + attachment)
    VkImage ms_img, res_img;
    VkDeviceMemory ms_mem, res_mem;
    VkImageView ms_view, res_view;
    create_image_2d(pd, dev, W, H, VK_SAMPLE_COUNT_4_BIT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    &ms_img, &ms_mem, &ms_view);
    create_image_2d(pd, dev, W, H, VK_SAMPLE_COUNT_1_BIT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    &res_img, &res_mem, &res_view);

    // Staging readback buffer
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stg_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)W * H * 4,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &staging));
    VkMemoryRequirements smr;
    vkGetBufferMemoryRequirements(dev, staging, &smr);
    VkMemoryAllocateInfo smai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = smr.size,
        .memoryTypeIndex = find_mem_type(
            pd, smr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    VK_CHECK(vkAllocateMemory(dev, &smai, NULL, &stg_mem));
    VK_CHECK(vkBindBufferMemory(dev, staging, stg_mem, 0));
    uint8_t* pixels = NULL;
    VK_CHECK(vkMapMemory(dev, stg_mem, 0, VK_WHOLE_SIZE, 0, (void**)&pixels));

    // RenderPass 1: 4x MSAA (STORE_OP_DONT_CARE) -> 1x resolve (tests fast packed resolve!)
    VkAttachmentDescription rp1_atts[2] = {
        {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_4_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        },
    };
    VkAttachmentReference c_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference r_ref = {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp1 = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &c_ref,
        .pResolveAttachments = &r_ref,
    };
    VkRenderPassCreateInfo rp1_ci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = rp1_atts,
        .subpassCount = 1,
        .pSubpasses = &sp1,
    };
    VkRenderPass rp_resolve_discard = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rp1_ci, NULL, &rp_resolve_discard));

    // RenderPass 2: 4x MSAA (STORE_OP_STORE for sampler2DMS) -> 1x resolve
    rp1_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    rp1_atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkRenderPass rp_resolve_store = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rp1_ci, NULL, &rp_resolve_store));

    // RenderPass 3: 1x color target (for texelFetch(sampler2DMS) readout)
    VkAttachmentDescription rp3_att = {
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    };
    VkSubpassDescription sp3 = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &c_ref,
    };
    VkRenderPassCreateInfo rp3_ci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &rp3_att,
        .subpassCount = 1,
        .pSubpasses = &sp3,
    };
    VkRenderPass rp_1x = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rp3_ci, NULL, &rp_1x));

    VkImageView fb_views[2] = {ms_view, res_view};
    VkFramebufferCreateInfo fb_ci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp_resolve_discard,
        .attachmentCount = 2,
        .pAttachments = fb_views,
        .width = W,
        .height = H,
        .layers = 1,
    };
    VkFramebuffer fb_ms = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(dev, &fb_ci, NULL, &fb_ms));

    VkFramebufferCreateInfo fb1_ci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp_1x,
        .attachmentCount = 1,
        .pAttachments = &res_view,
        .width = W,
        .height = H,
        .layers = 1,
    };
    VkFramebuffer fb_1x = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(dev, &fb1_ci, NULL, &fb_1x));

    // Shaders & layouts
    VkShaderModule vs = make_sm(dev, argv[1]);
    VkShaderModule fs_solid = make_sm(dev, argv[2]);
    VkShaderModule fs_sr = make_sm(dev, argv[3]);
    VkShaderModule fs_fetch = make_sm(dev, argv[4]);

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushData),
    };
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl_basic = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &pl_ci, NULL, &pl_basic));

    // Descriptor set for sampler2DMS fetch
    VkDescriptorSetLayoutBinding dslb = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &dslb,
    };
    VkDescriptorSetLayout dsl_ms = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl_ms));

    VkPipelineLayoutCreateInfo pl_fetch_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl_ms,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl_fetch = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &pl_fetch_ci, NULL, &pl_fetch));

    VkSamplerCreateInfo samp_ci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &samp_ci, NULL, &sampler));

    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
    VkDescriptorPoolCreateInfo dp_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dp_ci, NULL, &dpool));
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl_ms,
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
    VkDescriptorImageInfo dii = {
        .sampler = sampler,
        .imageView = ms_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &dii,
    };
    vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

    // Common pipeline state
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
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
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba,
    };
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_solid, .pName = "main"},
    };
    VkPipelineMultisampleStateCreateInfo ms_std = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
    };
    VkGraphicsPipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vps, .pRasterizationState = &rs,
        .pMultisampleState = &ms_std, .pColorBlendState = &cbs,
        .layout = pl_basic, .renderPass = rp_resolve_discard,
    };

    // Pipeline 1: Standard 4x MSAA solid
    VkPipeline pipe_std = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe_std));

    // Pipeline 2: Dynamic VK_EXT_sample_locations 4x MSAA solid
    VkPipeline pipe_dyn_sl = VK_NULL_HANDLE;
    if (has_sample_locs) {
        VkPipelineSampleLocationsStateCreateInfoEXT sl_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT,
            .sampleLocationsEnable = VK_TRUE,
            .sampleLocationsInfo = {
                .sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT,
                .sampleLocationsPerPixel = VK_SAMPLE_COUNT_4_BIT,
                .sampleLocationGridSize = {1, 1},
            },
        };
        VkPipelineMultisampleStateCreateInfo ms_sl = ms_std;
        ms_sl.pNext = &sl_ci;
        VkDynamicState dyn_st = VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT;
        VkPipelineDynamicStateCreateInfo dyn_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 1,
            .pDynamicStates = &dyn_st,
        };
        VkGraphicsPipelineCreateInfo pci_sl = pci;
        pci_sl.pMultisampleState = &ms_sl;
        pci_sl.pDynamicState = &dyn_ci;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci_sl, NULL, &pipe_dyn_sl));
    }

    // Pipeline 3: Sample-rate shading (gl_SampleID + gl_SamplePosition)
    stages[1].module = fs_sr;
    VkPipelineMultisampleStateCreateInfo ms_sr = ms_std;
    ms_sr.sampleShadingEnable = VK_TRUE;
    ms_sr.minSampleShading = 1.0f;
    VkGraphicsPipelineCreateInfo pci_sr = pci;
    pci_sr.pMultisampleState = &ms_sr;
    pci_sr.renderPass = rp_resolve_store;
    VkPipeline pipe_sr = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci_sr, NULL, &pipe_sr));

    // Pipeline 4: alphaToCoverage + alphaToOne
    stages[1].module = fs_solid;
    VkPipelineMultisampleStateCreateInfo ms_a2c = ms_std;
    ms_a2c.alphaToCoverageEnable = VK_TRUE;
    ms_a2c.alphaToOneEnable = VK_TRUE;
    VkGraphicsPipelineCreateInfo pci_a2c = pci;
    pci_a2c.pMultisampleState = &ms_a2c;
    VkPipeline pipe_a2c = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci_a2c, NULL, &pipe_a2c));

    // Pipeline 5: pSampleMask = 0x5 (2 of 4 samples)
    VkSampleMask mask_05 = 0x5;
    VkPipelineMultisampleStateCreateInfo ms_mask = ms_std;
    ms_mask.pSampleMask = &mask_05;
    VkGraphicsPipelineCreateInfo pci_mask = pci;
    pci_mask.pMultisampleState = &ms_mask;
    VkPipeline pipe_mask = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci_mask, NULL, &pipe_mask));

    // Pipeline 6: 1x texelFetch(sampler2DMS) readout
    stages[1].module = fs_fetch;
    VkPipelineMultisampleStateCreateInfo ms_1x = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkGraphicsPipelineCreateInfo pci_fetch = pci;
    pci_fetch.pMultisampleState = &ms_1x;
    pci_fetch.layout = pl_fetch;
    pci_fetch.renderPass = rp_1x;
    VkPipeline pipe_fetch = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci_fetch, NULL, &pipe_fetch));

    // Command pool + buffer
    VkCommandPoolCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    VkClearValue clear_black = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}};
    VkClearValue clear_zero_a = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}};
    // Quad covering x in [16.5, 48.0), y in [16.0, 48.0) on a 64x64 viewport:
    // NDC x = (px / 32.0) - 1.0 -> 16.5 => -0.484375, 48.0 => +0.5
    PushData half_edge_white = {
        .rect = {(16.5f / 32.0f) - 1.0f, -0.5f, 0.5f, 0.5f},
        .color = {1.0f, 1.0f, 1.0f, 1.0f},
    };
    PushData fullscreen = {.rect = {-1.0f, -1.0f, 1.0f, 1.0f}, .color = {1.0f, 1.0f, 1.0f, 1.0f}};

    // === TEST 1: Standard 4x MSAA edge anti-aliasing + STORE_OP_DONT_CARE packed resolve ===
    {
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp_resolve_discard,
            .framebuffer = fb_ms,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 1,
            .pClearValues = &clear_black,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_std);
        vkCmdPushConstants(cb, pl_basic, pcr.stageFlags, 0, sizeof(PushData), &half_edge_white);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        readback_image(dev, queue, cb, res_img, staging, W, H);
        check_rgba(pixels, W, 4, 4, 0, 0, 0, 255, 1, "std_msaa_bg");
        check_rgba(pixels, W, 32, 32, 255, 255, 255, 255, 1, "std_msaa_interior");
        check_rgba(pixels, W, 16, 32, 128, 128, 128, 255, 2, "std_msaa_half_edge");
        printf("[PASS] Test 1: 4x MSAA edge AA + packed fast resolve\n");
    }

    // === TEST 2: Dynamic VK_EXT_sample_locations (3 of 4 samples at x > 0.5 => ~191) ===
    if (has_sample_locs) {
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp_resolve_discard,
            .framebuffer = fb_ms,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 1,
            .pClearValues = &clear_black,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_dyn_sl);
        VkSampleLocationEXT locs[4] = {
            {0.125f, 0.125f},
            {0.625f, 0.25f},
            {0.75f, 0.5f},
            {0.875f, 0.75f},
        };
        VkSampleLocationsInfoEXT sli = {
            .sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT,
            .sampleLocationsPerPixel = VK_SAMPLE_COUNT_4_BIT,
            .sampleLocationGridSize = {1, 1},
            .sampleLocationsCount = 4,
            .pSampleLocations = locs,
        };
        pfn_set_sl(cb, &sli);
        vkCmdPushConstants(cb, pl_basic, pcr.stageFlags, 0, sizeof(PushData), &half_edge_white);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        readback_image(dev, queue, cb, res_img, staging, W, H);
        check_rgba(pixels, W, 16, 32, 191, 191, 191, 255, 2, "custom_sample_locs_3of4");
        check_rgba(pixels, W, 32, 32, 255, 255, 255, 255, 1, "custom_sample_locs_interior");
        printf("[PASS] Test 2: Dynamic VK_EXT_sample_locations programmable 8-bit positions\n");
    }

    // === TEST 3: Sample-rate shading (gl_SampleID + gl_SamplePosition) + sampler2DMS fetch ===
    {
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp_resolve_store,
            .framebuffer = fb_ms,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 1,
            .pClearValues = &clear_black,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sr);
        vkCmdPushConstants(cb, pl_basic, pcr.stageFlags, 0, sizeof(PushData), &fullscreen);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        readback_image(dev, queue, cb, res_img, staging, W, H);
        // Average of sample IDs (0,1/3,2/3,1) = 0.5 -> 128; average of STANDARD_4X pos = (0.5, 0.5) -> (128, 128)
        check_rgba(pixels, W, 16, 16, 128, 128, 128, 255, 2, "sample_rate_resolved");

        // Now read each individual sample s=0..3 via texelFetch(sampler2DMS) + textureSamples!
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkRenderPassBeginInfo rpbi3 = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp_1x,
            .framebuffer = fb_1x,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 1,
            .pClearValues = &clear_black,
        };
        vkCmdBeginRenderPass(cb, &rpbi3, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_fetch);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_fetch, 0, 1, &dset, 0, NULL);
        vkCmdPushConstants(cb, pl_fetch, pcr.stageFlags, 0, sizeof(PushData), &fullscreen);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        readback_image(dev, queue, cb, res_img, staging, W, H);
        // Standard Vulkan 4x sample positions: (0.375,0.125), (0.875,0.375), (0.125,0.625), (0.625,0.875)
        const int exp_g[4] = {96, 223, 32, 159};
        const int exp_b[4] = {32, 96, 159, 223};
        for (int s = 0; s < 4; ++s) {
            check_rgba(pixels, W, (uint32_t)(s * 16 + 8), 16, s * 85, exp_g[s], exp_b[s], 255, 2,
                       "sampler2DMS_per_sample");
        }
        printf("[PASS] Test 3: sampleRateShading + gl_SampleID/gl_SamplePosition + texelFetch(sampler2DMS)\n");
    }

    // === TEST 4: alphaToCoverage + alphaToOne & pSampleMask ===
    {
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp_resolve_discard,
            .framebuffer = fb_ms,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 1,
            .pClearValues = &clear_zero_a,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        // Left half: alphaToCoverage + alphaToOne with (1, 0, 0, 0.5) => 2/4 samples with A=1.0 -> (128,0,0,128)
        PushData left_a2c = {.rect = {-1.0f, -1.0f, 0.0f, 1.0f}, .color = {1.0f, 0.0f, 0.0f, 0.5f}};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_a2c);
        vkCmdPushConstants(cb, pl_basic, pcr.stageFlags, 0, sizeof(PushData), &left_a2c);
        vkCmdDraw(cb, 6, 1, 0, 0);
        // Right half: pSampleMask = 0x5 with (0, 1, 0, 1) => 2/4 samples -> (0,128,0,128)
        PushData right_mask = {.rect = {0.0f, -1.0f, 1.0f, 1.0f}, .color = {0.0f, 1.0f, 0.0f, 1.0f}};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_mask);
        vkCmdPushConstants(cb, pl_basic, pcr.stageFlags, 0, sizeof(PushData), &right_mask);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        readback_image(dev, queue, cb, res_img, staging, W, H);
        check_rgba(pixels, W, 16, 32, 128, 0, 0, 128, 2, "alpha_to_coverage_and_one");
        check_rgba(pixels, W, 48, 32, 0, 128, 0, 128, 2, "sample_mask_0x5");
        printf("[PASS] Test 4: alphaToCoverage + alphaToOne + pSampleMask\n");
    }

    printf("ALL MSAA SMOKE TESTS PASSED!\n");
    return 0;
}
