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

// End-to-end Milestone 3c Vulkan 1.3 Descriptors, Textures, Refcounted Specialized
// Sampler Cache, Storage Images, Dynamic Offsets, OpArrayLength & SSBO Atomics smoke test.
//
// Linked against the real Khronos Vulkan Loader (libvulkan.so.1) with
// VK_DRIVER_FILES=./vrooom_icd.json and VK_LOADER_DEBUG=warn,error.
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
    VkDevice dev, uint32_t w, uint32_t h, uint32_t mips, VkFormat fmt,
    VkImageUsageFlags usage) {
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
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = mips,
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

typedef struct {
    float uv_scale;
    float mix_sep;
} QuadPC;

int main(int argc, char** argv) {
    const char* comp_path = argc > 1 ? argv[1] : "/tmp/vrooom_tex_storage.comp.spv";
    const char* vert_path = argc > 2 ? argv[2] : "/tmp/vrooom_tex_quad.vert.spv";
    const char* frag_path = argc > 3 ? argv[3] : "/tmp/vrooom_tex_quad.frag.spv";

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_texture_ssbo_smoke",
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

    // Check format features advertise LINEAR filtering and STORAGE_IMAGE
    VkFormatProperties fprops = {0};
    vkGetPhysicalDeviceFormatProperties(pd, VK_FORMAT_R8G8B8A8_UNORM, &fprops);
    assert((fprops.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0);
    assert((fprops.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0);
    assert((fprops.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0);
    assert((fprops.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0);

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

    // ------------------------------------------------------------------------
    // 1. Create Images (64x64 7-mip RGBA8 src, 64x64 RGBA8 storage dst,
    //    16x16 BGRA8 hot-swap texture, 64x64 render target + copy target)
    // ------------------------------------------------------------------------
    const uint32_t TEX_W = 64, TEX_H = 64, MIPS = 7;
    ImageAlloc tex_mip = create_image_2d(
        dev, TEX_W, TEX_H, MIPS, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    ImageAlloc tex_storage_dst = create_image_2d(
        dev, TEX_W, TEX_H, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ImageAlloc tex_bgra_green = create_image_2d(
        dev, 16, 16, 1, VK_FORMAT_B8G8R8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    ImageAlloc render_target = create_image_2d(
        dev, TEX_W, TEX_H, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ImageAlloc copy_target = create_image_2d(
        dev, TEX_W, TEX_H, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    // Staging upload buffer: 64x64 2x2-block Red/Blue checkerboard
    BufAlloc upload_buf = create_buf(dev, TEX_W * TEX_H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    uint8_t* up = (uint8_t*)upload_buf.mapped;
    for (uint32_t y = 0; y < TEX_H; ++y) {
        for (uint32_t x = 0; x < TEX_W; ++x) {
            uint32_t idx = (y * TEX_W + x) * 4;
            int checker = ((x / 2) + (y / 2)) & 1;
            if (checker == 0) {
                up[idx + 0] = 255;
                up[idx + 1] = 0;
                up[idx + 2] = 0;
                up[idx + 3] = 255;
            } else {
                up[idx + 0] = 0;
                up[idx + 1] = 0;
                up[idx + 2] = 255;
                up[idx + 3] = 255;
            }
        }
    }

    // Readback buffer (large enough for 64x64 RGBA8 + mip6)
    BufAlloc readback_buf = create_buf(dev, TEX_W * TEX_H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Dynamic UBO buffer (512 bytes: slot 0 at offset 0, slot 1 at offset 256)
    BufAlloc dyn_ubo = create_buf(
        dev, 512, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    memset(dyn_ubo.mapped, 0, 512);

    // SSBO buffer: 4 header u32s + 100 array u32s = 416 bytes
    BufAlloc ssbo = create_buf(dev, 416, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    memset(ssbo.mapped, 0, 416);

    // ------------------------------------------------------------------------
    // 2. Create Samplers (trilinear REPEAT vs nearest CLAMP vs nearest REPEAT)
    // ------------------------------------------------------------------------
    VkSamplerCreateInfo sci_trilin = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = 10.0f,
    };
    VkSampler samp_trilin = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci_trilin, NULL, &samp_trilin));

    VkSamplerCreateInfo sci_nearest_clamp = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    VkSampler samp_nearest_clamp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci_nearest_clamp, NULL, &samp_nearest_clamp));

    VkSamplerCreateInfo sci_nearest_repeat = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    VkSampler samp_nearest_repeat = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci_nearest_repeat, NULL, &samp_nearest_repeat));

    // ------------------------------------------------------------------------
    // 3. Descriptor Set Layouts, Pool, Sets & Pipelines
    // ------------------------------------------------------------------------
    VkDescriptorSetLayoutBinding comp_bindings[4] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo comp_dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = comp_bindings,
    };
    VkDescriptorSetLayout comp_dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &comp_dsl_ci, NULL, &comp_dsl));

    VkDescriptorSetLayoutBinding gfx_bindings[3] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
    };
    VkDescriptorSetLayoutCreateInfo gfx_dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = gfx_bindings,
    };
    VkDescriptorSetLayout gfx_dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &gfx_dsl_ci, NULL, &gfx_dsl));

    VkDescriptorPoolSize pool_sizes[5] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4},
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 8,
        .poolSizeCount = 5,
        .pPoolSizes = pool_sizes,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetLayout alloc_layouts[3] = {comp_dsl, gfx_dsl, gfx_dsl};
    VkDescriptorSet dsets[3] = {0};
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 3,
        .pSetLayouts = alloc_layouts,
    };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));
    VkDescriptorSet comp_set = dsets[0];
    VkDescriptorSet gfx_set_a = dsets[1];
    VkDescriptorSet gfx_set_b = dsets[2];

    // Update compute descriptor set
    VkDescriptorImageInfo ii_src = {.imageView = tex_mip.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ii_dst = {.imageView = tex_storage_dst.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bi_ubo = {.buffer = dyn_ubo.buf, .offset = 0, .range = VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_ssbo = {.buffer = ssbo.buf, .offset = 0, .range = VK_WHOLE_SIZE};

    // Update gfx_set_a (mipmapped RGBA8 + separate SAMPLED_IMAGE/SAMPLER)
    VkDescriptorImageInfo ii_main_a = {
        .sampler = samp_trilin,
        .imageView = tex_mip.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_sep_img = {
        .imageView = tex_storage_dst.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_sep_samp = {
        .sampler = samp_nearest_clamp,
    };

    VkWriteDescriptorSet writes[7] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = comp_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii_src},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = comp_set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii_dst},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = comp_set, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi_ubo},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = comp_set, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ssbo},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = gfx_set_a, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_main_a},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = gfx_set_a, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &ii_sep_img},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = gfx_set_a, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &ii_sep_samp},
    };
    vkUpdateDescriptorSets(dev, 7, writes, 0, NULL);

    // Copy bindings 1 & 2 from gfx_set_a -> gfx_set_b via pDescriptorCopies, and bind BGRA8 green to binding 0!
    VkDescriptorImageInfo ii_main_b = {
        .sampler = samp_nearest_repeat,
        .imageView = tex_bgra_green.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet write_b = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = gfx_set_b,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &ii_main_b,
    };
    VkCopyDescriptorSet copies[2] = {
        {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = gfx_set_a, .srcBinding = 1, .dstSet = gfx_set_b, .dstBinding = 1, .descriptorCount = 1},
        {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = gfx_set_a, .srcBinding = 2, .dstSet = gfx_set_b, .dstBinding = 2, .descriptorCount = 1},
    };
    vkUpdateDescriptorSets(dev, 1, &write_b, 2, copies);

    // Pipelines
    size_t comp_sz = 0, vert_sz = 0, frag_sz = 0;
    uint32_t* comp_words = read_spv(comp_path, &comp_sz);
    uint32_t* vert_words = read_spv(vert_path, &vert_sz);
    uint32_t* frag_words = read_spv(frag_path, &frag_sz);

    VkShaderModule sm_comp = VK_NULL_HANDLE, sm_vert = VK_NULL_HANDLE, sm_frag = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = comp_sz; smci.pCode = comp_words;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm_comp));
    smci.codeSize = vert_sz; smci.pCode = vert_words;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm_vert));
    smci.codeSize = frag_sz; smci.pCode = frag_words;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm_frag));

    VkPipelineLayoutCreateInfo comp_pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &comp_dsl,
    };
    VkPipelineLayout comp_pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &comp_pl_ci, NULL, &comp_pl));

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(QuadPC),
    };
    VkPipelineLayoutCreateInfo gfx_pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &gfx_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    };
    VkPipelineLayout gfx_pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &gfx_pl_ci, NULL, &gfx_pl));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm_comp,
            .pName = "main",
        },
        .layout = comp_pl,
    };
    VkPipeline comp_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &comp_pipe));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_vert, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_frag, .pName = "main"},
    };
    VkPipelineVertexInputStateCreateInfo vis = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ias = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp = {0.0f, 0.0f, (float)TEX_W, (float)TEX_H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {TEX_W, TEX_H}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f};
    VkPipelineColorBlendAttachmentState cb_att = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cbs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cb_att};
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_fmt,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &prci,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vis,
        .pInputAssemblyState = &ias,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pColorBlendState = &cbs,
        .layout = gfx_pl,
    };
    VkPipeline gfx_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gfx_pipe));

    // ------------------------------------------------------------------------
    // 4. Record & Submit Phase A:
    //    - vkCmdCopyBufferToImage -> mip 0
    //    - vkCmdBlitImage loop -> mip 1..6
    //    - vkCmdUpdateBuffer -> dynamic UBO slot 0 (1.0) & slot 1 (0.5)
    //    - vkCmdClearColorImage -> BGRA8 green texture (0.0, 1.0, 0.25, 1.0)
    //    - Compute dispatch with dynamicOffset = 256 (storage image + atomics + OpArrayLength)
    //    - Graphics Draw 1 with gfx_set_a (trilinear mipmapped + separate sampler)
    // ------------------------------------------------------------------------
    VkCommandPoolCreateInfo cp_ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cpool));

    VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    // Upload mip 0
    VkBufferImageCopy up_reg = {
        .bufferOffset = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .imageExtent = {TEX_W, TEX_H, 1},
    };
    vkCmdCopyBufferToImage(cmd, upload_buf.buf, tex_mip.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &up_reg);

    // Generate mips 1..6 via vkCmdBlitImage(LINEAR)
    int32_t mw = TEX_W, mh = TEX_H;
    for (uint32_t m = 1; m < MIPS; ++m) {
        int32_t nw = mw > 1 ? mw / 2 : 1;
        int32_t nh = mh > 1 ? mh / 2 : 1;
        VkImageBlit blit = {
            .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = m - 1, .baseArrayLayer = 0, .layerCount = 1},
            .srcOffsets = {{0, 0, 0}, {mw, mh, 1}},
            .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = m, .baseArrayLayer = 0, .layerCount = 1},
            .dstOffsets = {{0, 0, 0}, {nw, nh, 1}},
        };
        vkCmdBlitImage(cmd, tex_mip.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tex_mip.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        mw = nw;
        mh = nh;
    }

    // Update dynamic UBO via vkCmdUpdateBuffer (slot 0 = 1.0f, slot 1 @ 256 = 0.5f)
    float ubo_slot0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float ubo_slot1[4] = {0.5f, 0.0f, 0.0f, 0.0f};
    vkCmdUpdateBuffer(cmd, dyn_ubo.buf, 0, sizeof(ubo_slot0), ubo_slot0);
    vkCmdUpdateBuffer(cmd, dyn_ubo.buf, 256, sizeof(ubo_slot1), ubo_slot1);

    // Clear BGRA8 texture via vkCmdClearColorImage to (0.0, 1.0, 0.25, 1.0)
    VkClearColorValue green_clr = {.float32 = {0.0f, 1.0f, 0.25f, 1.0f}};
    VkImageSubresourceRange all_range = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 0, .levelCount = VK_REMAINING_MIP_LEVELS, .baseArrayLayer = 0, .layerCount = VK_REMAINING_ARRAY_LAYERS};
    vkCmdClearColorImage(cmd, tex_bgra_green.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &green_clr, 1, &all_range);

    // Compute pass: STORAGE_IMAGE + dynamic UBO offset 256 + OpArrayLength + SSBO atomics
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
    uint32_t dyn_off = 256;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pl, 0, 1, &comp_set, 1, &dyn_off);
    vkCmdDispatch(cmd, TEX_W / 8, TEX_H / 8, 1);

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 0, NULL);

    // Graphics Draw 1: Trilinear mipmapped sampler + separate SAMPLED_IMAGE/SAMPLER
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = render_target.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}},
    };
    VkRenderingInfo rinfo = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {TEX_W, TEX_H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
    };
    vkCmdBeginRendering(cmd, &rinfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pl, 0, 1, &gfx_set_a, 0, NULL);
    QuadPC pc1 = {.uv_scale = 8.0f, .mix_sep = 0.5f};
    vkCmdPushConstants(cmd, gfx_pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Read back rendered Draw 1 target (offset 0) and mip 6 of tex_mip (Wait: read mip 6 first in a separate submit or end of buffer!)
    VkBufferImageCopy rb_draw1 = {
        .bufferOffset = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .imageExtent = {TEX_W, TEX_H, 1},
    };
    vkCmdCopyImageToBuffer(cmd, render_target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buf, 1, &rb_draw1);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // Verify Compute SSBO results (OpArrayLength + atomicAdd + atomicMax)
    uint32_t* s = (uint32_t*)ssbo.mapped;
    uint32_t expected_sum = (TEX_W * TEX_H) * (TEX_W * TEX_H + 1) / 2; // 8,390,656
    assert(s[0] == expected_sum);
    assert(s[1] == TEX_W * TEX_H - 1);
    assert(s[2] == 100);
    for (uint32_t i = 0; i < 100; ++i) {
        assert(s[4 + i] == i * 7u + 3u);
    }
    printf("PASS compute: sum=%u max_id=%u OpArrayLength=%u\n", s[0], s[1], s[2]);

    // Verify Draw 1 pixels:
    // uMain @ uv_scale=8.0 -> mip 3 = purple (0.5, 0.0, 0.5, 1.0)
    // uSepTex = uDst @ gain=0.5 -> either (0, 0.5, 0, 1) or (0, 0, 0.5, 1)
    // mix(..., 0.5) -> either (0.25, 0.25, 0.25, 1.0) or (0.25, 0.0, 0.5, 1.0)!
    uint8_t* rb = (uint8_t*)readback_buf.mapped;
    for (uint32_t i = 0; i < TEX_W * TEX_H; ++i) {
        uint8_t r = rb[i * 4 + 0];
        uint8_t g = rb[i * 4 + 1];
        uint8_t b = rb[i * 4 + 2];
        uint8_t a = rb[i * 4 + 3];
        assert(abs((int)r - 64) <= 3);
        int ok_even = (abs((int)g - 64) <= 3 && abs((int)b - 64) <= 3);
        int ok_odd = (g <= 3 && abs((int)b - 128) <= 3);
        assert(ok_even || ok_odd);
        assert(a == 255);
    }
    printf("PASS draw 1 (trilinear mipmap + separate SAMPLED_IMAGE/SAMPLER): center=(%u,%u,%u,%u)\n",
           rb[(32 * TEX_W + 32) * 4 + 0], rb[(32 * TEX_W + 32) * 4 + 1],
           rb[(32 * TEX_W + 32) * 4 + 2], rb[(32 * TEX_W + 32) * 4 + 3]);

    // ------------------------------------------------------------------------
    // 5. Phase B: Hot-swap descriptor set to BGRA8 + NEAREST + REPEAT on the
    //    EXACT SAME VkPipeline (ZERO shader recompile!) + vkCmdCopyImage + read mip 6!
    // ------------------------------------------------------------------------
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    vkCmdBeginRendering(cmd, &rinfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pl, 0, 1, &gfx_set_b, 0, NULL);
    QuadPC pc2 = {.uv_scale = 2.0f, .mix_sep = 0.0f};
    vkCmdPushConstants(cmd, gfx_pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc2), &pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Copy rendered image via vkCmdCopyImage -> copy_target, then copy_target -> readback_buf
    VkImageCopy icopy = {
        .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .extent = {TEX_W, TEX_H, 1},
    };
    vkCmdCopyImage(cmd, render_target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &icopy);
    vkCmdCopyImageToBuffer(cmd, copy_target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buf, 1, &rb_draw1);

    // Also read mip 6 (1x1) of tex_mip into upload_buf[0..4] to verify full mip chain!
    VkBufferImageCopy rb_mip6 = {
        .bufferOffset = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = MIPS - 1, .baseArrayLayer = 0, .layerCount = 1},
        .imageExtent = {1, 1, 1},
    };
    vkCmdCopyImageToBuffer(cmd, tex_mip.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_buf.buf, 1, &rb_mip6);

    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // Verify Draw 2 pixels: exact (0, 255, 64, 255) from BGRA8 cleared to (0.0, 1.0, 0.25, 1.0)!
    for (uint32_t i = 0; i < TEX_W * TEX_H; ++i) {
        assert(rb[i * 4 + 0] == 0);
        assert(rb[i * 4 + 1] == 255);
        assert(abs((int)rb[i * 4 + 2] - 64) <= 1);
        assert(rb[i * 4 + 3] == 255);
    }
    printf("PASS draw 2 (hot-swapped BGRA8 + NEAREST + REPEAT on SAME pipeline + vkCmdCopyImage): (%u,%u,%u,%u)\n",
           rb[0], rb[1], rb[2], rb[3]);

    // Verify mip 6 (1x1) averaged Red/Blue checkerboard to purple (127..128, 0, 127..128, 255)!
    assert(abs((int)up[0] - 128) <= 2);
    assert(up[1] == 0);
    assert(abs((int)up[2] - 128) <= 2);
    assert(up[3] == 255);
    printf("PASS mip 6 (1x1 blit chain): (%u,%u,%u,%u)\n", up[0], up[1], up[2], up[3]);

    // Clean teardown (also tests refcounted SamplerHelperCache cleanup on pipeline destroy!)
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyPipeline(dev, gfx_pipe, NULL);
    vkDestroyPipeline(dev, comp_pipe, NULL);
    vkDestroyPipelineLayout(dev, gfx_pl, NULL);
    vkDestroyPipelineLayout(dev, comp_pl, NULL);
    vkDestroyShaderModule(dev, sm_comp, NULL);
    vkDestroyShaderModule(dev, sm_vert, NULL);
    vkDestroyShaderModule(dev, sm_frag, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyDescriptorSetLayout(dev, gfx_dsl, NULL);
    vkDestroyDescriptorSetLayout(dev, comp_dsl, NULL);
    vkDestroySampler(dev, samp_trilin, NULL);
    vkDestroySampler(dev, samp_nearest_clamp, NULL);
    vkDestroySampler(dev, samp_nearest_repeat, NULL);
    destroy_buf(dev, &ssbo);
    destroy_buf(dev, &dyn_ubo);
    destroy_buf(dev, &readback_buf);
    destroy_buf(dev, &upload_buf);
    destroy_image_2d(dev, &copy_target);
    destroy_image_2d(dev, &render_target);
    destroy_image_2d(dev, &tex_bgra_green);
    destroy_image_2d(dev, &tex_storage_dst);
    destroy_image_2d(dev, &tex_mip);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(comp_words);
    free(vert_words);
    free(frag_words);

    printf("ALL TEXTURE / SAMPLER CACHE / STORAGE IMAGE / SSBO ATOMIC CHECKS PASSED!\n");
    return 0;
}
