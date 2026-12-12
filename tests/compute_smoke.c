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

// End-to-end Milestone 1 Vulkan Compute test linked against the real system
// Khronos Vulkan Loader (libvulkan.so.1) with VK_DRIVER_FILES=./vrooom_icd.json.
//
// Executes two real GLSL 450 compute shaders separated by vkCmdPipelineBarrier,
// followed by vkCmdCopyBuffer into a readback buffer, verifying 65,536 elements
// (60,000 active + 5,536 early-return lanes) against a CPU reference.
#include <assert.h>
#include <math.h>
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
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;
} BufAlloc;

static BufAlloc create_storage_buf(VkDevice dev, VkDeviceSize size) {
    BufAlloc b = {0};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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

static void destroy_storage_buf(VkDevice dev, BufAlloc* b) {
    vkUnmapMemory(dev, b->mem);
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <pass1.spv> <pass2.spv>\n", argv[0]);
        return 1;
    }
    const uint32_t TOTAL = 65536;
    const uint32_t ACTIVE = 60000;
    const VkDeviceSize BYTES = (VkDeviceSize)TOTAL * sizeof(float);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_compute_smoke",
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
    printf("[compute] Device: %s\n", props.deviceName);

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

    // Allocate 5 storage/staging buffers
    BufAlloc buf_a = create_storage_buf(dev, BYTES);
    BufAlloc buf_b = create_storage_buf(dev, BYTES);
    BufAlloc buf_mid = create_storage_buf(dev, BYTES);
    BufAlloc buf_out = create_storage_buf(dev, BYTES);
    BufAlloc buf_readback = create_storage_buf(dev, BYTES);

    float* pa = (float*)buf_a.mapped;
    float* pb = (float*)buf_b.mapped;
    float* pout = (float*)buf_out.mapped;
    for (uint32_t i = 0; i < TOTAL; ++i) {
        pa[i] = (float)(i % 1024) * 0.5f + 1.0f;
        pb[i] = (float)(i % 257) * 0.25f + 0.125f;
        pout[i] = -777.0f; // sentinel for untouched early-return lanes
    }

    // Load SPIR-V modules
    size_t spv1_sz = 0, spv2_sz = 0;
    uint32_t* spv1 = read_spv(argv[1], &spv1_sz);
    uint32_t* spv2 = read_spv(argv[2], &spv2_sz);

    VkShaderModuleCreateInfo smci1 = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv1_sz,
        .pCode = spv1,
    };
    VkShaderModuleCreateInfo smci2 = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv2_sz,
        .pCode = spv2,
    };
    VkShaderModule sm1 = VK_NULL_HANDLE, sm2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci1, NULL, &sm1));
    VK_CHECK(vkCreateShaderModule(dev, &smci2, NULL, &sm2));
    free(spv1);
    free(spv2);

    // Descriptor layouts, pipeline layout, compute pipelines
    VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl));

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 8,
    };
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &pl_ci, NULL, &pl));

    VkComputePipelineCreateInfo cp_cis[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm1,
                .pName = "main",
            },
            .layout = pl,
        },
        {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm2,
                .pName = "main",
            },
            .layout = pl,
        },
    };
    VkPipeline pipes[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 2, cp_cis, NULL, pipes));

    // Descriptor pool + 2 descriptor sets
    VkDescriptorPoolSize pool_sz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
    VkDescriptorPoolCreateInfo dp_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_sz,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dp_ci, NULL, &dpool));

    VkDescriptorSetLayout set_layouts[2] = {dsl, dsl};
    VkDescriptorSetAllocateInfo ds_ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 2,
        .pSetLayouts = set_layouts,
    };
    VkDescriptorSet dsets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VK_CHECK(vkAllocateDescriptorSets(dev, &ds_ai, dsets));

    VkDescriptorBufferInfo bi_a = {buf_a.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_b = {buf_b.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_mid = {buf_mid.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_out = {buf_out.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[5] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dsets[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_a, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dsets[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_b, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dsets[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_mid, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dsets[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_mid, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dsets[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_out, NULL},
    };
    vkUpdateDescriptorSets(dev, 5, writes, 0, NULL);

    // Command pool + command buffer recording
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    struct { float f; uint32_t count; } pc1 = {2.5f, ACTIVE}, pc2 = {3.25f, ACTIVE};

    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    // Pass 1: 1024 workgroups * 64 threads = 65536 invocations
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[0]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[0], 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(cb, TOTAL / 64, 1, 1);

    // Barrier between Pass 1 and Pass 2
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);

    // Pass 2: reads mid[], writes out_buf[]
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[1]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[1], 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
    vkCmdDispatch(cb, TOTAL / 64, 1, 1);

    // Transfer copy out_buf -> readback
    VkBufferCopy region = {0, 0, BYTES};
    vkCmdCopyBuffer(cb, buf_out.buf, buf_readback.buf, 1, &region);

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
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ULL));

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;

    // Verify all 65,536 elements against exact CPU reference
    const float* got = (const float*)buf_readback.mapped;
    uint32_t errors = 0;
    for (uint32_t i = 0; i < TOTAL; ++i) {
        if (i < ACTIVE) {
            float acc = pa[i] * pc1.f;
            acc = ((i & 1u) == 0u) ? (acc + pb[i]) : (acc - pb[i]);
            for (uint32_t k = 0; k < (i & 3u); ++k) {
                acc = fmaf(acc, 1.01f, 0.5f);
            }
            float mid = sqrtf(fabsf(acc));
            float expected = mid + sinf(mid * 0.01f) + pc2.f;
            if (expected < 0.0f) expected = 0.0f;
            if (expected > 100000.0f) expected = 100000.0f;
            if (fabsf(got[i] - expected) > 1e-3f) {
                if (errors < 5) {
                    fprintf(stderr, "MISMATCH at idx=%u: got=%f expected=%f\n", i, got[i], expected);
                }
                errors++;
            }
        } else {
            if (got[i] != -777.0f) {
                if (errors < 5) {
                    fprintf(stderr, "SENTINEL CLOBBERED at idx=%u: got=%f\n", i, got[i]);
                }
                errors++;
            }
        }
    }
    assert(errors == 0);
    printf("[compute] PASS! Verified %u active + %u early-return elements (2 compute passes + barrier + copy) in %.2f ms\n",
           ACTIVE, TOTAL - ACTIVE, ms);

    vkDestroyFence(dev, fence, NULL);
    vkFreeCommandBuffers(dev, cpool, 1, &cb);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyPipeline(dev, pipes[0], NULL);
    vkDestroyPipeline(dev, pipes[1], NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm1, NULL);
    vkDestroyShaderModule(dev, sm2, NULL);
    destroy_storage_buf(dev, &buf_a);
    destroy_storage_buf(dev, &buf_b);
    destroy_storage_buf(dev, &buf_mid);
    destroy_storage_buf(dev, &buf_out);
    destroy_storage_buf(dev, &buf_readback);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
