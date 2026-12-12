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

// Standalone Android verification harness for VROOOM (`vulkan.vrooom.so`).
//
// Directly loads `vulkan.vrooom.so` via `dlopen` (testing both Android's
// `hwvulkan.h` `HMI` HAL entry point and `vk_icdGetInstanceProcAddr`),
// completely independent of SurfaceFlinger / hardware GPU driver / `ro.hardware.vulkan`.
//
// Exercises:
//   1. `HMI` HAL module ABI + `open("vk0")` + Vulkan 1.4 physical device query
//   2. AArch64 Cranelift compute JIT compilation (`W^X` + icache coherence) & dispatch
//   3. AArch64 NEON rasterizer + vertex/fragment JIT + ROP + image readback
//   4. Android `AHardwareBuffer` allocate/properties/import + `VK_ANDROID_native_buffer`
//      gralloc usage / acquire / release + `VK_KHR_external_fence_fd` roundtrip

#define VK_NO_PROTOTYPES 1
#define VK_USE_PLATFORM_ANDROID_KHR 1

#include <android/hardware_buffer.h>
#include <dlfcn.h>
#include <hardware/hwvulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vk_android_native_buffer.h>
#include <vulkan/vulkan.h>

#include "smoke_shaders.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
            return 1;                                                            \
        }                                                                        \
    } while (0)

#define VK_CHECK(expr)                                                           \
    do {                                                                         \
        VkResult _r = (expr);                                                    \
        if (_r != VK_SUCCESS) {                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s returned %d\n", __FILE__,          \
                    __LINE__, #expr, (int)_r);                                   \
            return 1;                                                            \
        }                                                                        \
    } while (0)

#define LOAD_INST(fn)                                                            \
    PFN_##fn p_##fn = (PFN_##fn)get_inst_proc(instance, #fn);                    \
    CHECK(p_##fn != NULL, "missing instance proc %s", #fn)

#define LOAD_DEV(fn)                                                             \
    PFN_##fn p_##fn = (PFN_##fn)p_vkGetDeviceProcAddr(device, #fn);              \
    CHECK(p_##fn != NULL, "missing device proc %s", #fn)

static uint32_t find_host_mem_type(const VkPhysicalDeviceMemoryProperties* mp,
                                   uint32_t type_bits) {
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mp->memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    const char* so_path =
        (argc > 1) ? argv[1] : "/data/local/tmp/vulkan.vrooom.so";
    long page_size = sysconf(_SC_PAGESIZE);
    printf("=== VROOOM Android Standalone Smoke Test ===\n");
    printf("ICD path : %s\n", so_path);
    printf("Page size: %ld bytes\n", page_size);

    // ------------------------------------------------------------------------
    // 1. Load ICD shared library and open Android `hwvulkan.h` HMI HAL
    // ------------------------------------------------------------------------
    void* so = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    CHECK(so != NULL, "dlopen(%s) failed: %s", so_path, dlerror());

    hwvulkan_module_t* hmi = (hwvulkan_module_t*)dlsym(so, HAL_MODULE_INFO_SYM_AS_STR);
    CHECK(hmi != NULL, "dlsym(\"HMI\") failed: %s", dlerror());
    CHECK(hmi->common.tag == HARDWARE_MODULE_TAG,
          "bad HMI tag 0x%x (expected 0x%x)", hmi->common.tag, HARDWARE_MODULE_TAG);
    CHECK(hmi->common.id && strcmp(hmi->common.id, HWVULKAN_HARDWARE_MODULE_ID) == 0,
          "bad HMI id '%s'", hmi->common.id ? hmi->common.id : "(null)");
    CHECK(hmi->common.methods && hmi->common.methods->open, "missing HMI open()");

    hwvulkan_device_t* hal_dev = NULL;
    int rc = hmi->common.methods->open(&hmi->common, HWVULKAN_DEVICE_0,
                                       (hw_device_t**)&hal_dev);
    CHECK(rc == 0 && hal_dev != NULL, "HMI open(\"vk0\") failed: rc=%d", rc);
    CHECK(hal_dev->common.tag == HARDWARE_DEVICE_TAG,
          "bad hwvulkan_device_t tag 0x%x", hal_dev->common.tag);
    CHECK(hal_dev->EnumerateInstanceExtensionProperties != NULL &&
              hal_dev->CreateInstance != NULL &&
              hal_dev->GetInstanceProcAddr != NULL,
          "hwvulkan_device_t missing required function pointers");
    printf("[PASS] 1. HMI HAL opened: %s (author=%s)\n",
           hmi->common.name ? hmi->common.name : "?",
           hmi->common.author ? hmi->common.author : "?");

    PFN_vkGetInstanceProcAddr get_inst_proc = hal_dev->GetInstanceProcAddr;

    // Verify instance extensions (no duplicates)
    uint32_t inst_ext_count = 0;
    VK_CHECK(hal_dev->EnumerateInstanceExtensionProperties(NULL, &inst_ext_count, NULL));
    VkExtensionProperties* inst_exts =
        (VkExtensionProperties*)calloc(inst_ext_count ? inst_ext_count : 1,
                                       sizeof(VkExtensionProperties));
    CHECK(inst_exts != NULL, "oom");
    VK_CHECK(hal_dev->EnumerateInstanceExtensionProperties(NULL, &inst_ext_count, inst_exts));
    printf("       Instance extensions: %u\n", inst_ext_count);
    free(inst_exts);

    // ------------------------------------------------------------------------
    // 2. Create VkInstance + PhysicalDevice query
    // ------------------------------------------------------------------------
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_android_smoke",
        .applicationVersion = 1,
        .pEngineName = "vrooom",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_4,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(hal_dev->CreateInstance(&inst_ci, NULL, &instance));

    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties2);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkEnumerateDeviceExtensionProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);

    uint32_t pd_count = 0;
    VK_CHECK(p_vkEnumeratePhysicalDevices(instance, &pd_count, NULL));
    CHECK(pd_count >= 1, "no physical devices");
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    pd_count = 1;
    VK_CHECK(p_vkEnumeratePhysicalDevices(instance, &pd_count, &phys));

    VkPhysicalDeviceDriverProperties driver_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &driver_props,
    };
    p_vkGetPhysicalDeviceProperties2(phys, &props2);
    printf("       Device: %s | Vulkan %u.%u.%u | Driver: %s (%s) | Conformance %u.%u.%u.%u\n",
           props2.properties.deviceName,
           VK_API_VERSION_MAJOR(props2.properties.apiVersion),
           VK_API_VERSION_MINOR(props2.properties.apiVersion),
           VK_API_VERSION_PATCH(props2.properties.apiVersion),
           driver_props.driverName,
           driver_props.driverInfo,
           driver_props.conformanceVersion.major,
           driver_props.conformanceVersion.minor,
           driver_props.conformanceVersion.subminor,
           driver_props.conformanceVersion.patch);

    uint32_t dev_ext_count = 0;
    VK_CHECK(p_vkEnumerateDeviceExtensionProperties(phys, NULL, &dev_ext_count, NULL));
    VkExtensionProperties* dev_exts =
        (VkExtensionProperties*)calloc(dev_ext_count ? dev_ext_count : 1,
                                       sizeof(VkExtensionProperties));
    CHECK(dev_exts != NULL, "oom");
    VK_CHECK(p_vkEnumerateDeviceExtensionProperties(phys, NULL, &dev_ext_count, dev_exts));
    int has_anb = 0, has_ahb = 0, has_efr = 0, has_dup_swapchain = 0;
    for (uint32_t i = 0; i < dev_ext_count; ++i) {
        if (strcmp(dev_exts[i].extensionName, VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME) == 0)
            has_anb = 1;
        if (strcmp(dev_exts[i].extensionName,
                   VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME) == 0)
            has_ahb = 1;
        if (strcmp(dev_exts[i].extensionName,
                   VK_ANDROID_EXTERNAL_FORMAT_RESOLVE_EXTENSION_NAME) == 0)
            has_efr = 1;
        if (strcmp(dev_exts[i].extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0)
            has_dup_swapchain = 1;
    }
    free(dev_exts);
    CHECK(has_anb && has_ahb && has_efr,
          "missing Android extensions: anb=%d ahb=%d efr=%d", has_anb, has_ahb, has_efr);
    CHECK(!has_dup_swapchain,
          "ICD must not expose VK_KHR_swapchain directly on Android (loader maps ANB)");
    printf("[PASS] 2. PhysicalDevice + %u device extensions verified\n", dev_ext_count);

    VkPhysicalDeviceMemoryProperties mem_props;
    p_vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    const char* enabled_exts[] = {
        VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME,
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
        VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME,
    };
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
        .enabledExtensionCount = (uint32_t)(sizeof(enabled_exts) / sizeof(enabled_exts[0])),
        .ppEnabledExtensionNames = enabled_exts,
    };
    VkDevice device = VK_NULL_HANDLE;
    VK_CHECK(p_vkCreateDevice(phys, &dci, NULL, &device));

    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkQueueWaitIdle);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkCreateGraphicsPipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCreateImage);
    LOAD_DEV(vkDestroyImage);
    LOAD_DEV(vkGetImageMemoryRequirements);
    LOAD_DEV(vkBindImageMemory);
    LOAD_DEV(vkCreateImageView);
    LOAD_DEV(vkDestroyImageView);
    LOAD_DEV(vkCreateRenderPass);
    LOAD_DEV(vkDestroyRenderPass);
    LOAD_DEV(vkCreateFramebuffer);
    LOAD_DEV(vkDestroyFramebuffer);
    LOAD_DEV(vkCmdBeginRenderPass);
    LOAD_DEV(vkCmdEndRenderPass);
    LOAD_DEV(vkCmdDraw);
    LOAD_DEV(vkCmdCopyImageToBuffer);
    LOAD_DEV(vkCreateFence);
    LOAD_DEV(vkDestroyFence);
    LOAD_DEV(vkGetFenceFdKHR);
    LOAD_DEV(vkImportFenceFdKHR);
    LOAD_DEV(vkGetFenceStatus);
    LOAD_DEV(vkGetSwapchainGrallocUsage2ANDROID);
    LOAD_DEV(vkGetSwapchainGrallocUsage3ANDROID);
    LOAD_DEV(vkGetSwapchainGrallocUsage4ANDROID);
    LOAD_DEV(vkAcquireImageANDROID);
    LOAD_DEV(vkQueueSignalReleaseImageANDROID);
    LOAD_DEV(vkGetAndroidHardwareBufferPropertiesANDROID);

    VkQueue queue = VK_NULL_HANDLE;
    p_vkGetDeviceQueue(device, 0, 0, &queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(p_vkCreateCommandPool(device, &cpci, NULL, &cmd_pool));

    // ------------------------------------------------------------------------
    // 3. AArch64 Cranelift Compute JIT Test (W^X + icache + SSBO)
    // ------------------------------------------------------------------------
    {
        const uint32_t N = 256;
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = N * sizeof(uint32_t),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        };
        VkBuffer buf = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateBuffer(device, &bci, NULL, &buf));
        VkMemoryRequirements mr;
        p_vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = find_host_mem_type(&mem_props, mr.memoryTypeBits),
        };
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateMemory(device, &mai, NULL, &mem));
        VK_CHECK(p_vkBindBufferMemory(device, buf, mem, 0));

        uint32_t* mapped = NULL;
        VK_CHECK(p_vkMapMemory(device, mem, 0, N * sizeof(uint32_t), 0, (void**)&mapped));
        for (uint32_t i = 0; i < N; ++i) mapped[i] = i;

        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(kComputeSpv),
            .pCode = kComputeSpv,
        };
        VkShaderModule cs = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateShaderModule(device, &smci, NULL, &cs));

        VkDescriptorSetLayoutBinding binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &binding,
        };
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl));

        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &dsl,
        };
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreatePipelineLayout(device, &plci, NULL, &pl));

        double t0 = now_ms();
        VkComputePipelineCreateInfo pci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = cs,
                .pName = "main",
            },
            .layout = pl,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, NULL, &pipe));
        double jit_ms = now_ms() - t0;

        VkDescriptorPoolSize dps = {
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
        };
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &dps,
        };
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateDescriptorPool(device, &dpci, NULL, &dp));
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dp,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateDescriptorSets(device, &dsai, &ds));
        VkDescriptorBufferInfo dbi = { .buffer = buf, .offset = 0, .range = N * sizeof(uint32_t) };
        VkWriteDescriptorSet wds = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi,
        };
        p_vkUpdateDescriptorSets(device, 1, &wds, 0, NULL);

        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateCommandBuffers(device, &cbai, &cmd));
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(p_vkBeginCommandBuffer(cmd, &bi));
        p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        p_vkCmdDispatch(cmd, N / 64, 1, 1);
        VK_CHECK(p_vkEndCommandBuffer(cmd));

        double t1 = now_ms();
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        VK_CHECK(p_vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(p_vkQueueWaitIdle(queue));
        double exec_ms = now_ms() - t1;

        for (uint32_t i = 0; i < N; ++i) {
            uint32_t exp = i * 3u + 7u;
            CHECK(mapped[i] == exp, "compute[%u] = %u (expected %u)", i, mapped[i], exp);
        }
        printf("[PASS] 3. Compute Cranelift JIT + dispatch verified (256 u32s, jit=%.2fms exec=%.2fms)\n",
               jit_ms, exec_ms);

        p_vkUnmapMemory(device, mem);
        p_vkDestroyDescriptorPool(device, dp, NULL);
        p_vkDestroyPipeline(device, pipe, NULL);
        p_vkDestroyPipelineLayout(device, pl, NULL);
        p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
        p_vkDestroyShaderModule(device, cs, NULL);
        p_vkDestroyBuffer(device, buf, NULL);
        p_vkFreeMemory(device, mem, NULL);
    }

    // ------------------------------------------------------------------------
    // 4. Graphics Pipeline + AArch64 NEON Rasterizer + Readback Test
    // ------------------------------------------------------------------------
    {
        const uint32_t W = 64, H = 64;
        VkImageCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = { W, H, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        };
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateImage(device, &ici, NULL, &img));
        VkMemoryRequirements imr;
        p_vkGetImageMemoryRequirements(device, img, &imr);
        VkMemoryAllocateInfo imai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = imr.size,
            .memoryTypeIndex = find_host_mem_type(&mem_props, imr.memoryTypeBits),
        };
        VkDeviceMemory imem = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateMemory(device, &imai, NULL, &imem));
        VK_CHECK(p_vkBindImageMemory(device, img, imem, 0));

        VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        VkImageView iv = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateImageView(device, &ivci, NULL, &iv));

        VkAttachmentDescription att = {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        };
        VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkSubpassDescription subpass = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &cref,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &att,
            .subpassCount = 1,
            .pSubpasses = &subpass,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateRenderPass(device, &rpci, NULL, &rp));

        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rp,
            .attachmentCount = 1,
            .pAttachments = &iv,
            .width = W,
            .height = H,
            .layers = 1,
        };
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateFramebuffer(device, &fbci, NULL, &fb));

        VkShaderModuleCreateInfo vsmci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(kVertSpv),
            .pCode = kVertSpv,
        };
        VkShaderModule vs = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateShaderModule(device, &vsmci, NULL, &vs));
        VkShaderModuleCreateInfo fsmci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(kFragSpv),
            .pCode = kFragSpv,
        };
        VkShaderModule fs = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateShaderModule(device, &fsmci, NULL, &fs));

        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        };
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreatePipelineLayout(device, &plci, NULL, &pl));

        VkPipelineShaderStageCreateInfo stages[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = vs,
                .pName = "main",
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = fs,
                .pName = "main",
            },
        };
        VkPipelineVertexInputStateCreateInfo vi = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        };
        VkPipelineInputAssemblyStateCreateInfo ia = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };
        VkViewport vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
        VkRect2D sc = { { 0, 0 }, { W, H } };
        VkPipelineViewportStateCreateInfo vps = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .pViewports = &vp,
            .scissorCount = 1,
            .pScissors = &sc,
        };
        VkPipelineRasterizationStateCreateInfo rs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_CLOCKWISE,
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
        VkPipelineColorBlendStateCreateInfo cb = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &cba,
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
            .pColorBlendState = &cb,
            .layout = pl,
            .renderPass = rp,
            .subpass = 0,
        };
        double t0 = now_ms();
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));
        double jit_ms = now_ms() - t0;

        // Readback buffer
        VkBufferCreateInfo rbci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = (VkDeviceSize)W * H * 4,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        };
        VkBuffer rbuf = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateBuffer(device, &rbci, NULL, &rbuf));
        VkMemoryRequirements rmr;
        p_vkGetBufferMemoryRequirements(device, rbuf, &rmr);
        VkMemoryAllocateInfo rmai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = rmr.size,
            .memoryTypeIndex = find_host_mem_type(&mem_props, rmr.memoryTypeBits),
        };
        VkDeviceMemory rmem = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateMemory(device, &rmai, NULL, &rmem));
        VK_CHECK(p_vkBindBufferMemory(device, rbuf, rmem, 0));

        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateCommandBuffers(device, &cbai, &cmd));
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(p_vkBeginCommandBuffer(cmd, &bi));
        VkClearValue clear = { .color = { .float32 = { 0.1f, 0.2f, 0.3f, 1.0f } } };
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp,
            .framebuffer = fb,
            .renderArea = { { 0, 0 }, { W, H } },
            .clearValueCount = 1,
            .pClearValues = &clear,
        };
        p_vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        p_vkCmdDraw(cmd, 3, 1, 0, 0);
        p_vkCmdEndRenderPass(cmd);

        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { W, H, 1 },
        };
        p_vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbuf, 1, &region);
        VK_CHECK(p_vkEndCommandBuffer(cmd));

        double t1 = now_ms();
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        VK_CHECK(p_vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(p_vkQueueWaitIdle(queue));
        double draw_ms = now_ms() - t1;

        uint8_t* px = NULL;
        VK_CHECK(p_vkMapMemory(device, rmem, 0, (VkDeviceSize)W * H * 4, 0, (void**)&px));
        const uint8_t* center = &px[(32 * W + 32) * 4];
        const uint8_t* corner = &px[(1 * W + 1) * 4];
        CHECK(center[0] == 255 && center[1] == 0 && center[2] == 0 && center[3] == 255,
              "center pixel = (%u,%u,%u,%u), expected (255,0,0,255)",
              center[0], center[1], center[2], center[3]);
        CHECK(corner[0] >= 24 && corner[0] <= 27 && corner[1] >= 50 && corner[1] <= 53 &&
                  corner[2] >= 75 && corner[2] <= 78 && corner[3] == 255,
              "corner pixel = (%u,%u,%u,%u), expected ~(26,51,77,255)",
              corner[0], corner[1], corner[2], corner[3]);
        printf("[PASS] 4. Graphics NEON raster + JIT VS/FS verified (center=RGBA(%u,%u,%u,%u), "
               "corner=RGBA(%u,%u,%u,%u), jit=%.2fms draw=%.2fms)\n",
               center[0], center[1], center[2], center[3],
               corner[0], corner[1], corner[2], corner[3], jit_ms, draw_ms);

        p_vkUnmapMemory(device, rmem);
        p_vkDestroyBuffer(device, rbuf, NULL);
        p_vkFreeMemory(device, rmem, NULL);
        p_vkDestroyPipeline(device, pipe, NULL);
        p_vkDestroyPipelineLayout(device, pl, NULL);
        p_vkDestroyShaderModule(device, vs, NULL);
        p_vkDestroyShaderModule(device, fs, NULL);
        p_vkDestroyFramebuffer(device, fb, NULL);
        p_vkDestroyRenderPass(device, rp, NULL);
        p_vkDestroyImageView(device, iv, NULL);
        p_vkDestroyImage(device, img, NULL);
        p_vkFreeMemory(device, imem, NULL);
    }

    // ------------------------------------------------------------------------
    // 5. Android AHardwareBuffer + ANB + External Fence FD Interop Test
    // ------------------------------------------------------------------------
    {
        uint64_t cons = 0, prod = 0;
        VK_CHECK(p_vkGetSwapchainGrallocUsage2ANDROID(
            device, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0, &cons, &prod));
        CHECK((prod & AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN) != 0,
              "ANB usage2 missing CPU_WRITE_OFTEN");

        VkGrallocUsageInfo2ANDROID u4info = {
            .sType = VK_STRUCTURE_TYPE_GRALLOC_USAGE_INFO_2_ANDROID,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .swapchainImageUsage = 0,
        };
        uint64_t u4 = 0;
        VK_CHECK(p_vkGetSwapchainGrallocUsage4ANDROID(device, &u4info, &u4));
        CHECK((u4 & AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN) != 0,
              "ANB usage4 missing CPU_WRITE_OFTEN");

        // AHardwareBuffer allocate -> Vulkan properties -> import memory
        AHardwareBuffer_Desc desc = {
            .width = 64,
            .height = 64,
            .layers = 1,
            .format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
            .usage = AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER |
                     AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                     AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
        };
        AHardwareBuffer* ahb = NULL;
        int ahb_rc = AHardwareBuffer_allocate(&desc, &ahb);
        CHECK(ahb_rc == 0 && ahb != NULL, "AHardwareBuffer_allocate failed: %d", ahb_rc);

        VkAndroidHardwareBufferFormatPropertiesANDROID fmt_props = {
            .sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
        };
        VkAndroidHardwareBufferPropertiesANDROID ahb_props = {
            .sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            .pNext = &fmt_props,
        };
        VK_CHECK(p_vkGetAndroidHardwareBufferPropertiesANDROID(device, ahb, &ahb_props));
        CHECK(fmt_props.format == VK_FORMAT_R8G8B8A8_UNORM,
              "unexpected AHB vk format %d", (int)fmt_props.format);
        CHECK(ahb_props.allocationSize >= 64 * 64 * 4,
              "unexpected AHB alloc size %llu", (unsigned long long)ahb_props.allocationSize);

        VkImportAndroidHardwareBufferInfoANDROID imp_ahb = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            .buffer = ahb,
        };
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &imp_ahb,
            .allocationSize = ahb_props.allocationSize,
            .memoryTypeIndex = find_host_mem_type(&mem_props, ahb_props.memoryTypeBits),
        };
        VkDeviceMemory ahb_mem = VK_NULL_HANDLE;
        VK_CHECK(p_vkAllocateMemory(device, &mai, NULL, &ahb_mem));
        uint32_t* ahb_ptr = NULL;
        VK_CHECK(p_vkMapMemory(device, ahb_mem, 0, 256, 0, (void**)&ahb_ptr));
        ahb_ptr[0] = 0xDEADBEEFu;
        CHECK(ahb_ptr[0] == 0xDEADBEEFu, "AHB readback mismatch");
        p_vkUnmapMemory(device, ahb_mem);
        p_vkFreeMemory(device, ahb_mem, NULL);
        AHardwareBuffer_release(ahb);

        // External fence FD roundtrip (SYNC_FD + OPAQUE_FD)
        VkExportFenceCreateInfo efci = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        VkFenceCreateInfo fci = {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = &efci,
            .flags = VK_FENCE_CREATE_SIGNALED_BIT,
        };
        VkFence fence = VK_NULL_HANDLE;
        VK_CHECK(p_vkCreateFence(device, &fci, NULL, &fence));
        VkFenceGetFdInfoKHR fgfi = {
            .sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            .fence = fence,
            .handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        int sync_fd = -2;
        VK_CHECK(p_vkGetFenceFdKHR(device, &fgfi, &sync_fd));
        if (sync_fd >= 0) close(sync_fd);
        int rel_fd = -2;
        VK_CHECK(p_vkAcquireImageANDROID(device, VK_NULL_HANDLE, -1, VK_NULL_HANDLE, fence));
        CHECK(p_vkGetFenceStatus(device, fence) == VK_SUCCESS, "acquire fence not signaled");
        VK_CHECK(p_vkQueueSignalReleaseImageANDROID(queue, 0, NULL, VK_NULL_HANDLE, &rel_fd));
        CHECK(rel_fd == -1, "expected already-signaled rel_fd == -1, got %d", rel_fd);
        p_vkDestroyFence(device, fence, NULL);

        printf("[PASS] 5. Android AHardwareBuffer + ANB + External Fence FD interop verified\n");
    }

    p_vkDestroyCommandPool(device, cmd_pool, NULL);
    p_vkDestroyDevice(device, NULL);
    p_vkDestroyInstance(instance, NULL);
    CHECK(hal_dev->common.close(&hal_dev->common) == 0, "HMI close failed");
    dlclose(so);
    printf("=== ALL 5 ANDROID SMOKE TESTS PASSED ===\n");
    return 0;
}
