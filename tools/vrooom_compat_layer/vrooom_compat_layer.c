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

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#define LAYER_EXPORT __attribute__((visibility("default")))
#else
#define LAYER_EXPORT
#endif

// Exact 41 device extensions supported by VROOOM (from vulkaninfo on vrooom_icd_release.json).
static const char* const kAllowedDeviceExtensions[] = {
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_host_query_reset",
    "VK_EXT_image_drm_format_modifier",
    "VK_EXT_provoking_vertex",
    "VK_EXT_scalar_block_layout",
    "VK_EXT_shader_demote_to_helper_invocation",
    "VK_KHR_16bit_storage",
    "VK_KHR_8bit_storage",
    "VK_KHR_bind_memory2",
    "VK_KHR_buffer_device_address",
    "VK_KHR_create_renderpass2",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_depth_stencil_resolve",
    "VK_KHR_draw_indirect_count",
    "VK_KHR_driver_properties",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
    "VK_KHR_format_feature_flags2",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_image_format_list",
    "VK_KHR_incremental_present",
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_maintenance4",
    "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_KHR_shader_atomic_int64",
    "VK_KHR_shader_draw_parameters",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_shader_float_controls",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_spirv_1_4",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_swapchain",
    "VK_KHR_synchronization2",
    "VK_KHR_uniform_buffer_standard_layout",
};
static const size_t kAllowedDeviceExtensionsCount =
    sizeof(kAllowedDeviceExtensions) / sizeof(kAllowedDeviceExtensions[0]);

static int is_allowed_device_ext(const char* name) {
    for (size_t i = 0; i < kAllowedDeviceExtensionsCount; ++i) {
        if (strcmp(name, kAllowedDeviceExtensions[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

typedef struct InstanceData {
    void* dispatch_key;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceFeatures2KHR GetPhysicalDeviceFeatures2KHR;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceProperties2KHR GetPhysicalDeviceProperties2KHR;
    PFN_vkGetPhysicalDeviceImageFormatProperties GetPhysicalDeviceImageFormatProperties;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 GetPhysicalDeviceImageFormatProperties2;
    PFN_vkGetPhysicalDeviceImageFormatProperties2KHR GetPhysicalDeviceImageFormatProperties2KHR;
    struct InstanceData* next;
} InstanceData;

typedef struct DeviceData {
    void* dispatch_key;
    VkDevice device;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    struct DeviceData* next;
} DeviceData;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static InstanceData* g_instances = NULL;
static DeviceData* g_devices = NULL;

static inline void* get_dispatch_key(const void* obj) {
    return *(void* const*)obj;
}

static InstanceData* find_instance(const void* obj) {
    void* key = get_dispatch_key(obj);
    pthread_mutex_lock(&g_lock);
    InstanceData* cur = g_instances;
    while (cur && cur->dispatch_key != key) cur = cur->next;
    pthread_mutex_unlock(&g_lock);
    return cur;
}

static DeviceData* find_device(const void* obj) {
    void* key = get_dispatch_key(obj);
    pthread_mutex_lock(&g_lock);
    DeviceData* cur = g_devices;
    while (cur && cur->dispatch_key != key) cur = cur->next;
    pthread_mutex_unlock(&g_lock);
    return cur;
}

static void clamp_features_10(VkPhysicalDeviceFeatures* f) {
    if (!f) return;
    // Only keep features VROOOM supports = true:
    f->geometryShader = VK_FALSE;
    f->tessellationShader = VK_FALSE;
    f->sampleRateShading = VK_FALSE;
    f->dualSrcBlend = VK_FALSE;
    f->depthBounds = VK_FALSE;
    f->alphaToOne = VK_FALSE;
    f->multiViewport = VK_FALSE;
    f->samplerAnisotropy = VK_FALSE;
    f->textureCompressionETC2 = VK_FALSE;
    f->textureCompressionASTC_LDR = VK_FALSE;
    f->textureCompressionBC = VK_FALSE;
    f->pipelineStatisticsQuery = VK_FALSE;
    f->shaderTessellationAndGeometryPointSize = VK_FALSE;
    f->shaderImageGatherExtended = VK_FALSE;
    f->shaderStorageImageMultisample = VK_FALSE;
    f->shaderUniformBufferArrayDynamicIndexing = VK_FALSE;
    f->shaderSampledImageArrayDynamicIndexing = VK_FALSE;
    f->shaderStorageBufferArrayDynamicIndexing = VK_FALSE;
    f->shaderStorageImageArrayDynamicIndexing = VK_FALSE;
    f->shaderFloat64 = VK_FALSE;
    f->shaderResourceResidency = VK_FALSE;
    f->shaderResourceMinLod = VK_FALSE;
    f->sparseBinding = VK_FALSE;
    f->sparseResidencyBuffer = VK_FALSE;
    f->sparseResidencyImage2D = VK_FALSE;
    f->sparseResidencyImage3D = VK_FALSE;
    f->sparseResidency2Samples = VK_FALSE;
    f->sparseResidency4Samples = VK_FALSE;
    f->sparseResidency8Samples = VK_FALSE;
    f->sparseResidency16Samples = VK_FALSE;
    f->sparseResidencyAliased = VK_FALSE;
    f->variableMultisampleRate = VK_FALSE;
    f->inheritedQueries = VK_FALSE;
}

static void clamp_features_pnext(void* pNext) {
    VkBaseOutStructure* s = (VkBaseOutStructure*)pNext;
    while (s) {
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
                VkPhysicalDeviceVulkan11Features* f = (VkPhysicalDeviceVulkan11Features*)s;
                f->storageInputOutput16 = VK_FALSE;
                f->multiview = VK_FALSE;
                f->multiviewGeometryShader = VK_FALSE;
                f->multiviewTessellationShader = VK_FALSE;
                f->variablePointersStorageBuffer = VK_FALSE;
                f->variablePointers = VK_FALSE;
                f->protectedMemory = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
                VkPhysicalDeviceVulkan12Features* f = (VkPhysicalDeviceVulkan12Features*)s;
                f->descriptorIndexing = VK_FALSE;
                f->shaderInputAttachmentArrayDynamicIndexing = VK_FALSE;
                f->shaderUniformTexelBufferArrayDynamicIndexing = VK_FALSE;
                f->shaderStorageTexelBufferArrayDynamicIndexing = VK_FALSE;
                f->shaderUniformBufferArrayNonUniformIndexing = VK_FALSE;
                f->shaderSampledImageArrayNonUniformIndexing = VK_FALSE;
                f->shaderStorageBufferArrayNonUniformIndexing = VK_FALSE;
                f->shaderStorageImageArrayNonUniformIndexing = VK_FALSE;
                f->shaderInputAttachmentArrayNonUniformIndexing = VK_FALSE;
                f->shaderUniformTexelBufferArrayNonUniformIndexing = VK_FALSE;
                f->shaderStorageTexelBufferArrayNonUniformIndexing = VK_FALSE;
                f->descriptorBindingUniformBufferUpdateAfterBind = VK_FALSE;
                f->descriptorBindingSampledImageUpdateAfterBind = VK_FALSE;
                f->descriptorBindingStorageImageUpdateAfterBind = VK_FALSE;
                f->descriptorBindingStorageBufferUpdateAfterBind = VK_FALSE;
                f->descriptorBindingUniformTexelBufferUpdateAfterBind = VK_FALSE;
                f->descriptorBindingStorageTexelBufferUpdateAfterBind = VK_FALSE;
                f->descriptorBindingUpdateUnusedWhilePending = VK_FALSE;
                f->descriptorBindingPartiallyBound = VK_FALSE;
                f->descriptorBindingVariableDescriptorCount = VK_FALSE;
                f->runtimeDescriptorArray = VK_FALSE;
                f->samplerFilterMinmax = VK_FALSE;
                f->imagelessFramebuffer = VK_FALSE;
                f->separateDepthStencilLayouts = VK_FALSE;
                f->timelineSemaphore = VK_FALSE;
                f->bufferDeviceAddressCaptureReplay = VK_FALSE;
                f->bufferDeviceAddressMultiDevice = VK_FALSE;
                f->vulkanMemoryModel = VK_FALSE;
                f->vulkanMemoryModelDeviceScope = VK_FALSE;
                f->vulkanMemoryModelAvailabilityVisibilityChains = VK_FALSE;
                f->shaderOutputViewportIndex = VK_FALSE;
                f->shaderOutputLayer = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
                VkPhysicalDeviceVulkan13Features* f = (VkPhysicalDeviceVulkan13Features*)s;
                f->robustImageAccess = VK_FALSE;
                f->inlineUniformBlock = VK_FALSE;
                f->descriptorBindingInlineUniformBlockUpdateAfterBind = VK_FALSE;
                f->pipelineCreationCacheControl = VK_FALSE;
                f->privateData = VK_FALSE;
                f->subgroupSizeControl = VK_FALSE;
                f->computeFullSubgroups = VK_FALSE;
                f->textureCompressionASTC_HDR = VK_FALSE;
                f->shaderZeroInitializeWorkgroupMemory = VK_FALSE;
                f->shaderIntegerDotProduct = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: {
                VkPhysicalDeviceVulkan14Features* f = (VkPhysicalDeviceVulkan14Features*)s;
                f->globalPriorityQuery = VK_FALSE;
                f->shaderSubgroupRotate = VK_FALSE;
                f->shaderSubgroupRotateClustered = VK_FALSE;
                f->shaderFloatControls2 = VK_FALSE;
                f->shaderExpectAssume = VK_FALSE;
                f->rectangularLines = VK_FALSE;
                f->bresenhamLines = VK_FALSE;
                f->smoothLines = VK_FALSE;
                f->stippledRectangularLines = VK_FALSE;
                f->stippledBresenhamLines = VK_FALSE;
                f->stippledSmoothLines = VK_FALSE;
                f->vertexAttributeInstanceRateDivisor = VK_FALSE;
                f->vertexAttributeInstanceRateZeroDivisor = VK_FALSE;
                f->indexTypeUint8 = VK_FALSE;
                f->dynamicRenderingLocalRead = VK_FALSE;
                f->maintenance5 = VK_FALSE;
                f->maintenance6 = VK_FALSE;
                f->pipelineProtectedAccess = VK_FALSE;
                f->pipelineRobustness = VK_FALSE;
                f->hostImageCopy = VK_FALSE;
                f->pushDescriptor = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES: {
                ((VkPhysicalDeviceProtectedMemoryFeatures*)s)->protectedMemory = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES: {
                VkPhysicalDeviceMultiviewFeatures* f = (VkPhysicalDeviceMultiviewFeatures*)s;
                f->multiview = VK_FALSE;
                f->multiviewGeometryShader = VK_FALSE;
                f->multiviewTessellationShader = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
                ((VkPhysicalDeviceTimelineSemaphoreFeatures*)s)->timelineSemaphore = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES: {
                ((VkPhysicalDeviceImagelessFramebufferFeatures*)s)->imagelessFramebuffer = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES: {
                ((VkPhysicalDeviceMaintenance5Features*)s)->maintenance5 = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT: {
                ((VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*)s)->extendedDynamicState = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
                VkPhysicalDeviceExtendedDynamicState2FeaturesEXT* f =
                    (VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*)s;
                f->extendedDynamicState2 = VK_FALSE;
                f->extendedDynamicState2LogicOp = VK_FALSE;
                f->extendedDynamicState2PatchControlPoints = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT: {
                ((VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT*)s)->vertexInputDynamicState = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT: {
                ((VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT*)s)->graphicsPipelineLibrary = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES: {
                ((VkPhysicalDeviceHostImageCopyFeatures*)s)->hostImageCopy = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT: {
                VkPhysicalDeviceProvokingVertexFeaturesEXT* f = (VkPhysicalDeviceProvokingVertexFeaturesEXT*)s;
                f->transformFeedbackPreservesProvokingVertex = VK_FALSE;
                break;
            }
            default:
                break;
        }
        s = s->pNext;
    }
}

static void clamp_properties_10(VkPhysicalDeviceProperties* p) {
    if (!p) return;
    VkPhysicalDeviceLimits* l = &p->limits;
    // Clamp sample counts to 1x (VROOOM does not support MSAA > 1x)
    l->framebufferColorSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->framebufferDepthSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->framebufferStencilSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->framebufferNoAttachmentsSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->sampledImageColorSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->sampledImageIntegerSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->sampledImageDepthSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->sampledImageStencilSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    l->storageImageSampleCounts &= VK_SAMPLE_COUNT_1_BIT;

    if (l->maxSamplerAnisotropy > 1.0f) l->maxSamplerAnisotropy = 1.0f;
    if (l->maxViewports > 1) l->maxViewports = 1;
    l->maxFragmentDualSrcAttachments = 0;
    l->maxTessellationGenerationLevel = 0;
    l->maxTessellationPatchSize = 0;
    l->maxGeometryShaderInvocations = 0;
    if (l->maxVertexInputAttributes > 16) l->maxVertexInputAttributes = 16;
    if (l->maxVertexInputBindings > 16) l->maxVertexInputBindings = 16;
    if (l->maxBoundDescriptorSets > 8) l->maxBoundDescriptorSets = 8;
    // Align offsets to VROOOM's 64-byte minimum alignment so UBO/SSBO offsets are valid on both!
    if (l->minUniformBufferOffsetAlignment < 64) l->minUniformBufferOffsetAlignment = 64;
    if (l->minStorageBufferOffsetAlignment < 64) l->minStorageBufferOffsetAlignment = 64;
    if (l->minTexelBufferOffsetAlignment < 64) l->minTexelBufferOffsetAlignment = 64;
    if (l->optimalBufferCopyOffsetAlignment < 64) l->optimalBufferCopyOffsetAlignment = 64;
    if (l->optimalBufferCopyRowPitchAlignment < 64) l->optimalBufferCopyRowPitchAlignment = 64;
    if (l->nonCoherentAtomSize < 64) l->nonCoherentAtomSize = 64;
}

static void clamp_properties_pnext(void* pNext) {
    VkBaseOutStructure* s = (VkBaseOutStructure*)pNext;
    while (s) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES) {
            VkPhysicalDeviceVulkan12Properties* p12 = (VkPhysicalDeviceVulkan12Properties*)s;
            p12->framebufferIntegerColorSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
        }
        s = s->pNext;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice,
    const char* pLayerName,
    uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->EnumerateDeviceExtensionProperties) return VK_ERROR_INITIALIZATION_FAILED;
    if (pLayerName != NULL) {
        return id->EnumerateDeviceExtensionProperties(physicalDevice, pLayerName, pPropertyCount, pProperties);
    }

    uint32_t raw_count = 0;
    VkResult res = id->EnumerateDeviceExtensionProperties(physicalDevice, NULL, &raw_count, NULL);
    if (res != VK_SUCCESS) return res;

    VkExtensionProperties* raw = (VkExtensionProperties*)malloc(sizeof(VkExtensionProperties) * (raw_count ? raw_count : 1));
    if (!raw) return VK_ERROR_OUT_OF_HOST_MEMORY;
    res = id->EnumerateDeviceExtensionProperties(physicalDevice, NULL, &raw_count, raw);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        free(raw);
        return res;
    }

    uint32_t filtered_count = 0;
    for (uint32_t i = 0; i < raw_count; ++i) {
        if (is_allowed_device_ext(raw[i].extensionName)) {
            if (pProperties && filtered_count < *pPropertyCount) {
                pProperties[filtered_count] = raw[i];
            }
            filtered_count++;
        }
    }
    free(raw);

    if (!pProperties) {
        *pPropertyCount = filtered_count;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < filtered_count) {
        return VK_INCOMPLETE;
    }
    *pPropertyCount = filtered_count;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    InstanceData* id = find_instance(physicalDevice);
    id->GetPhysicalDeviceFeatures(physicalDevice, pFeatures);
    clamp_features_10(pFeatures);
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    InstanceData* id = find_instance(physicalDevice);
    id->GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
    if (pFeatures) {
        clamp_features_10(&pFeatures->features);
        clamp_features_pnext(pFeatures->pNext);
    }
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceFeatures2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    InstanceData* id = find_instance(physicalDevice);
    if (id->GetPhysicalDeviceFeatures2KHR) {
        id->GetPhysicalDeviceFeatures2KHR(physicalDevice, pFeatures);
    } else if (id->GetPhysicalDeviceFeatures2) {
        id->GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
    }
    if (pFeatures) {
        clamp_features_10(&pFeatures->features);
        clamp_features_pnext(pFeatures->pNext);
    }
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    id->GetPhysicalDeviceProperties(physicalDevice, pProperties);
    clamp_properties_10(pProperties);
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    id->GetPhysicalDeviceProperties2(physicalDevice, pProperties);
    if (pProperties) {
        clamp_properties_10(&pProperties->properties);
        clamp_properties_pnext(pProperties->pNext);
    }
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (id->GetPhysicalDeviceProperties2KHR) {
        id->GetPhysicalDeviceProperties2KHR(physicalDevice, pProperties);
    } else if (id->GetPhysicalDeviceProperties2) {
        id->GetPhysicalDeviceProperties2(physicalDevice, pProperties);
    }
    if (pProperties) {
        clamp_properties_10(&pProperties->properties);
        clamp_properties_pnext(pProperties->pNext);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_GetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice physicalDevice,
    VkFormat format,
    VkImageType type,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkImageCreateFlags flags,
    VkImageFormatProperties* pImageFormatProperties) {
    InstanceData* id = find_instance(physicalDevice);
    VkResult res = id->GetPhysicalDeviceImageFormatProperties(
        physicalDevice, format, type, tiling, usage, flags, pImageFormatProperties);
    if (res == VK_SUCCESS && pImageFormatProperties) {
        pImageFormatProperties->sampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_GetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    InstanceData* id = find_instance(physicalDevice);
    VkResult res = id->GetPhysicalDeviceImageFormatProperties2(
        physicalDevice, pImageFormatInfo, pImageFormatProperties);
    if (res == VK_SUCCESS && pImageFormatProperties) {
        pImageFormatProperties->imageFormatProperties.sampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_GetPhysicalDeviceImageFormatProperties2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    InstanceData* id = find_instance(physicalDevice);
    PFN_vkGetPhysicalDeviceImageFormatProperties2 fn = id->GetPhysicalDeviceImageFormatProperties2KHR
        ? id->GetPhysicalDeviceImageFormatProperties2KHR
        : id->GetPhysicalDeviceImageFormatProperties2;
    VkResult res = fn(physicalDevice, pImageFormatInfo, pImageFormatProperties);
    if (res == VK_SUCCESS && pImageFormatProperties) {
        pImageFormatProperties->imageFormatProperties.sampleCounts &= VK_SAMPLE_COUNT_1_BIT;
    }
    return res;
}

static VkLayerInstanceCreateInfo* get_chain_info_instance(const VkInstanceCreateInfo* pCreateInfo) {
    VkLayerInstanceCreateInfo* chain = (VkLayerInstanceCreateInfo*)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerInstanceCreateInfo*)chain->pNext;
    }
    return chain;
}

static VkLayerDeviceCreateInfo* get_chain_info_device(const VkDeviceCreateInfo* pCreateInfo) {
    VkLayerDeviceCreateInfo* chain = (VkLayerDeviceCreateInfo*)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerDeviceCreateInfo*)chain->pNext;
    }
    return chain;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_CreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance) {
    VkLayerInstanceCreateInfo* chain = get_chain_info_instance(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    InstanceData* id = (InstanceData*)calloc(1, sizeof(InstanceData));
    id->dispatch_key = get_dispatch_key(*pInstance);
    id->instance = *pInstance;
    id->next_gipa = next_gipa;
    id->DestroyInstance = (PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");
    id->EnumerateDeviceExtensionProperties =
        (PFN_vkEnumerateDeviceExtensionProperties)next_gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
    id->GetPhysicalDeviceFeatures =
        (PFN_vkGetPhysicalDeviceFeatures)next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures");
    id->GetPhysicalDeviceFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures2");
    id->GetPhysicalDeviceFeatures2KHR =
        (PFN_vkGetPhysicalDeviceFeatures2KHR)next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures2KHR");
    id->GetPhysicalDeviceProperties =
        (PFN_vkGetPhysicalDeviceProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties");
    id->GetPhysicalDeviceProperties2 =
        (PFN_vkGetPhysicalDeviceProperties2)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties2");
    id->GetPhysicalDeviceProperties2KHR =
        (PFN_vkGetPhysicalDeviceProperties2KHR)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties2KHR");
    id->GetPhysicalDeviceImageFormatProperties =
        (PFN_vkGetPhysicalDeviceImageFormatProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceImageFormatProperties");
    id->GetPhysicalDeviceImageFormatProperties2 =
        (PFN_vkGetPhysicalDeviceImageFormatProperties2)next_gipa(*pInstance, "vkGetPhysicalDeviceImageFormatProperties2");
    id->GetPhysicalDeviceImageFormatProperties2KHR =
        (PFN_vkGetPhysicalDeviceImageFormatProperties2KHR)next_gipa(*pInstance, "vkGetPhysicalDeviceImageFormatProperties2KHR");

    pthread_mutex_lock(&g_lock);
    id->next = g_instances;
    g_instances = id;
    pthread_mutex_unlock(&g_lock);

    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL compat_DestroyInstance(
    VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    if (!instance) return;
    void* key = get_dispatch_key(instance);
    InstanceData* found = NULL;
    pthread_mutex_lock(&g_lock);
    InstanceData** pp = &g_instances;
    while (*pp) {
        if ((*pp)->dispatch_key == key) {
            found = *pp;
            *pp = found->next;
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_lock);
    if (found) {
        if (found->DestroyInstance) found->DestroyInstance(instance, pAllocator);
        free(found);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice) {
    VkLayerDeviceCreateInfo* chain = get_chain_info_device(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateDevice next_create = (PFN_vkCreateDevice)next_gipa(VK_NULL_HANDLE, "vkCreateDevice");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = next_create(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DeviceData* dd = (DeviceData*)calloc(1, sizeof(DeviceData));
    dd->dispatch_key = get_dispatch_key(*pDevice);
    dd->device = *pDevice;
    dd->next_gdpa = next_gdpa;
    dd->DestroyDevice = (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");

    pthread_mutex_lock(&g_lock);
    dd->next = g_devices;
    g_devices = dd;
    pthread_mutex_unlock(&g_lock);

    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL compat_DestroyDevice(
    VkDevice device, const VkAllocationCallbacks* pAllocator) {
    if (!device) return;
    void* key = get_dispatch_key(device);
    DeviceData* found = NULL;
    pthread_mutex_lock(&g_lock);
    DeviceData** pp = &g_devices;
    while (*pp) {
        if ((*pp)->dispatch_key == key) {
            found = *pp;
            *pp = found->next;
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_lock);
    if (found) {
        if (found->DestroyDevice) found->DestroyDevice(device, pAllocator);
        free(found);
    }
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compat_GetDeviceProcAddr(
    VkDevice device, const char* pName) {
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)compat_GetDeviceProcAddr;
    if (strcmp(pName, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)compat_DestroyDevice;
    DeviceData* dd = device ? find_device(device) : NULL;
    if (!dd || !dd->next_gdpa) return NULL;
    return dd->next_gdpa(device, pName);
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compat_GetInstanceProcAddr(
    VkInstance instance, const char* pName) {
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)compat_GetInstanceProcAddr;
    if (strcmp(pName, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)compat_CreateInstance;
    if (strcmp(pName, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)compat_DestroyInstance;
    if (strcmp(pName, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)compat_CreateDevice;
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)compat_GetDeviceProcAddr;
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)compat_EnumerateDeviceExtensionProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceFeatures;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures2") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceFeatures2;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures2KHR") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceFeatures2KHR;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties2") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties2KHR") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceProperties2KHR;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceImageFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties2") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceImageFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceImageFormatProperties2KHR;

    InstanceData* id = instance ? find_instance(instance) : NULL;
    if (!id || !id->next_gipa) return NULL;
    return id->next_gipa(instance, pName);
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = compat_GetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = compat_GetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
