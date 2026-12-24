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

//! VROOOM — Vulkan Rust Out-of-Order Machine (`libvulkan_vrooom.so`).
//!
//! Implements the Khronos Vulkan Loader <-> ICD v7 interface (`vk_icd.h`) backed
//! by VROOOM's zero-dynamic-allocation pools, bounded rings, per-device Command
//! Processor thread, Cranelift wide-wave SIMD JIT, and adaptive multicore pool.
//!
//! ## Module Map
//! - [`lib.rs`](self): Loader <-> ICD v7 exports (`vk_icd*`), `VrooomInstance`/`VrooomPhysicalDevice`,
//!   `VrooomDriver` forwarding `impl VulkanDriver`, and unit tests.
//! - [`entry`]: Domain-split Vulkan API entrypoints (`phys_dev`, `resources`, `descriptors`,
//!   `pipelines`, `cmd_record`, `cmd_misc`, `sync_debug`, `wsi_rt`).
//! - [`device`]: Per-device pools, sync, resources, compute/RT arenas, and CP executor.
//! - [`graphics`]: Screen tile caches, graphics states, `GraphicsArena`, geometry shards,
//!   inline 1×/4× MSAA fragment waves, transfers, and vertex gather.
//! - [`wsi`], [`android`], [`sync_file`], [`perfetto`], [`pipeline_bin`], [`stats`].

pub mod android;
pub use vrooom_rop::depth_stencil;
mod device;
mod entry;
mod graphics;
mod perfetto;
mod pipeline_bin;
pub use vrooom_rop::rop;
mod stats;
pub mod sync_file;
mod wsi;

use core::ffi::{c_char, c_void, CStr};
use core::sync::atomic::{AtomicU32, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use depth_stencil::StencilFaceState;
use entry::*;
use device::{
    execute_as_cmd_job, resolve_as_ptr_size, resolve_as_ptr_size_lockfree,
    resolve_as_ptr_size_with_bufs, vk_cull_mode_to_rast, vk_front_face_to_rast,
    AccelerationStructureState, AsBuildEntry, AsCmdJob, BufferState, CommandPoolState,
    DeferredOperationState, DescriptorPoolState, DescriptorSetLayoutState, DescriptorSetSlot,
    DescriptorSetState, DescriptorUpdateTemplateState, DeviceMemoryReportCallback,
    DeviceMemoryState, EventState,
    FenceState, PipelineBinaryState, PipelineCacheState, PipelineLayoutState, PipelineState,
    PrivateDataSlotState, QueryPoolState, SamplerState, SamplerYcbcrConversionState,
    SemaphoreState, ShaderModuleState,
    SubmitPacket, VrooomCommandBuffer, VrooomDevice, VrooomQueue, MAX_INLINE_UBO_SLAB_BYTES,
    SUBMIT_INLINE_CMDS,
};
use graphics::{
    BufferViewState, ColorBlendState, DescriptorSetExtStorage, FramebufferState,
    GraphicsPipelineLibraryPart, GraphicsPipelineState, ImageState, ImageViewState, RawStageDesc,
    RenderPassState, SubpassState,
    VertexAttrDesc, VertexBindingDesc, DYN_BLEND_CONSTANTS, DYN_CULL_MODE, DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE,
    DYN_DEPTH_COMPARE_OP, DYN_DEPTH_TEST_ENABLE, DYN_DEPTH_WRITE_ENABLE, DYN_DEPTH_BOUNDS,
    DYN_DEPTH_BOUNDS_TEST_ENABLE, DYN_FRONT_FACE, DYN_LINE_STIPPLE, DYN_LINE_STIPPLE_ENABLE_EXT,
    DYN_LINE_WIDTH, DYN_LOGIC_OP_EXT,
    DYN_PATCH_CONTROL_POINTS_EXT, DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY,
    DYN_RASTERIZER_DISCARD_ENABLE, DYN_SAMPLE_LOCATIONS_EXT, DYN_SCISSOR,
    DYN_STENCIL_COMPARE_MASK, DYN_STENCIL_OP, DYN_STENCIL_REFERENCE, DYN_STENCIL_TEST_ENABLE,
    DYN_STENCIL_WRITE_MASK, DYN_VERTEX_INPUT_BINDING_STRIDE, DYN_VERTEX_INPUT_EXT, DYN_VIEWPORT,
    MAX_COLOR_ATTACHMENTS,
};
use wsi::SwapchainState;
use vrooom_cmd::{
    ClearAttachmentEntry, CmdAsJobPayload, CmdBeginRenderPassPayload, CmdBeginRenderingPayload,
    CmdBindDescriptorSetsPayload, CmdBindIndexBuffer3Payload, CmdBindIndexBufferPayload,
    CmdBindPipelinePayload, CmdBindTransformFeedbackBuffersPayload, CmdBindVertexBuffers2Payload,
    CmdBindVertexBuffers3Payload, CmdBindVertexBuffersPayload, CmdBlitImagePayload,
    CmdClearAttachmentsPayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferPayload, CmdCopyBufferToImagePayload, CmdCopyImagePayload,
    CmdCopyImageToBufferPayload, CmdCopyMemoryImagePayload, CmdCopyMemoryPayload,
    CmdCopyQueryPoolResultsPayload, CmdCopyQueryPoolResultsToMemoryPayload, CmdDispatchBasePayload,
    CmdDispatchIndirect2Payload, CmdDispatchIndirectPayload, CmdDispatchPayload,
    CmdDrawIndexedPayload, CmdDrawIndirect2Payload, CmdDrawIndirectByteCountPayload,
    CmdDrawIndirectCount2Payload, CmdDrawIndirectCountPayload, CmdDrawIndirectPayload,
    CmdDrawPayload, CmdEventPayload, CmdExecuteCommandsPayload, CmdFillBufferPayload,
    CmdFillMemoryPayload, CmdPipelineBarrierPayload, CmdPushConstantsPayload,
    CmdPushDescriptorSetHeader, CmdQueryPayload, CmdResolveImagePayload, CmdSetDepthBiasPayload,
    CmdSetDepthBoundsPayload, CmdSetLineStipplePayload, CmdSetRenderingAttachmentLocationsPayload,
    CmdSetSampleLocationsPayload, CmdSetScissorPayload, CmdSetStencilFaceValPayload,
    CmdSetStencilOpPayload, CmdSetVertexInputPayload, CmdSetViewportPayload,
    CmdTransformFeedbackCounterPayload, CmdUpdateBufferHeader, CmdUpdateMemoryHeader,
    CmdWaitEventsPayload, DynVertexAttr, DynVertexBinding, PushDescriptorWriteEntry, TokenChunk,
};
use vrooom_jit::{
    astc, compile_compute_shader_in_arena, compile_fragment_shader_in_arena,
    compile_geometry_shader_in_arena, compile_vertex_shader_in_arena, etc2, ycbcr, CompileError,
    DescriptorBufferBinding, DescriptorImageBinding, DescriptorSamplerBinding,
    MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS, MAX_PUSH_CONSTANT_BYTES,
};
use vrooom_rast::{PixelRect, SampleLocations, Viewport};
use vrooom_sched::{WaveWidth, MAX_FB_DIM};
use vrooom_spirv::SpirvModuleView;
use vrooom_vk::cmd_opcodes::CmdOpcode;
use vrooom_vk::dispatch::{self, VulkanDriver};
use vrooom_vk::formats::{format_info, NumericFormat};
use vrooom_vk::handles::HandleKind;
use vrooom_vk::{
    checked_raw_slice, checked_raw_slice_mut, sys, vk_make_api_version, walk_pnext, walk_pnext_mut,
    write_vk_string, DispatchableHeader,
    GenHandle,
};

/// Highest Vulkan API version advertised by VROOOM.
pub const VROOOM_API_VERSION: u32 = vk_make_api_version(0, 1, 4, dispatch::VK_HEADER_VERSION);
pub const VROOOM_DRIVER_VERSION: u32 = vk_make_api_version(0, 0, 1, 0);
/// Google PCI-SIG vendor ID (distinct from SwiftShader's 0xC0DE deviceID and Mesa's 0x10005,
/// preventing Chromium from matching ancient Mesa `< 19.3.5` GPU driver bug workarounds against
/// VROOOM's 0.1.0 driverVersion).
pub const VROOOM_VENDOR_ID: u32 = 0x1AE0;
pub const VROOOM_DEVICE_ID: u32 = 0x5652_0001; // "VR"01

static NEGOTIATED_ICD_VERSION: AtomicU32 =
    AtomicU32::new(sys::CURRENT_LOADER_ICD_INTERFACE_VERSION);

const INSTANCE_EXTENSIONS: &[&str] = &[
    // On Android, `libvulkan.so` provides WSI surface extensions directly on top of
    // `VK_ANDROID_native_buffer`, so the ICD must not advertise duplicate WSI extensions.
    #[cfg(not(target_os = "android"))]
    "VK_KHR_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_wayland_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_xcb_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_xlib_surface",
    "VK_EXT_headless_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_get_surface_capabilities2",
    "VK_KHR_get_physical_device_properties2",
    "VK_KHR_external_memory_capabilities",
    "VK_KHR_external_semaphore_capabilities",
    "VK_KHR_external_fence_capabilities",
    "VK_KHR_device_group_creation",
    "VK_EXT_debug_utils",
    "VK_EXT_debug_report",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_surface_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_surface_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_swapchain_colorspace",
    "VK_GOOGLE_surfaceless_query",
];

const DEVICE_EXTENSIONS: &[&str] = &[
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_incremental_present",
    "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd",
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_image_drm_format_modifier",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
    "VK_EXT_provoking_vertex",
    "VK_EXT_sample_locations",
    "VK_KHR_image_format_list",
    "VK_KHR_create_renderpass2",
    "VK_KHR_depth_stencil_resolve",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_synchronization2",
    "VK_KHR_driver_properties",
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_maintenance4",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_bind_memory2",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_draw_parameters",
    "VK_KHR_shader_float_controls",
    "VK_KHR_spirv_1_4",
    "VK_KHR_buffer_device_address",
    "VK_KHR_8bit_storage",
    "VK_KHR_16bit_storage",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_shader_atomic_int64",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_uniform_buffer_standard_layout",
    "VK_EXT_scalar_block_layout",
    "VK_EXT_host_query_reset",
    "VK_EXT_shader_demote_to_helper_invocation",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_format_feature_flags2",
    "VK_KHR_copy_commands2",
    "VK_KHR_draw_indirect_count",
    "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_EXT_shader_stencil_export",
    "VK_EXT_index_type_uint8",
    "VK_KHR_index_type_uint8",
    "VK_EXT_primitive_topology_list_restart",
    "VK_EXT_4444_formats",
    "VK_EXT_depth_clip_control",
    "VK_EXT_custom_border_color",
    "VK_EXT_border_color_swizzle",
    "VK_EXT_extended_dynamic_state",
    "VK_EXT_extended_dynamic_state2",
    "VK_EXT_vertex_input_dynamic_state",
    "VK_KHR_calibrated_timestamps",
    "VK_EXT_calibrated_timestamps",
    "VK_KHR_map_memory2",
    "VK_KHR_load_store_op_none",
    "VK_EXT_load_store_op_none",
    "VK_KHR_descriptor_update_template",
    "VK_EXT_separate_stencil_usage",
    "VK_KHR_relaxed_block_layout",
    "VK_KHR_pipeline_executable_properties",
    "VK_KHR_device_group",
    "VK_EXT_queue_family_foreign",
    "VK_EXT_external_memory_acquire_unmodified",
    "VK_EXT_image_2d_view_of_3d",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_imageless_framebuffer",
    "VK_KHR_separate_depth_stencil_layouts",
    "VK_KHR_vulkan_memory_model",
    "VK_EXT_private_data",
    "VK_EXT_pipeline_creation_cache_control",
    "VK_EXT_pipeline_creation_feedback",
    "VK_KHR_global_priority",
    "VK_EXT_global_priority",
    "VK_EXT_global_priority_query",
    "VK_KHR_zero_initialize_workgroup_memory",
    "VK_KHR_push_descriptor",
    "VK_EXT_inline_uniform_block",
    "VK_KHR_vertex_attribute_divisor",
    "VK_EXT_vertex_attribute_divisor",
    "VK_KHR_line_rasterization",
    "VK_EXT_line_rasterization",
    "VK_IMG_relaxed_line_rasterization",
    "VK_KHR_dynamic_rendering_local_read",
    "VK_EXT_host_image_copy",
    "VK_EXT_subgroup_size_control",
    "VK_EXT_image_robustness",
    "VK_EXT_pipeline_robustness",
    // Re-enable alongside VK_EXT_transform_feedback in Stage 3 (spec extension dependency):
    "VK_EXT_primitives_generated_query",
    "VK_EXT_pipeline_protected_access",
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_maintenance7",
    "VK_KHR_maintenance8",
    "VK_KHR_maintenance9",
    "VK_KHR_maintenance10",
    "VK_KHR_maintenance11",
    "VK_KHR_extended_flags",
    "VK_KHR_pipeline_library",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_pipeline_binary",
    "VK_KHR_device_fault",
    "VK_EXT_device_fault",
    "VK_EXT_device_memory_report",
    "VK_EXT_device_address_binding_report",
    "VK_EXT_image_compression_control",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_image_compression_control_swapchain",
    "VK_KHR_external_fence",
    "VK_KHR_external_fence_fd",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_swapchain_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain_mutable_format",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_hdr_metadata",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_present_mode_fifo_latest_ready",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_mode_fifo_latest_ready",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_id",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_id2",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_wait",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_wait2",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_present_timing",
    #[cfg(not(target_os = "android"))]
    "VK_GOOGLE_display_timing",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_expect_assume",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_quad_control",
    "VK_KHR_compute_shader_derivatives",
    "VK_KHR_workgroup_memory_explicit_layout",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_device_address_commands",
    "VK_EXT_transform_feedback",
    "VK_EXT_descriptor_indexing",
    "VK_KHR_deferred_host_operations",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    #[cfg(target_os = "android")]
    "VK_ANDROID_native_buffer",
    #[cfg(target_os = "android")]
    "VK_ANDROID_external_memory_android_hardware_buffer",
    #[cfg(target_os = "android")]
    "VK_ANDROID_external_format_resolve",
];

const HOST_IMAGE_COPY_LAYOUTS: &[sys::VkImageLayout] = &[
    sys::VK_IMAGE_LAYOUT_GENERAL,
    sys::VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
    sys::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
];

fn is_supported_extension(name: &str) -> bool {
    INSTANCE_EXTENSIONS.contains(&name) || DEVICE_EXTENSIONS.contains(&name)
}

// ============================================================================
// Dispatchable Instance / PhysicalDevice & WSI Surface Union
// ============================================================================

#[repr(C)]
pub struct VrooomPhysicalDevice {
    header: DispatchableHeader,
    instance: *mut VrooomInstance,
    wave_width: WaveWidth,
}

struct DebugUtilsMessengerEntry {
    id: u64,
    severity: sys::VkDebugUtilsMessageSeverityFlagsEXT,
    msg_type: sys::VkDebugUtilsMessageTypeFlagsEXT,
    callback: sys::PFN_vkDebugUtilsMessengerCallbackEXT,
    user_data: *mut c_void,
}
unsafe impl Send for DebugUtilsMessengerEntry {}

struct DebugReportCallbackEntry {
    id: u64,
    flags: sys::VkDebugReportFlagsEXT,
    callback: sys::PFN_vkDebugReportCallbackEXT,
    user_data: *mut c_void,
}
unsafe impl Send for DebugReportCallbackEntry {}

#[repr(C)]
pub struct VrooomInstance {
    header: DispatchableHeader,
    #[allow(dead_code)]
    api_version: u32,
    physical_device: Box<VrooomPhysicalDevice>,
    debug_messengers: Mutex<Vec<DebugUtilsMessengerEntry>>,
    debug_messenger_count: AtomicU32,
    debug_reports: Mutex<Vec<DebugReportCallbackEntry>>,
    next_debug_id: core::sync::atomic::AtomicU64,
    enabled_extensions: std::collections::HashSet<String>,
}

/// ICD-owned surface union whose first field is `VkIcdSurfaceBase` at offset 0 per `vk_icd.h`.
#[repr(C)]
pub(crate) union VrooomSurface {
    pub(crate) base: sys::VkIcdSurfaceBase,
    pub(crate) headless: sys::VkIcdSurfaceHeadless,
    pub(crate) wayland: sys::VkIcdSurfaceWayland,
    pub(crate) xcb: sys::VkIcdSurfaceXcb,
    pub(crate) xlib: wsi::VkIcdSurfaceXlib,
    pub(crate) android: android::VkIcdSurfaceAndroid,
}

#[cfg(not(target_os = "android"))]
unsafe extern "system" fn trampoline_vk_create_xlib_surface_khr(
    _instance: sys::VkInstance,
    p_create_info: *const wsi::VkXlibSurfaceCreateInfoKHR,
    _p_allocator: *const sys::VkAllocationCallbacks,
    p_surface: *mut sys::VkSurfaceKHR,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        if info.dpy.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let surf = Box::new(VrooomSurface {
            xlib: wsi::VkIcdSurfaceXlib {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_XLIB,
                },
                dpy: info.dpy,
                window: info.window,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }))
    .unwrap_or_else(|_| {
        eprintln!("[vrooom] PANIC caught at FFI boundary in vkCreateXlibSurfaceKHR");
        sys::VK_ERROR_UNKNOWN
    })
}

#[cfg(not(target_os = "android"))]
unsafe extern "system" fn trampoline_vk_get_physical_device_xlib_presentation_support_khr(
    _physical_device: sys::VkPhysicalDevice,
    queue_family_index: u32,
    dpy: *mut c_void,
    _visual_id: libc::c_ulong,
) -> sys::VkBool32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if queue_family_index == 0 && !wsi::xlib_display_to_xcb(dpy).is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!(
            "[vrooom] PANIC caught at FFI boundary in vkGetPhysicalDeviceXlibPresentationSupportKHR"
        );
        sys::VK_FALSE
    })
}

// ============================================================================
// Mandatory Vulkan Loader <-> ICD v7 Exports
// ============================================================================

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_supported_version: *mut u32,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_supported_version.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let requested = *p_supported_version;
        if requested == 0 {
            return sys::VK_ERROR_INCOMPATIBLE_DRIVER;
        }
        let negotiated = requested.min(sys::CURRENT_LOADER_ICD_INTERFACE_VERSION);
        *p_supported_version = negotiated;
        NEGOTIATED_ICD_VERSION.store(negotiated, Ordering::Release);
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    _instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };
        #[cfg(not(target_os = "android"))]
        if name == "vkGetPhysicalDeviceXlibPresentationSupportKHR"
            && is_supported_extension(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME)
        {
            return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                trampoline_vk_get_physical_device_xlib_presentation_support_khr as *const c_void,
            );
        }
        dispatch::lookup_physical_device_proc::<VrooomDriver>(
            name,
            VROOOM_API_VERSION,
            is_supported_extension,
        )
    }))
    .unwrap_or(None)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };

        match name {
            "vk_icdNegotiateLoaderICDInterfaceVersion" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdNegotiateLoaderICDInterfaceVersion as *const c_void,
                );
            }
            "vk_icdGetPhysicalDeviceProcAddr" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdGetPhysicalDeviceProcAddr as *const c_void,
                );
            }
            "vkGetInstanceProcAddr" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdGetInstanceProcAddr as *const c_void,
                );
            }
            _ => {}
        }

        if instance.is_null() {
            dispatch::lookup_global_proc::<VrooomDriver>(
                name,
                VROOOM_API_VERSION,
                is_supported_extension,
            )
        } else {
            #[cfg(target_os = "android")]
            if let Some(f) = android::lookup_android_instance_proc(name)
                .or_else(|| android::lookup_android_device_proc(name, is_supported_extension))
            {
                return Some(f);
            }
            #[cfg(not(target_os = "android"))]
            if is_supported_extension(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME) {
                match name {
                    "vkCreateXlibSurfaceKHR" => {
                        return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                            trampoline_vk_create_xlib_surface_khr as *const c_void,
                        );
                    }
                    "vkGetPhysicalDeviceXlibPresentationSupportKHR" => {
                        return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                            trampoline_vk_get_physical_device_xlib_presentation_support_khr
                                as *const c_void,
                        );
                    }
                    _ => {}
                }
            }
            dispatch::lookup_instance_proc::<VrooomDriver>(
                name,
                VROOOM_API_VERSION,
                is_supported_extension,
            )
        }
    }))
    .unwrap_or(None)
}

/// Extract `VkSpecializationInfo` map entries into a `SpecId -> raw_u64_bits` map.
unsafe fn extract_spec_overrides(
    p_spec_info: *const sys::VkSpecializationInfo,
) -> HashMap<u32, u64> {
    let mut map = HashMap::new();
    if p_spec_info.is_null() {
        return map;
    }
    let si = &*p_spec_info;
    if si.pMapEntries.is_null()
        || si.pData.is_null()
        || si.mapEntryCount == 0
        || si.dataSize == 0
        || si.dataSize > 64 * 1024 * 1024
        || si.mapEntryCount > 65536
    {
        return map;
    }
    let data = core::slice::from_raw_parts(si.pData as *const u8, si.dataSize);
    for i in 0..si.mapEntryCount as usize {
        let e = &*si.pMapEntries.add(i);
        let off = e.offset as usize;
        let sz = e.size;
        if off.saturating_add(sz) > data.len() || sz == 0 {
            continue;
        }
        let mut buf = [0u8; 8];
        let copy_n = sz.min(8);
        buf[..copy_n].copy_from_slice(&data[off..off + copy_n]);
        map.insert(e.constantID, u64::from_le_bytes(buf));
    }
    map
}


// ============================================================================
// VrooomDriver Trait Forwarding (implementations live in `entry/*.rs`)
// ============================================================================

pub struct VrooomDriver;

#[allow(clippy::too_many_arguments)]
impl VulkanDriver for VrooomDriver {
    #[inline(always)]
    unsafe fn enumerate_instance_version(p_api_version: *mut u32) -> sys::VkResult {
        VrooomDriver::enumerate_instance_version(p_api_version)
    }
    #[inline(always)]
    unsafe fn enumerate_instance_extension_properties(
        _p_layer_name: *const c_char,
        p_property_count: *mut u32,
        p_properties: *mut sys::VkExtensionProperties,
    ) -> sys::VkResult {
        VrooomDriver::enumerate_instance_extension_properties(_p_layer_name, p_property_count, p_properties)
    }
    #[inline(always)]
    unsafe fn enumerate_instance_layer_properties(
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkLayerProperties,
    ) -> sys::VkResult {
        VrooomDriver::enumerate_instance_layer_properties(p_property_count, _p_properties)
    }
    #[inline(always)]
    unsafe fn create_instance(
        p_create_info: *const sys::VkInstanceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_instance: *mut sys::VkInstance,
    ) -> sys::VkResult {
        VrooomDriver::create_instance(p_create_info, _p_allocator, p_instance)
    }
    #[inline(always)]
    unsafe fn destroy_instance(
        instance: sys::VkInstance,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_instance(instance, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_instance_proc_addr(
        instance: sys::VkInstance,
        p_name: *const c_char,
    ) -> sys::PFN_vkVoidFunction {
        VrooomDriver::get_instance_proc_addr(instance, p_name)
    }
    #[inline(always)]
    unsafe fn enumerate_physical_devices(
        instance: sys::VkInstance,
        p_physical_device_count: *mut u32,
        p_physical_devices: *mut sys::VkPhysicalDevice,
    ) -> sys::VkResult {
        VrooomDriver::enumerate_physical_devices(instance, p_physical_device_count, p_physical_devices)
    }
    #[inline(always)]
    unsafe fn enumerate_physical_device_groups(
        instance: sys::VkInstance,
        p_physical_device_group_count: *mut u32,
        p_physical_device_group_properties: *mut sys::VkPhysicalDeviceGroupProperties,
    ) -> sys::VkResult {
        VrooomDriver::enumerate_physical_device_groups(instance, p_physical_device_group_count, p_physical_device_group_properties)
    }
    #[inline(always)]
    unsafe fn enumerate_device_extension_properties(
        _physical_device: sys::VkPhysicalDevice,
        _p_layer_name: *const c_char,
        p_property_count: *mut u32,
        p_properties: *mut sys::VkExtensionProperties,
    ) -> sys::VkResult {
        VrooomDriver::enumerate_device_extension_properties(_physical_device, _p_layer_name, p_property_count, p_properties)
    }
    #[inline(always)]
    unsafe fn enumerate_device_layer_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkLayerProperties,
    ) -> sys::VkResult {
        VrooomDriver::enumerate_device_layer_properties(_physical_device, p_property_count, _p_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_tool_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_tool_count: *mut u32,
        _p_tool_properties: *mut sys::VkPhysicalDeviceToolProperties,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_tool_properties(_physical_device, p_tool_count, _p_tool_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_properties(
        physical_device: sys::VkPhysicalDevice,
        p_properties: *mut sys::VkPhysicalDeviceProperties,
    ) {
        VrooomDriver::get_physical_device_properties(physical_device, p_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_properties2(
        physical_device: sys::VkPhysicalDevice,
        p_properties: *mut sys::VkPhysicalDeviceProperties2,
    ) {
        VrooomDriver::get_physical_device_properties2(physical_device, p_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_features(
        _physical_device: sys::VkPhysicalDevice,
        p_features: *mut sys::VkPhysicalDeviceFeatures,
    ) {
        VrooomDriver::get_physical_device_features(_physical_device, p_features)
    }
    #[inline(always)]
    unsafe fn get_physical_device_features2(
        _physical_device: sys::VkPhysicalDevice,
        p_features: *mut sys::VkPhysicalDeviceFeatures2,
    ) {
        VrooomDriver::get_physical_device_features2(_physical_device, p_features)
    }
    #[inline(always)]
    unsafe fn get_physical_device_queue_family_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut sys::VkQueueFamilyProperties,
    ) {
        VrooomDriver::get_physical_device_queue_family_properties(_physical_device, p_queue_family_property_count, p_queue_family_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_queue_family_properties2(
        _physical_device: sys::VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut sys::VkQueueFamilyProperties2,
    ) {
        VrooomDriver::get_physical_device_queue_family_properties2(_physical_device, p_queue_family_property_count, p_queue_family_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_memory_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_memory_properties: *mut sys::VkPhysicalDeviceMemoryProperties,
    ) {
        VrooomDriver::get_physical_device_memory_properties(_physical_device, p_memory_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_memory_properties2(
        _physical_device: sys::VkPhysicalDevice,
        p_memory_properties: *mut sys::VkPhysicalDeviceMemoryProperties2,
    ) {
        VrooomDriver::get_physical_device_memory_properties2(_physical_device, p_memory_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        p_format_properties: *mut sys::VkFormatProperties,
    ) {
        VrooomDriver::get_physical_device_format_properties(_physical_device, format, p_format_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_format_properties2(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        p_format_properties: *mut sys::VkFormatProperties2,
    ) {
        VrooomDriver::get_physical_device_format_properties2(_physical_device, format, p_format_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_image_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        type_: sys::VkImageType,
        tiling: sys::VkImageTiling,
        usage: sys::VkImageUsageFlags,
        flags: sys::VkImageCreateFlags,
        p_image_format_properties: *mut sys::VkImageFormatProperties,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_image_format_properties(_physical_device, format, type_, tiling, usage, flags, p_image_format_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_multisample_properties_ext(
        _physical_device: sys::VkPhysicalDevice,
        samples: sys::VkSampleCountFlagBits,
        p_multisample_properties: *mut sys::VkMultisamplePropertiesEXT,
    ) {
        VrooomDriver::get_physical_device_multisample_properties_ext(_physical_device, samples, p_multisample_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_image_format_properties2(
        physical_device: sys::VkPhysicalDevice,
        p_image_format_info: *const sys::VkPhysicalDeviceImageFormatInfo2,
        p_image_format_properties: *mut sys::VkImageFormatProperties2,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_image_format_properties2(physical_device, p_image_format_info, p_image_format_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_external_buffer_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_buffer_info: *const sys::VkPhysicalDeviceExternalBufferInfo,
        p_external_buffer_properties: *mut sys::VkExternalBufferProperties,
    ) {
        VrooomDriver::get_physical_device_external_buffer_properties(_physical_device, p_external_buffer_info, p_external_buffer_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_external_semaphore_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_semaphore_info: *const sys::VkPhysicalDeviceExternalSemaphoreInfo,
        p_external_semaphore_properties: *mut sys::VkExternalSemaphoreProperties,
    ) {
        VrooomDriver::get_physical_device_external_semaphore_properties(_physical_device, p_external_semaphore_info, p_external_semaphore_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_external_fence_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_fence_info: *const sys::VkPhysicalDeviceExternalFenceInfo,
        p_external_fence_properties: *mut sys::VkExternalFenceProperties,
    ) {
        VrooomDriver::get_physical_device_external_fence_properties(_physical_device, p_external_fence_info, p_external_fence_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_sparse_image_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        _format: sys::VkFormat,
        _type: sys::VkImageType,
        _samples: sys::VkSampleCountFlagBits,
        _usage: sys::VkImageUsageFlags,
        _tiling: sys::VkImageTiling,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkSparseImageFormatProperties,
    ) {
        VrooomDriver::get_physical_device_sparse_image_format_properties(_physical_device, _format, _type, _samples, _usage, _tiling, p_property_count, _p_properties)
    }
    #[inline(always)]
    unsafe fn get_physical_device_sparse_image_format_properties2(
        _physical_device: sys::VkPhysicalDevice,
        _p_format_info: *const sys::VkPhysicalDeviceSparseImageFormatInfo2,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkSparseImageFormatProperties2,
    ) {
        VrooomDriver::get_physical_device_sparse_image_format_properties2(_physical_device, _p_format_info, p_property_count, _p_properties)
    }
    #[inline(always)]
    unsafe fn get_device_proc_addr(
        device: sys::VkDevice,
        p_name: *const c_char,
    ) -> sys::PFN_vkVoidFunction {
        VrooomDriver::get_device_proc_addr(device, p_name)
    }
    #[inline(always)]
    unsafe fn create_device(
        physical_device: sys::VkPhysicalDevice,
        p_create_info: *const sys::VkDeviceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_device: *mut sys::VkDevice,
    ) -> sys::VkResult {
        VrooomDriver::create_device(physical_device, p_create_info, _p_allocator, p_device)
    }
    #[inline(always)]
    unsafe fn destroy_device(
        device: sys::VkDevice,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_device(device, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_device_queue(
        device: sys::VkDevice,
        _queue_family_index: u32,
        queue_index: u32,
        p_queue: *mut sys::VkQueue,
    ) {
        VrooomDriver::get_device_queue(device, _queue_family_index, queue_index, p_queue)
    }
    #[inline(always)]
    unsafe fn get_device_queue2(
        device: sys::VkDevice,
        p_queue_info: *const sys::VkDeviceQueueInfo2,
        p_queue: *mut sys::VkQueue,
    ) {
        VrooomDriver::get_device_queue2(device, p_queue_info, p_queue)
    }
    #[inline(always)]
    unsafe fn queue_wait_idle(queue: sys::VkQueue) -> sys::VkResult {
        VrooomDriver::queue_wait_idle(queue)
    }
    #[inline(always)]
    unsafe fn device_wait_idle(device: sys::VkDevice) -> sys::VkResult {
        VrooomDriver::device_wait_idle(device)
    }
    #[inline(always)]
    unsafe fn allocate_memory(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkMemoryAllocateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_memory: *mut sys::VkDeviceMemory,
    ) -> sys::VkResult {
        VrooomDriver::allocate_memory(device, p_allocate_info, _p_allocator, p_memory)
    }
    #[inline(always)]
    unsafe fn get_memory_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkMemoryGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        VrooomDriver::get_memory_fd_khr(device, p_get_fd_info, p_fd)
    }
    #[inline(always)]
    unsafe fn get_memory_fd_properties_khr(
        _device: sys::VkDevice,
        _handle_type: sys::VkExternalMemoryHandleTypeFlagBits,
        fd: core::ffi::c_int,
        p_memory_fd_properties: *mut sys::VkMemoryFdPropertiesKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_memory_fd_properties_khr(_device, _handle_type, fd, p_memory_fd_properties)
    }
    #[inline(always)]
    unsafe fn get_image_drm_format_modifier_properties_ext(
        _device: sys::VkDevice,
        _image: sys::VkImage,
        p_properties: *mut sys::VkImageDrmFormatModifierPropertiesEXT,
    ) -> sys::VkResult {
        VrooomDriver::get_image_drm_format_modifier_properties_ext(_device, _image, p_properties)
    }
    #[inline(always)]
    unsafe fn free_memory(
        device: sys::VkDevice,
        memory: sys::VkDeviceMemory,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::free_memory(device, memory, _p_allocator)
    }
    #[inline(always)]
    unsafe fn map_memory(
        device: sys::VkDevice,
        memory: sys::VkDeviceMemory,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        _flags: sys::VkMemoryMapFlags,
        pp_data: *mut *mut c_void,
    ) -> sys::VkResult {
        VrooomDriver::map_memory(device, memory, offset, size, _flags, pp_data)
    }
    #[inline(always)]
    unsafe fn unmap_memory(device: sys::VkDevice, memory: sys::VkDeviceMemory) {
        VrooomDriver::unmap_memory(device, memory)
    }
    #[inline(always)]
    unsafe fn map_memory2(
        device: sys::VkDevice,
        p_memory_map_info: *const sys::VkMemoryMapInfo,
        pp_data: *mut *mut c_void,
    ) -> sys::VkResult {
        VrooomDriver::map_memory2(device, p_memory_map_info, pp_data)
    }
    #[inline(always)]
    unsafe fn unmap_memory2(
        device: sys::VkDevice,
        p_memory_unmap_info: *const sys::VkMemoryUnmapInfo,
    ) -> sys::VkResult {
        VrooomDriver::unmap_memory2(device, p_memory_unmap_info)
    }
    #[inline(always)]
    unsafe fn get_device_group_peer_memory_features(
        _device: sys::VkDevice,
        _heap_index: u32,
        _local_device_index: u32,
        _remote_device_index: u32,
        p_peer_memory_features: *mut sys::VkPeerMemoryFeatureFlags,
    ) {
        VrooomDriver::get_device_group_peer_memory_features(_device, _heap_index, _local_device_index, _remote_device_index, p_peer_memory_features)
    }
    #[inline(always)]
    unsafe fn cmd_set_device_mask(_command_buffer: sys::VkCommandBuffer, _device_mask: u32) {
        VrooomDriver::cmd_set_device_mask(_command_buffer, _device_mask)
    }
    #[inline(always)]
    unsafe fn get_physical_device_calibrateable_time_domains_khr(
        _physical_device: sys::VkPhysicalDevice,
        p_time_domain_count: *mut u32,
        p_time_domains: *mut sys::VkTimeDomainKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_calibrateable_time_domains_khr(_physical_device, p_time_domain_count, p_time_domains)
    }
    #[inline(always)]
    unsafe fn get_calibrated_timestamps_khr(
        device: sys::VkDevice,
        timestamp_count: u32,
        p_timestamp_infos: *const sys::VkCalibratedTimestampInfoKHR,
        p_timestamps: *mut u64,
        p_max_deviation: *mut u64,
    ) -> sys::VkResult {
        VrooomDriver::get_calibrated_timestamps_khr(device, timestamp_count, p_timestamp_infos, p_timestamps, p_max_deviation)
    }
    #[inline(always)]
    unsafe fn flush_mapped_memory_ranges(
        device: sys::VkDevice,
        memory_range_count: u32,
        p_memory_ranges: *const sys::VkMappedMemoryRange,
    ) -> sys::VkResult {
        VrooomDriver::flush_mapped_memory_ranges(device, memory_range_count, p_memory_ranges)
    }
    #[inline(always)]
    unsafe fn invalidate_mapped_memory_ranges(
        device: sys::VkDevice,
        memory_range_count: u32,
        p_memory_ranges: *const sys::VkMappedMemoryRange,
    ) -> sys::VkResult {
        VrooomDriver::invalidate_mapped_memory_ranges(device, memory_range_count, p_memory_ranges)
    }
    #[inline(always)]
    unsafe fn create_buffer(
        device: sys::VkDevice,
        p_create_info: *const sys::VkBufferCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_buffer: *mut sys::VkBuffer,
    ) -> sys::VkResult {
        VrooomDriver::create_buffer(device, p_create_info, _p_allocator, p_buffer)
    }
    #[inline(always)]
    unsafe fn destroy_buffer(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_buffer(device, buffer, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_buffer_memory_requirements(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        p_memory_requirements: *mut sys::VkMemoryRequirements,
    ) {
        VrooomDriver::get_buffer_memory_requirements(device, buffer, p_memory_requirements)
    }
    #[inline(always)]
    unsafe fn get_buffer_memory_requirements2(
        device: sys::VkDevice,
        p_info: *const sys::VkBufferMemoryRequirementsInfo2,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        VrooomDriver::get_buffer_memory_requirements2(device, p_info, p_memory_requirements)
    }
    #[inline(always)]
    unsafe fn get_device_buffer_memory_requirements(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceBufferMemoryRequirements,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        VrooomDriver::get_device_buffer_memory_requirements(_device, p_info, p_memory_requirements)
    }
    #[inline(always)]
    unsafe fn bind_buffer_memory(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        memory: sys::VkDeviceMemory,
        memory_offset: sys::VkDeviceSize,
    ) -> sys::VkResult {
        VrooomDriver::bind_buffer_memory(device, buffer, memory, memory_offset)
    }
    #[inline(always)]
    unsafe fn bind_buffer_memory2(
        device: sys::VkDevice,
        bind_info_count: u32,
        p_bind_infos: *const sys::VkBindBufferMemoryInfo,
    ) -> sys::VkResult {
        VrooomDriver::bind_buffer_memory2(device, bind_info_count, p_bind_infos)
    }
    #[inline(always)]
    unsafe fn create_image(
        device: sys::VkDevice,
        p_create_info: *const sys::VkImageCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_image: *mut sys::VkImage,
    ) -> sys::VkResult {
        VrooomDriver::create_image(device, p_create_info, _p_allocator, p_image)
    }
    #[inline(always)]
    unsafe fn destroy_image(
        device: sys::VkDevice,
        image: sys::VkImage,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_image(device, image, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_image_memory_requirements(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_memory_requirements: *mut sys::VkMemoryRequirements,
    ) {
        VrooomDriver::get_image_memory_requirements(device, image, p_memory_requirements)
    }
    #[inline(always)]
    unsafe fn get_image_memory_requirements2(
        device: sys::VkDevice,
        p_info: *const sys::VkImageMemoryRequirementsInfo2,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        VrooomDriver::get_image_memory_requirements2(device, p_info, p_memory_requirements)
    }
    #[inline(always)]
    unsafe fn get_device_image_memory_requirements(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceImageMemoryRequirements,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        VrooomDriver::get_device_image_memory_requirements(_device, p_info, p_memory_requirements)
    }
    #[inline(always)]
    unsafe fn get_device_image_sparse_memory_requirements(
        _device: sys::VkDevice,
        _p_info: *const sys::VkDeviceImageMemoryRequirements,
        p_sparse_memory_requirement_count: *mut u32,
        _p_sparse_memory_requirements: *mut sys::VkSparseImageMemoryRequirements2,
    ) {
        VrooomDriver::get_device_image_sparse_memory_requirements(_device, _p_info, p_sparse_memory_requirement_count, _p_sparse_memory_requirements)
    }
    #[inline(always)]
    unsafe fn get_image_subresource_layout(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_subresource: *const sys::VkImageSubresource,
        p_layout: *mut sys::VkSubresourceLayout,
    ) {
        VrooomDriver::get_image_subresource_layout(device, image, p_subresource, p_layout)
    }
    #[inline(always)]
    unsafe fn get_image_subresource_layout2(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_subresource: *const sys::VkImageSubresource2,
        p_layout: *mut sys::VkSubresourceLayout2,
    ) {
        VrooomDriver::get_image_subresource_layout2(device, image, p_subresource, p_layout)
    }
    #[inline(always)]
    unsafe fn get_device_image_subresource_layout(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceImageSubresourceInfo,
        p_layout: *mut sys::VkSubresourceLayout2,
    ) {
        VrooomDriver::get_device_image_subresource_layout(_device, p_info, p_layout)
    }
    #[inline(always)]
    unsafe fn get_rendering_area_granularity(
        _device: sys::VkDevice,
        _p_rendering_area_info: *const sys::VkRenderingAreaInfo,
        p_granularity: *mut sys::VkExtent2D,
    ) {
        VrooomDriver::get_rendering_area_granularity(_device, _p_rendering_area_info, p_granularity)
    }
    #[inline(always)]
    unsafe fn copy_memory_to_image(
        device: sys::VkDevice,
        p_copy_memory_to_image_info: *const sys::VkCopyMemoryToImageInfo,
    ) -> sys::VkResult {
        VrooomDriver::copy_memory_to_image(device, p_copy_memory_to_image_info)
    }
    #[inline(always)]
    unsafe fn copy_image_to_memory(
        device: sys::VkDevice,
        p_copy_image_to_memory_info: *const sys::VkCopyImageToMemoryInfo,
    ) -> sys::VkResult {
        VrooomDriver::copy_image_to_memory(device, p_copy_image_to_memory_info)
    }
    #[inline(always)]
    unsafe fn copy_image_to_image(
        device: sys::VkDevice,
        p_copy_image_to_image_info: *const sys::VkCopyImageToImageInfo,
    ) -> sys::VkResult {
        VrooomDriver::copy_image_to_image(device, p_copy_image_to_image_info)
    }
    #[inline(always)]
    unsafe fn transition_image_layout(
        _device: sys::VkDevice,
        _transition_count: u32,
        _p_transitions: *const sys::VkHostImageLayoutTransitionInfo,
    ) -> sys::VkResult {
        VrooomDriver::transition_image_layout(_device, _transition_count, _p_transitions)
    }
    #[inline(always)]
    unsafe fn bind_image_memory(
        device: sys::VkDevice,
        image: sys::VkImage,
        memory: sys::VkDeviceMemory,
        memory_offset: sys::VkDeviceSize,
    ) -> sys::VkResult {
        VrooomDriver::bind_image_memory(device, image, memory, memory_offset)
    }
    #[inline(always)]
    unsafe fn bind_image_memory2(
        device: sys::VkDevice,
        bind_info_count: u32,
        p_bind_infos: *const sys::VkBindImageMemoryInfo,
    ) -> sys::VkResult {
        VrooomDriver::bind_image_memory2(device, bind_info_count, p_bind_infos)
    }
    #[inline(always)]
    unsafe fn create_image_view(
        device: sys::VkDevice,
        p_create_info: *const sys::VkImageViewCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_view: *mut sys::VkImageView,
    ) -> sys::VkResult {
        VrooomDriver::create_image_view(device, p_create_info, _p_allocator, p_view)
    }
    #[inline(always)]
    unsafe fn destroy_image_view(
        device: sys::VkDevice,
        image_view: sys::VkImageView,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_image_view(device, image_view, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_buffer_view(
        device: sys::VkDevice,
        p_create_info: *const sys::VkBufferViewCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_view: *mut sys::VkBufferView,
    ) -> sys::VkResult {
        VrooomDriver::create_buffer_view(device, p_create_info, _p_allocator, p_view)
    }
    #[inline(always)]
    unsafe fn destroy_buffer_view(
        device: sys::VkDevice,
        buffer_view: sys::VkBufferView,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_buffer_view(device, buffer_view, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_buffer_device_address(
        device: sys::VkDevice,
        p_info: *const sys::VkBufferDeviceAddressInfo,
    ) -> sys::VkDeviceAddress {
        VrooomDriver::get_buffer_device_address(device, p_info)
    }
    #[inline(always)]
    unsafe fn create_render_pass(
        device: sys::VkDevice,
        p_create_info: *const sys::VkRenderPassCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_render_pass: *mut sys::VkRenderPass,
    ) -> sys::VkResult {
        VrooomDriver::create_render_pass(device, p_create_info, _p_allocator, p_render_pass)
    }
    #[inline(always)]
    unsafe fn create_render_pass2(
        device: sys::VkDevice,
        p_create_info: *const sys::VkRenderPassCreateInfo2,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_render_pass: *mut sys::VkRenderPass,
    ) -> sys::VkResult {
        VrooomDriver::create_render_pass2(device, p_create_info, _p_allocator, p_render_pass)
    }
    #[inline(always)]
    unsafe fn get_render_area_granularity(
        _device: sys::VkDevice,
        _render_pass: sys::VkRenderPass,
        p_granularity: *mut sys::VkExtent2D,
    ) {
        VrooomDriver::get_render_area_granularity(_device, _render_pass, p_granularity)
    }
    #[inline(always)]
    unsafe fn destroy_render_pass(
        device: sys::VkDevice,
        render_pass: sys::VkRenderPass,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_render_pass(device, render_pass, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_framebuffer(
        device: sys::VkDevice,
        p_create_info: *const sys::VkFramebufferCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_framebuffer: *mut sys::VkFramebuffer,
    ) -> sys::VkResult {
        VrooomDriver::create_framebuffer(device, p_create_info, _p_allocator, p_framebuffer)
    }
    #[inline(always)]
    unsafe fn destroy_framebuffer(
        device: sys::VkDevice,
        framebuffer: sys::VkFramebuffer,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_framebuffer(device, framebuffer, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_shader_module(
        device: sys::VkDevice,
        p_create_info: *const sys::VkShaderModuleCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_shader_module: *mut sys::VkShaderModule,
    ) -> sys::VkResult {
        VrooomDriver::create_shader_module(device, p_create_info, _p_allocator, p_shader_module)
    }
    #[inline(always)]
    unsafe fn destroy_shader_module(
        device: sys::VkDevice,
        shader_module: sys::VkShaderModule,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_shader_module(device, shader_module, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_sampler(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSamplerCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_sampler: *mut sys::VkSampler,
    ) -> sys::VkResult {
        VrooomDriver::create_sampler(device, p_create_info, _p_allocator, p_sampler)
    }
    #[inline(always)]
    unsafe fn destroy_sampler(
        device: sys::VkDevice,
        sampler: sys::VkSampler,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_sampler(device, sampler, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_descriptor_set_layout(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorSetLayoutCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_set_layout: *mut sys::VkDescriptorSetLayout,
    ) -> sys::VkResult {
        VrooomDriver::create_descriptor_set_layout(device, p_create_info, _p_allocator, p_set_layout)
    }
    #[inline(always)]
    unsafe fn get_descriptor_set_layout_support(
        _device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorSetLayoutCreateInfo,
        p_support: *mut sys::VkDescriptorSetLayoutSupport,
    ) {
        VrooomDriver::get_descriptor_set_layout_support(_device, p_create_info, p_support)
    }
    #[inline(always)]
    unsafe fn destroy_descriptor_set_layout(
        device: sys::VkDevice,
        descriptor_set_layout: sys::VkDescriptorSetLayout,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_descriptor_set_layout(device, descriptor_set_layout, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_pipeline_layout(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineLayoutCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipeline_layout: *mut sys::VkPipelineLayout,
    ) -> sys::VkResult {
        VrooomDriver::create_pipeline_layout(device, p_create_info, _p_allocator, p_pipeline_layout)
    }
    #[inline(always)]
    unsafe fn destroy_pipeline_layout(
        device: sys::VkDevice,
        pipeline_layout: sys::VkPipelineLayout,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_pipeline_layout(device, pipeline_layout, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_descriptor_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_descriptor_pool: *mut sys::VkDescriptorPool,
    ) -> sys::VkResult {
        VrooomDriver::create_descriptor_pool(device, p_create_info, _p_allocator, p_descriptor_pool)
    }
    #[inline(always)]
    unsafe fn destroy_descriptor_pool(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_descriptor_pool(device, descriptor_pool, _p_allocator)
    }
    #[inline(always)]
    unsafe fn reset_descriptor_pool(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        _flags: sys::VkDescriptorPoolResetFlags,
    ) -> sys::VkResult {
        VrooomDriver::reset_descriptor_pool(device, descriptor_pool, _flags)
    }
    #[inline(always)]
    unsafe fn allocate_descriptor_sets(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkDescriptorSetAllocateInfo,
        p_descriptor_sets: *mut sys::VkDescriptorSet,
    ) -> sys::VkResult {
        VrooomDriver::allocate_descriptor_sets(device, p_allocate_info, p_descriptor_sets)
    }
    #[inline(always)]
    unsafe fn free_descriptor_sets(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        descriptor_set_count: u32,
        p_descriptor_sets: *const sys::VkDescriptorSet,
    ) -> sys::VkResult {
        VrooomDriver::free_descriptor_sets(device, descriptor_pool, descriptor_set_count, p_descriptor_sets)
    }
    #[inline(always)]
    unsafe fn update_descriptor_sets(
        device: sys::VkDevice,
        descriptor_write_count: u32,
        p_descriptor_writes: *const sys::VkWriteDescriptorSet,
        descriptor_copy_count: u32,
        p_descriptor_copies: *const sys::VkCopyDescriptorSet,
    ) {
        VrooomDriver::update_descriptor_sets(device, descriptor_write_count, p_descriptor_writes, descriptor_copy_count, p_descriptor_copies)
    }
    #[inline(always)]
    unsafe fn create_descriptor_update_template(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorUpdateTemplateCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_descriptor_update_template: *mut sys::VkDescriptorUpdateTemplate,
    ) -> sys::VkResult {
        VrooomDriver::create_descriptor_update_template(device, p_create_info, _p_allocator, p_descriptor_update_template)
    }
    #[inline(always)]
    unsafe fn destroy_descriptor_update_template(
        device: sys::VkDevice,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_descriptor_update_template(device, descriptor_update_template, _p_allocator)
    }
    #[inline(always)]
    unsafe fn update_descriptor_set_with_template(
        device: sys::VkDevice,
        descriptor_set: sys::VkDescriptorSet,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        p_data: *const c_void,
    ) {
        VrooomDriver::update_descriptor_set_with_template(device, descriptor_set, descriptor_update_template, p_data)
    }
    #[inline(always)]
    unsafe fn create_pipeline_cache(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineCacheCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipeline_cache: *mut sys::VkPipelineCache,
    ) -> sys::VkResult {
        VrooomDriver::create_pipeline_cache(device, p_create_info, _p_allocator, p_pipeline_cache)
    }
    #[inline(always)]
    unsafe fn destroy_pipeline_cache(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_pipeline_cache(device, pipeline_cache, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_pipeline_cache_data(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        p_data_size: *mut usize,
        p_data: *mut c_void,
    ) -> sys::VkResult {
        VrooomDriver::get_pipeline_cache_data(device, pipeline_cache, p_data_size, p_data)
    }
    #[inline(always)]
    unsafe fn merge_pipeline_caches(
        device: sys::VkDevice,
        dst_cache: sys::VkPipelineCache,
        src_cache_count: u32,
        p_src_caches: *const sys::VkPipelineCache,
    ) -> sys::VkResult {
        VrooomDriver::merge_pipeline_caches(device, dst_cache, src_cache_count, p_src_caches)
    }
    #[inline(always)]
    unsafe fn create_compute_pipelines(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const sys::VkComputePipelineCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipelines: *mut sys::VkPipeline,
    ) -> sys::VkResult {
        VrooomDriver::create_compute_pipelines(device, pipeline_cache, create_info_count, p_create_infos, _p_allocator, p_pipelines)
    }
    #[inline(always)]
    unsafe fn create_graphics_pipelines(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const sys::VkGraphicsPipelineCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipelines: *mut sys::VkPipeline,
    ) -> sys::VkResult {
        VrooomDriver::create_graphics_pipelines(device, pipeline_cache, create_info_count, p_create_infos, _p_allocator, p_pipelines)
    }
    #[inline(always)]
    unsafe fn get_pipeline_key_khr(
        device: sys::VkDevice,
        p_pipeline_create_info: *const sys::VkPipelineCreateInfoKHR,
        p_pipeline_key: *mut sys::VkPipelineBinaryKeyKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_pipeline_key_khr(device, p_pipeline_create_info, p_pipeline_key)
    }
    #[inline(always)]
    unsafe fn create_pipeline_binaries_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineBinaryCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_binaries: *mut sys::VkPipelineBinaryHandlesInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_pipeline_binaries_khr(device, p_create_info, _p_allocator, p_binaries)
    }
    #[inline(always)]
    unsafe fn destroy_pipeline_binary_khr(
        device: sys::VkDevice,
        pipeline_binary: sys::VkPipelineBinaryKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_pipeline_binary_khr(device, pipeline_binary, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_pipeline_binary_data_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkPipelineBinaryDataInfoKHR,
        p_pipeline_binary_key: *mut sys::VkPipelineBinaryKeyKHR,
        p_pipeline_binary_data_size: *mut usize,
        p_pipeline_binary_data: *mut c_void,
    ) -> sys::VkResult {
        VrooomDriver::get_pipeline_binary_data_khr(device, p_info, p_pipeline_binary_key, p_pipeline_binary_data_size, p_pipeline_binary_data)
    }
    #[inline(always)]
    unsafe fn release_captured_pipeline_data_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkReleaseCapturedPipelineDataInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) -> sys::VkResult {
        VrooomDriver::release_captured_pipeline_data_khr(device, p_info, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_device_fault_reports_khr(
        _device: sys::VkDevice,
        timeout: u64,
        p_fault_counts: *mut u32,
        _p_fault_info: *mut sys::VkDeviceFaultInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_device_fault_reports_khr(_device, timeout, p_fault_counts, _p_fault_info)
    }
    #[inline(always)]
    unsafe fn get_device_fault_debug_info_khr(
        _device: sys::VkDevice,
        p_debug_info: *mut sys::VkDeviceFaultDebugInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_device_fault_debug_info_khr(_device, p_debug_info)
    }
    #[inline(always)]
    unsafe fn get_device_fault_info_ext(
        _device: sys::VkDevice,
        p_fault_counts: *mut sys::VkDeviceFaultCountsEXT,
        p_fault_info: *mut sys::VkDeviceFaultInfoEXT,
    ) -> sys::VkResult {
        VrooomDriver::get_device_fault_info_ext(_device, p_fault_counts, p_fault_info)
    }
    #[inline(always)]
    unsafe fn destroy_pipeline(
        device: sys::VkDevice,
        pipeline: sys::VkPipeline,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_pipeline(device, pipeline, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_pipeline_executable_properties_khr(
        device: sys::VkDevice,
        p_pipeline_info: *const sys::VkPipelineInfoKHR,
        p_executable_count: *mut u32,
        p_properties: *mut sys::VkPipelineExecutablePropertiesKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_pipeline_executable_properties_khr(device, p_pipeline_info, p_executable_count, p_properties)
    }
    #[inline(always)]
    unsafe fn get_pipeline_executable_statistics_khr(
        device: sys::VkDevice,
        p_executable_info: *const sys::VkPipelineExecutableInfoKHR,
        p_statistic_count: *mut u32,
        p_statistics: *mut sys::VkPipelineExecutableStatisticKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_pipeline_executable_statistics_khr(device, p_executable_info, p_statistic_count, p_statistics)
    }
    #[inline(always)]
    unsafe fn get_pipeline_executable_internal_representations_khr(
        device: sys::VkDevice,
        p_executable_info: *const sys::VkPipelineExecutableInfoKHR,
        p_internal_representation_count: *mut u32,
        p_internal_representations: *mut sys::VkPipelineExecutableInternalRepresentationKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_pipeline_executable_internal_representations_khr(device, p_executable_info, p_internal_representation_count, p_internal_representations)
    }
    #[inline(always)]
    unsafe fn create_command_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkCommandPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_command_pool: *mut sys::VkCommandPool,
    ) -> sys::VkResult {
        VrooomDriver::create_command_pool(device, p_create_info, _p_allocator, p_command_pool)
    }
    #[inline(always)]
    unsafe fn destroy_command_pool(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_command_pool(device, command_pool, _p_allocator)
    }
    #[inline(always)]
    unsafe fn reset_command_pool(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        _flags: sys::VkCommandPoolResetFlags,
    ) -> sys::VkResult {
        VrooomDriver::reset_command_pool(device, command_pool, _flags)
    }
    #[inline(always)]
    unsafe fn allocate_command_buffers(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkCommandBufferAllocateInfo,
        p_command_buffers: *mut sys::VkCommandBuffer,
    ) -> sys::VkResult {
        VrooomDriver::allocate_command_buffers(device, p_allocate_info, p_command_buffers)
    }
    #[inline(always)]
    unsafe fn free_command_buffers(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        command_buffer_count: u32,
        p_command_buffers: *const sys::VkCommandBuffer,
    ) {
        VrooomDriver::free_command_buffers(device, command_pool, command_buffer_count, p_command_buffers)
    }
    #[inline(always)]
    unsafe fn reset_command_buffer(
        command_buffer: sys::VkCommandBuffer,
        _flags: sys::VkCommandBufferResetFlags,
    ) -> sys::VkResult {
        VrooomDriver::reset_command_buffer(command_buffer, _flags)
    }
    #[inline(always)]
    unsafe fn begin_command_buffer(
        command_buffer: sys::VkCommandBuffer,
        _p_begin_info: *const sys::VkCommandBufferBeginInfo,
    ) -> sys::VkResult {
        VrooomDriver::begin_command_buffer(command_buffer, _p_begin_info)
    }
    #[inline(always)]
    unsafe fn end_command_buffer(command_buffer: sys::VkCommandBuffer) -> sys::VkResult {
        VrooomDriver::end_command_buffer(command_buffer)
    }
    #[inline(always)]
    unsafe fn cmd_bind_pipeline(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        pipeline: sys::VkPipeline,
    ) {
        VrooomDriver::cmd_bind_pipeline(command_buffer, pipeline_bind_point, pipeline)
    }
    #[inline(always)]
    unsafe fn cmd_bind_descriptor_sets(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        _layout: sys::VkPipelineLayout,
        first_set: u32,
        descriptor_set_count: u32,
        p_descriptor_sets: *const sys::VkDescriptorSet,
        dynamic_offset_count: u32,
        p_dynamic_offsets: *const u32,
    ) {
        VrooomDriver::cmd_bind_descriptor_sets(command_buffer, pipeline_bind_point, _layout, first_set, descriptor_set_count, p_descriptor_sets, dynamic_offset_count, p_dynamic_offsets)
    }
    #[inline(always)]
    unsafe fn cmd_push_constants(
        command_buffer: sys::VkCommandBuffer,
        _layout: sys::VkPipelineLayout,
        stage_flags: sys::VkShaderStageFlags,
        offset: u32,
        size: u32,
        p_values: *const c_void,
    ) {
        VrooomDriver::cmd_push_constants(command_buffer, _layout, stage_flags, offset, size, p_values)
    }
    #[inline(always)]
    unsafe fn cmd_bind_descriptor_sets2(
        command_buffer: sys::VkCommandBuffer,
        p_bind_descriptor_sets_info: *const sys::VkBindDescriptorSetsInfo,
    ) {
        VrooomDriver::cmd_bind_descriptor_sets2(command_buffer, p_bind_descriptor_sets_info)
    }
    #[inline(always)]
    unsafe fn cmd_push_constants2(
        command_buffer: sys::VkCommandBuffer,
        p_push_constants_info: *const sys::VkPushConstantsInfo,
    ) {
        VrooomDriver::cmd_push_constants2(command_buffer, p_push_constants_info)
    }
    #[inline(always)]
    unsafe fn cmd_push_descriptor_set(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        layout: sys::VkPipelineLayout,
        set: u32,
        descriptor_write_count: u32,
        p_descriptor_writes: *const sys::VkWriteDescriptorSet,
    ) {
        VrooomDriver::cmd_push_descriptor_set(command_buffer, pipeline_bind_point, layout, set, descriptor_write_count, p_descriptor_writes)
    }
    #[inline(always)]
    unsafe fn cmd_push_descriptor_set2(
        command_buffer: sys::VkCommandBuffer,
        p_push_descriptor_set_info: *const sys::VkPushDescriptorSetInfo,
    ) {
        VrooomDriver::cmd_push_descriptor_set2(command_buffer, p_push_descriptor_set_info)
    }
    #[inline(always)]
    unsafe fn cmd_push_descriptor_set_with_template(
        command_buffer: sys::VkCommandBuffer,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        layout: sys::VkPipelineLayout,
        set: u32,
        p_data: *const c_void,
    ) {
        VrooomDriver::cmd_push_descriptor_set_with_template(command_buffer, descriptor_update_template, layout, set, p_data)
    }
    #[inline(always)]
    unsafe fn cmd_push_descriptor_set_with_template2(
        command_buffer: sys::VkCommandBuffer,
        p_push_descriptor_set_with_template_info: *const sys::VkPushDescriptorSetWithTemplateInfo,
    ) {
        VrooomDriver::cmd_push_descriptor_set_with_template2(command_buffer, p_push_descriptor_set_with_template_info)
    }
    #[inline(always)]
    unsafe fn cmd_pipeline_barrier(
        command_buffer: sys::VkCommandBuffer,
        src_stage_mask: sys::VkPipelineStageFlags,
        dst_stage_mask: sys::VkPipelineStageFlags,
        _dependency_flags: sys::VkDependencyFlags,
        _memory_barrier_count: u32,
        _p_memory_barriers: *const sys::VkMemoryBarrier,
        _buffer_memory_barrier_count: u32,
        _p_buffer_memory_barriers: *const sys::VkBufferMemoryBarrier,
        image_memory_barrier_count: u32,
        p_image_memory_barriers: *const sys::VkImageMemoryBarrier,
    ) {
        VrooomDriver::cmd_pipeline_barrier(command_buffer, src_stage_mask, dst_stage_mask, _dependency_flags, _memory_barrier_count, _p_memory_barriers, _buffer_memory_barrier_count, _p_buffer_memory_barriers, image_memory_barrier_count, p_image_memory_barriers)
    }
    #[inline(always)]
    unsafe fn cmd_pipeline_barrier2(
        command_buffer: sys::VkCommandBuffer,
        p_dependency_info: *const sys::VkDependencyInfo,
    ) {
        VrooomDriver::cmd_pipeline_barrier2(command_buffer, p_dependency_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_buffer(
        command_buffer: sys::VkCommandBuffer,
        src_buffer: sys::VkBuffer,
        dst_buffer: sys::VkBuffer,
        region_count: u32,
        p_regions: *const sys::VkBufferCopy,
    ) {
        VrooomDriver::cmd_copy_buffer(command_buffer, src_buffer, dst_buffer, region_count, p_regions)
    }
    #[inline(always)]
    unsafe fn cmd_copy_buffer2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_buffer_info: *const sys::VkCopyBufferInfo2,
    ) {
        VrooomDriver::cmd_copy_buffer2(command_buffer, p_copy_buffer_info)
    }
    #[inline(always)]
    unsafe fn cmd_fill_buffer(
        command_buffer: sys::VkCommandBuffer,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        data: u32,
    ) {
        VrooomDriver::cmd_fill_buffer(command_buffer, dst_buffer, dst_offset, size, data)
    }
    #[inline(always)]
    unsafe fn cmd_draw(
        command_buffer: sys::VkCommandBuffer,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        VrooomDriver::cmd_draw(command_buffer, vertex_count, instance_count, first_vertex, first_instance)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indexed(
        command_buffer: sys::VkCommandBuffer,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        VrooomDriver::cmd_draw_indexed(command_buffer, index_count, instance_count, first_index, vertex_offset, first_instance)
    }
    #[inline(always)]
    unsafe fn cmd_begin_render_pass(
        command_buffer: sys::VkCommandBuffer,
        p_render_pass_begin: *const sys::VkRenderPassBeginInfo,
        _contents: sys::VkSubpassContents,
    ) {
        VrooomDriver::cmd_begin_render_pass(command_buffer, p_render_pass_begin, _contents)
    }
    #[inline(always)]
    unsafe fn cmd_begin_render_pass2(
        command_buffer: sys::VkCommandBuffer,
        p_render_pass_begin: *const sys::VkRenderPassBeginInfo,
        _p_subpass_begin_info: *const sys::VkSubpassBeginInfo,
    ) {
        VrooomDriver::cmd_begin_render_pass2(command_buffer, p_render_pass_begin, _p_subpass_begin_info)
    }
    #[inline(always)]
    unsafe fn cmd_next_subpass(
        command_buffer: sys::VkCommandBuffer,
        _contents: sys::VkSubpassContents,
    ) {
        VrooomDriver::cmd_next_subpass(command_buffer, _contents)
    }
    #[inline(always)]
    unsafe fn cmd_next_subpass2(
        command_buffer: sys::VkCommandBuffer,
        _p_subpass_begin_info: *const sys::VkSubpassBeginInfo,
        _p_subpass_end_info: *const sys::VkSubpassEndInfo,
    ) {
        VrooomDriver::cmd_next_subpass2(command_buffer, _p_subpass_begin_info, _p_subpass_end_info)
    }
    #[inline(always)]
    unsafe fn cmd_end_render_pass(command_buffer: sys::VkCommandBuffer) {
        VrooomDriver::cmd_end_render_pass(command_buffer)
    }
    #[inline(always)]
    unsafe fn cmd_end_render_pass2(
        command_buffer: sys::VkCommandBuffer,
        _p_subpass_end_info: *const sys::VkSubpassEndInfo,
    ) {
        VrooomDriver::cmd_end_render_pass2(command_buffer, _p_subpass_end_info)
    }
    #[inline(always)]
    unsafe fn cmd_begin_rendering(
        command_buffer: sys::VkCommandBuffer,
        p_rendering_info: *const sys::VkRenderingInfo,
    ) {
        VrooomDriver::cmd_begin_rendering(command_buffer, p_rendering_info)
    }
    #[inline(always)]
    unsafe fn cmd_end_rendering(command_buffer: sys::VkCommandBuffer) {
        VrooomDriver::cmd_end_rendering(command_buffer)
    }
    #[inline(always)]
    unsafe fn cmd_end_rendering2_khr(
        command_buffer: sys::VkCommandBuffer,
        _p_rendering_end_info: *const sys::VkRenderingEndInfoKHR,
    ) {
        VrooomDriver::cmd_end_rendering2_khr(command_buffer, _p_rendering_end_info)
    }
    #[inline(always)]
    unsafe fn cmd_set_viewport(
        command_buffer: sys::VkCommandBuffer,
        _first_viewport: u32,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
    ) {
        VrooomDriver::cmd_set_viewport(command_buffer, _first_viewport, viewport_count, p_viewports)
    }
    #[inline(always)]
    unsafe fn cmd_set_scissor(
        command_buffer: sys::VkCommandBuffer,
        _first_scissor: u32,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
    ) {
        VrooomDriver::cmd_set_scissor(command_buffer, _first_scissor, scissor_count, p_scissors)
    }
    #[inline(always)]
    unsafe fn cmd_set_cull_mode(
        command_buffer: sys::VkCommandBuffer,
        cull_mode: sys::VkCullModeFlags,
    ) {
        VrooomDriver::cmd_set_cull_mode(command_buffer, cull_mode)
    }
    #[inline(always)]
    unsafe fn cmd_set_front_face(
        command_buffer: sys::VkCommandBuffer,
        front_face: sys::VkFrontFace,
    ) {
        VrooomDriver::cmd_set_front_face(command_buffer, front_face)
    }
    #[inline(always)]
    unsafe fn cmd_set_blend_constants(
        command_buffer: sys::VkCommandBuffer,
        blend_constants: *const f32,
    ) {
        VrooomDriver::cmd_set_blend_constants(command_buffer, blend_constants)
    }
    #[inline(always)]
    unsafe fn cmd_set_line_width(command_buffer: sys::VkCommandBuffer, line_width: f32) {
        VrooomDriver::cmd_set_line_width(command_buffer, line_width)
    }
    #[inline(always)]
    unsafe fn cmd_set_line_stipple(
        command_buffer: sys::VkCommandBuffer,
        line_stipple_factor: u32,
        line_stipple_pattern: u16,
    ) {
        VrooomDriver::cmd_set_line_stipple(command_buffer, line_stipple_factor, line_stipple_pattern)
    }
    #[inline(always)]
    unsafe fn cmd_set_line_stipple_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        stippled_line_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_line_stipple_enable_ext(command_buffer, stippled_line_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_rendering_attachment_locations(
        command_buffer: sys::VkCommandBuffer,
        p_location_info: *const sys::VkRenderingAttachmentLocationInfo,
    ) {
        VrooomDriver::cmd_set_rendering_attachment_locations(command_buffer, p_location_info)
    }
    #[inline(always)]
    unsafe fn cmd_set_rendering_input_attachment_indices(
        command_buffer: sys::VkCommandBuffer,
        _p_input_attachment_index_info: *const sys::VkRenderingInputAttachmentIndexInfo,
    ) {
        VrooomDriver::cmd_set_rendering_input_attachment_indices(command_buffer, _p_input_attachment_index_info)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_bias(
        command_buffer: sys::VkCommandBuffer,
        depth_bias_constant_factor: f32,
        depth_bias_clamp: f32,
        depth_bias_slope_factor: f32,
    ) {
        VrooomDriver::cmd_set_depth_bias(command_buffer, depth_bias_constant_factor, depth_bias_clamp, depth_bias_slope_factor)
    }
    #[inline(always)]
    unsafe fn cmd_set_stencil_compare_mask(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        compare_mask: u32,
    ) {
        VrooomDriver::cmd_set_stencil_compare_mask(command_buffer, face_mask, compare_mask)
    }
    #[inline(always)]
    unsafe fn cmd_set_stencil_write_mask(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        write_mask: u32,
    ) {
        VrooomDriver::cmd_set_stencil_write_mask(command_buffer, face_mask, write_mask)
    }
    #[inline(always)]
    unsafe fn cmd_set_stencil_reference(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        reference: u32,
    ) {
        VrooomDriver::cmd_set_stencil_reference(command_buffer, face_mask, reference)
    }
    #[inline(always)]
    unsafe fn cmd_set_primitive_topology(
        command_buffer: sys::VkCommandBuffer,
        primitive_topology: sys::VkPrimitiveTopology,
    ) {
        VrooomDriver::cmd_set_primitive_topology(command_buffer, primitive_topology)
    }
    #[inline(always)]
    unsafe fn cmd_set_viewport_with_count(
        command_buffer: sys::VkCommandBuffer,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
    ) {
        VrooomDriver::cmd_set_viewport_with_count(command_buffer, viewport_count, p_viewports)
    }
    #[inline(always)]
    unsafe fn cmd_set_scissor_with_count(
        command_buffer: sys::VkCommandBuffer,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
    ) {
        VrooomDriver::cmd_set_scissor_with_count(command_buffer, scissor_count, p_scissors)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_test_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_test_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_depth_test_enable(command_buffer, depth_test_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_write_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_write_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_depth_write_enable(command_buffer, depth_write_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_compare_op(
        command_buffer: sys::VkCommandBuffer,
        depth_compare_op: sys::VkCompareOp,
    ) {
        VrooomDriver::cmd_set_depth_compare_op(command_buffer, depth_compare_op)
    }
    #[inline(always)]
    unsafe fn cmd_set_stencil_test_enable(
        command_buffer: sys::VkCommandBuffer,
        stencil_test_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_stencil_test_enable(command_buffer, stencil_test_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_stencil_op(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        fail_op: sys::VkStencilOp,
        pass_op: sys::VkStencilOp,
        depth_fail_op: sys::VkStencilOp,
        compare_op: sys::VkCompareOp,
    ) {
        VrooomDriver::cmd_set_stencil_op(command_buffer, face_mask, fail_op, pass_op, depth_fail_op, compare_op)
    }
    #[inline(always)]
    unsafe fn cmd_set_rasterizer_discard_enable(
        command_buffer: sys::VkCommandBuffer,
        rasterizer_discard_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_rasterizer_discard_enable(command_buffer, rasterizer_discard_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_bias_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_bias_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_depth_bias_enable(command_buffer, depth_bias_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_primitive_restart_enable(
        command_buffer: sys::VkCommandBuffer,
        primitive_restart_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_primitive_restart_enable(command_buffer, primitive_restart_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_bounds(
        command_buffer: sys::VkCommandBuffer,
        min_depth_bounds: f32,
        max_depth_bounds: f32,
    ) {
        VrooomDriver::cmd_set_depth_bounds(command_buffer, min_depth_bounds, max_depth_bounds)
    }
    #[inline(always)]
    unsafe fn cmd_set_depth_bounds_test_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_bounds_test_enable: sys::VkBool32,
    ) {
        VrooomDriver::cmd_set_depth_bounds_test_enable(command_buffer, depth_bounds_test_enable)
    }
    #[inline(always)]
    unsafe fn cmd_set_logic_op_ext(
        command_buffer: sys::VkCommandBuffer,
        logic_op: sys::VkLogicOp,
    ) {
        VrooomDriver::cmd_set_logic_op_ext(command_buffer, logic_op)
    }
    #[inline(always)]
    unsafe fn cmd_set_patch_control_points_ext(
        command_buffer: sys::VkCommandBuffer,
        patch_control_points: u32,
    ) {
        VrooomDriver::cmd_set_patch_control_points_ext(command_buffer, patch_control_points)
    }
    #[inline(always)]
    unsafe fn cmd_set_vertex_input_ext(
        command_buffer: sys::VkCommandBuffer,
        vertex_binding_description_count: u32,
        p_vertex_binding_descriptions: *const sys::VkVertexInputBindingDescription2EXT,
        vertex_attribute_description_count: u32,
        p_vertex_attribute_descriptions: *const sys::VkVertexInputAttributeDescription2EXT,
    ) {
        VrooomDriver::cmd_set_vertex_input_ext(command_buffer, vertex_binding_description_count, p_vertex_binding_descriptions, vertex_attribute_description_count, p_vertex_attribute_descriptions)
    }
    #[inline(always)]
    unsafe fn cmd_bind_vertex_buffers2(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
        p_sizes: *const sys::VkDeviceSize,
        p_strides: *const sys::VkDeviceSize,
    ) {
        VrooomDriver::cmd_bind_vertex_buffers2(command_buffer, first_binding, binding_count, p_buffers, p_offsets, p_sizes, p_strides)
    }
    #[inline(always)]
    unsafe fn cmd_bind_vertex_buffers(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
    ) {
        VrooomDriver::cmd_bind_vertex_buffers(command_buffer, first_binding, binding_count, p_buffers, p_offsets)
    }
    #[inline(always)]
    unsafe fn cmd_bind_index_buffer(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        index_type: sys::VkIndexType,
    ) {
        VrooomDriver::cmd_bind_index_buffer(command_buffer, buffer, offset, index_type)
    }
    #[inline(always)]
    unsafe fn cmd_bind_index_buffer2(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        index_type: sys::VkIndexType,
    ) {
        VrooomDriver::cmd_bind_index_buffer2(command_buffer, buffer, offset, size, index_type)
    }
    #[inline(always)]
    unsafe fn cmd_copy_image_to_buffer(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_buffer: sys::VkBuffer,
        region_count: u32,
        p_regions: *const sys::VkBufferImageCopy,
    ) {
        VrooomDriver::cmd_copy_image_to_buffer(command_buffer, src_image, _src_image_layout, dst_buffer, region_count, p_regions)
    }
    #[inline(always)]
    unsafe fn cmd_copy_image_to_buffer2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_image_to_buffer_info: *const sys::VkCopyImageToBufferInfo2,
    ) {
        VrooomDriver::cmd_copy_image_to_buffer2(command_buffer, p_copy_image_to_buffer_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_buffer_to_image(
        command_buffer: sys::VkCommandBuffer,
        src_buffer: sys::VkBuffer,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkBufferImageCopy,
    ) {
        VrooomDriver::cmd_copy_buffer_to_image(command_buffer, src_buffer, dst_image, _dst_image_layout, region_count, p_regions)
    }
    #[inline(always)]
    unsafe fn cmd_copy_buffer_to_image2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_buffer_to_image_info: *const sys::VkCopyBufferToImageInfo2,
    ) {
        VrooomDriver::cmd_copy_buffer_to_image2(command_buffer, p_copy_buffer_to_image_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageCopy,
    ) {
        VrooomDriver::cmd_copy_image(command_buffer, src_image, _src_image_layout, dst_image, _dst_image_layout, region_count, p_regions)
    }
    #[inline(always)]
    unsafe fn cmd_copy_image2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_image_info: *const sys::VkCopyImageInfo2,
    ) {
        VrooomDriver::cmd_copy_image2(command_buffer, p_copy_image_info)
    }
    #[inline(always)]
    unsafe fn cmd_blit_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageBlit,
        filter: sys::VkFilter,
    ) {
        VrooomDriver::cmd_blit_image(command_buffer, src_image, _src_image_layout, dst_image, _dst_image_layout, region_count, p_regions, filter)
    }
    #[inline(always)]
    unsafe fn cmd_blit_image2(
        command_buffer: sys::VkCommandBuffer,
        p_blit_image_info: *const sys::VkBlitImageInfo2,
    ) {
        VrooomDriver::cmd_blit_image2(command_buffer, p_blit_image_info)
    }
    #[inline(always)]
    unsafe fn cmd_resolve_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageResolve,
    ) {
        VrooomDriver::cmd_resolve_image(command_buffer, src_image, _src_image_layout, dst_image, _dst_image_layout, region_count, p_regions)
    }
    #[inline(always)]
    unsafe fn cmd_resolve_image2(
        command_buffer: sys::VkCommandBuffer,
        p_resolve_image_info: *const sys::VkResolveImageInfo2,
    ) {
        VrooomDriver::cmd_resolve_image2(command_buffer, p_resolve_image_info)
    }
    #[inline(always)]
    unsafe fn cmd_set_sample_locations_ext(
        command_buffer: sys::VkCommandBuffer,
        p_sample_locations_info: *const sys::VkSampleLocationsInfoEXT,
    ) {
        VrooomDriver::cmd_set_sample_locations_ext(command_buffer, p_sample_locations_info)
    }
    #[inline(always)]
    unsafe fn cmd_update_buffer(
        command_buffer: sys::VkCommandBuffer,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        data_size: sys::VkDeviceSize,
        p_data: *const c_void,
    ) {
        VrooomDriver::cmd_update_buffer(command_buffer, dst_buffer, dst_offset, data_size, p_data)
    }
    #[inline(always)]
    unsafe fn cmd_clear_color_image(
        command_buffer: sys::VkCommandBuffer,
        image: sys::VkImage,
        _image_layout: sys::VkImageLayout,
        p_color: *const sys::VkClearColorValue,
        range_count: u32,
        p_ranges: *const sys::VkImageSubresourceRange,
    ) {
        VrooomDriver::cmd_clear_color_image(command_buffer, image, _image_layout, p_color, range_count, p_ranges)
    }
    #[inline(always)]
    unsafe fn cmd_clear_depth_stencil_image(
        command_buffer: sys::VkCommandBuffer,
        image: sys::VkImage,
        _image_layout: sys::VkImageLayout,
        p_depth_stencil: *const sys::VkClearDepthStencilValue,
        range_count: u32,
        p_ranges: *const sys::VkImageSubresourceRange,
    ) {
        VrooomDriver::cmd_clear_depth_stencil_image(command_buffer, image, _image_layout, p_depth_stencil, range_count, p_ranges)
    }
    #[inline(always)]
    unsafe fn cmd_clear_attachments(
        command_buffer: sys::VkCommandBuffer,
        attachment_count: u32,
        p_attachments: *const sys::VkClearAttachment,
        rect_count: u32,
        p_rects: *const sys::VkClearRect,
    ) {
        VrooomDriver::cmd_clear_attachments(command_buffer, attachment_count, p_attachments, rect_count, p_rects)
    }
    #[inline(always)]
    unsafe fn cmd_dispatch(
        command_buffer: sys::VkCommandBuffer,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        VrooomDriver::cmd_dispatch(command_buffer, group_count_x, group_count_y, group_count_z)
    }
    #[inline(always)]
    unsafe fn cmd_dispatch_base(
        command_buffer: sys::VkCommandBuffer,
        base_group_x: u32,
        base_group_y: u32,
        base_group_z: u32,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        VrooomDriver::cmd_dispatch_base(command_buffer, base_group_x, base_group_y, base_group_z, group_count_x, group_count_y, group_count_z)
    }
    #[inline(always)]
    unsafe fn cmd_dispatch_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
    ) {
        VrooomDriver::cmd_dispatch_indirect(command_buffer, buffer, offset)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        VrooomDriver::cmd_draw_indirect(command_buffer, buffer, offset, draw_count, stride)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indexed_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        VrooomDriver::cmd_draw_indexed_indirect(command_buffer, buffer, offset, draw_count, stride)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indirect_count(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        count_buffer: sys::VkBuffer,
        count_buffer_offset: sys::VkDeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        VrooomDriver::cmd_draw_indirect_count(command_buffer, buffer, offset, count_buffer, count_buffer_offset, max_draw_count, stride)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indexed_indirect_count(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        count_buffer: sys::VkBuffer,
        count_buffer_offset: sys::VkDeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        VrooomDriver::cmd_draw_indexed_indirect_count(command_buffer, buffer, offset, count_buffer, count_buffer_offset, max_draw_count, stride)
    }
    #[inline(always)]
    unsafe fn cmd_execute_commands(
        command_buffer: sys::VkCommandBuffer,
        command_buffer_count: u32,
        p_command_buffers: *const sys::VkCommandBuffer,
    ) {
        VrooomDriver::cmd_execute_commands(command_buffer, command_buffer_count, p_command_buffers)
    }
    #[inline(always)]
    unsafe fn create_query_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkQueryPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_query_pool: *mut sys::VkQueryPool,
    ) -> sys::VkResult {
        VrooomDriver::create_query_pool(device, p_create_info, _p_allocator, p_query_pool)
    }
    #[inline(always)]
    unsafe fn destroy_query_pool(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_query_pool(device, query_pool, _p_allocator)
    }
    #[inline(always)]
    unsafe fn reset_query_pool(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        VrooomDriver::reset_query_pool(device, query_pool, first_query, query_count)
    }
    #[inline(always)]
    unsafe fn get_query_pool_results(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        data_size: usize,
        p_data: *mut c_void,
        stride: sys::VkDeviceSize,
        flags: sys::VkQueryResultFlags,
    ) -> sys::VkResult {
        VrooomDriver::get_query_pool_results(device, query_pool, first_query, query_count, data_size, p_data, stride, flags)
    }
    #[inline(always)]
    unsafe fn cmd_reset_query_pool(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        VrooomDriver::cmd_reset_query_pool(command_buffer, query_pool, first_query, query_count)
    }
    #[inline(always)]
    unsafe fn cmd_begin_query(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        flags: sys::VkQueryControlFlags,
    ) {
        VrooomDriver::cmd_begin_query(command_buffer, query_pool, query, flags)
    }
    #[inline(always)]
    unsafe fn cmd_end_query(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        VrooomDriver::cmd_end_query(command_buffer, query_pool, query)
    }
    #[inline(always)]
    unsafe fn cmd_begin_query_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        flags: sys::VkQueryControlFlags,
        index: u32,
    ) {
        VrooomDriver::cmd_begin_query_indexed_ext(command_buffer, query_pool, query, flags, index)
    }
    #[inline(always)]
    unsafe fn cmd_end_query_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        index: u32,
    ) {
        VrooomDriver::cmd_end_query_indexed_ext(command_buffer, query_pool, query, index)
    }
    #[inline(always)]
    unsafe fn cmd_write_timestamp(
        command_buffer: sys::VkCommandBuffer,
        _pipeline_stage: sys::VkPipelineStageFlagBits,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        VrooomDriver::cmd_write_timestamp(command_buffer, _pipeline_stage, query_pool, query)
    }
    #[inline(always)]
    unsafe fn cmd_write_timestamp2(
        command_buffer: sys::VkCommandBuffer,
        _stage: sys::VkPipelineStageFlags2,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        VrooomDriver::cmd_write_timestamp2(command_buffer, _stage, query_pool, query)
    }
    #[inline(always)]
    unsafe fn cmd_copy_query_pool_results(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        stride: sys::VkDeviceSize,
        flags: sys::VkQueryResultFlags,
    ) {
        VrooomDriver::cmd_copy_query_pool_results(command_buffer, query_pool, first_query, query_count, dst_buffer, dst_offset, stride, flags)
    }
    #[inline(always)]
    unsafe fn cmd_bind_index_buffer3_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkBindIndexBuffer3InfoKHR,
    ) {
        VrooomDriver::cmd_bind_index_buffer3_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_bind_vertex_buffers3_khr(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_binding_infos: *const sys::VkBindVertexBuffer3InfoKHR,
    ) {
        VrooomDriver::cmd_bind_vertex_buffers3_khr(command_buffer, first_binding, binding_count, p_binding_infos)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirect2InfoKHR,
    ) {
        VrooomDriver::cmd_draw_indirect2_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indexed_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirect2InfoKHR,
    ) {
        VrooomDriver::cmd_draw_indexed_indirect2_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indirect_count2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirectCount2InfoKHR,
    ) {
        VrooomDriver::cmd_draw_indirect_count2_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indexed_indirect_count2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirectCount2InfoKHR,
    ) {
        VrooomDriver::cmd_draw_indexed_indirect_count2_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_dispatch_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDispatchIndirect2InfoKHR,
    ) {
        VrooomDriver::cmd_dispatch_indirect2_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryInfoKHR,
    ) {
        VrooomDriver::cmd_copy_memory_khr(command_buffer, p_copy_memory_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_memory_to_image_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryImageInfoKHR,
    ) {
        VrooomDriver::cmd_copy_memory_to_image_khr(command_buffer, p_copy_memory_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_image_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryImageInfoKHR,
    ) {
        VrooomDriver::cmd_copy_image_to_memory_khr(command_buffer, p_copy_memory_info)
    }
    #[inline(always)]
    unsafe fn cmd_update_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_dst_range: *const sys::VkDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        data_size: sys::VkDeviceSize,
        p_data: *const c_void,
    ) {
        VrooomDriver::cmd_update_memory_khr(command_buffer, p_dst_range, _dst_flags, data_size, p_data)
    }
    #[inline(always)]
    unsafe fn cmd_fill_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_dst_range: *const sys::VkDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        data: u32,
    ) {
        VrooomDriver::cmd_fill_memory_khr(command_buffer, p_dst_range, _dst_flags, data)
    }
    #[inline(always)]
    unsafe fn cmd_copy_query_pool_results_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        p_dst_range: *const sys::VkStridedDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        query_result_flags: sys::VkQueryResultFlags,
    ) {
        VrooomDriver::cmd_copy_query_pool_results_to_memory_khr(command_buffer, query_pool, first_query, query_count, p_dst_range, _dst_flags, query_result_flags)
    }
    #[inline(always)]
    unsafe fn cmd_bind_transform_feedback_buffers_ext(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
        p_sizes: *const sys::VkDeviceSize,
    ) {
        VrooomDriver::cmd_bind_transform_feedback_buffers_ext(command_buffer, first_binding, binding_count, p_buffers, p_offsets, p_sizes)
    }
    #[inline(always)]
    unsafe fn cmd_bind_transform_feedback_buffers2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_binding_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        VrooomDriver::cmd_bind_transform_feedback_buffers2_ext(command_buffer, first_binding, binding_count, p_binding_infos)
    }
    #[inline(always)]
    unsafe fn cmd_begin_transform_feedback_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const sys::VkBuffer,
        p_counter_buffer_offsets: *const sys::VkDeviceSize,
    ) {
        VrooomDriver::cmd_begin_transform_feedback_ext(command_buffer, first_counter_buffer, counter_buffer_count, p_counter_buffers, p_counter_buffer_offsets)
    }
    #[inline(always)]
    unsafe fn cmd_begin_transform_feedback2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_range: u32,
        counter_range_count: u32,
        p_counter_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        VrooomDriver::cmd_begin_transform_feedback2_ext(command_buffer, first_counter_range, counter_range_count, p_counter_infos)
    }
    #[inline(always)]
    unsafe fn cmd_end_transform_feedback_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const sys::VkBuffer,
        p_counter_buffer_offsets: *const sys::VkDeviceSize,
    ) {
        VrooomDriver::cmd_end_transform_feedback_ext(command_buffer, first_counter_buffer, counter_buffer_count, p_counter_buffers, p_counter_buffer_offsets)
    }
    #[inline(always)]
    unsafe fn cmd_end_transform_feedback2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_range: u32,
        counter_range_count: u32,
        p_counter_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        VrooomDriver::cmd_end_transform_feedback2_ext(command_buffer, first_counter_range, counter_range_count, p_counter_infos)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indirect_byte_count_ext(
        command_buffer: sys::VkCommandBuffer,
        instance_count: u32,
        first_instance: u32,
        counter_buffer: sys::VkBuffer,
        counter_buffer_offset: sys::VkDeviceSize,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        VrooomDriver::cmd_draw_indirect_byte_count_ext(command_buffer, instance_count, first_instance, counter_buffer, counter_buffer_offset, counter_offset, vertex_stride)
    }
    #[inline(always)]
    unsafe fn cmd_draw_indirect_byte_count2_ext(
        command_buffer: sys::VkCommandBuffer,
        instance_count: u32,
        first_instance: u32,
        p_counter_info: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        VrooomDriver::cmd_draw_indirect_byte_count2_ext(command_buffer, instance_count, first_instance, p_counter_info, counter_offset, vertex_stride)
    }
    #[inline(always)]
    unsafe fn create_event(
        device: sys::VkDevice,
        _p_create_info: *const sys::VkEventCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_event: *mut sys::VkEvent,
    ) -> sys::VkResult {
        VrooomDriver::create_event(device, _p_create_info, _p_allocator, p_event)
    }
    #[inline(always)]
    unsafe fn destroy_event(
        device: sys::VkDevice,
        event: sys::VkEvent,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_event(device, event, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_event_status(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        VrooomDriver::get_event_status(device, event)
    }
    #[inline(always)]
    unsafe fn set_event(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        VrooomDriver::set_event(device, event)
    }
    #[inline(always)]
    unsafe fn reset_event(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        VrooomDriver::reset_event(device, event)
    }
    #[inline(always)]
    unsafe fn cmd_set_event(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags,
    ) {
        VrooomDriver::cmd_set_event(command_buffer, event, stage_mask)
    }
    #[inline(always)]
    unsafe fn cmd_set_event2(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        _p_dependency_info: *const sys::VkDependencyInfo,
    ) {
        VrooomDriver::cmd_set_event2(command_buffer, event, _p_dependency_info)
    }
    #[inline(always)]
    unsafe fn cmd_reset_event(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags,
    ) {
        VrooomDriver::cmd_reset_event(command_buffer, event, stage_mask)
    }
    #[inline(always)]
    unsafe fn cmd_reset_event2(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags2,
    ) {
        VrooomDriver::cmd_reset_event2(command_buffer, event, stage_mask)
    }
    #[inline(always)]
    unsafe fn cmd_wait_events(
        command_buffer: sys::VkCommandBuffer,
        event_count: u32,
        p_events: *const sys::VkEvent,
        _src_stage_mask: sys::VkPipelineStageFlags,
        _dst_stage_mask: sys::VkPipelineStageFlags,
        _memory_barrier_count: u32,
        _p_memory_barriers: *const sys::VkMemoryBarrier,
        _buffer_memory_barrier_count: u32,
        _p_buffer_memory_barriers: *const sys::VkBufferMemoryBarrier,
        _image_memory_barrier_count: u32,
        _p_image_memory_barriers: *const sys::VkImageMemoryBarrier,
    ) {
        VrooomDriver::cmd_wait_events(command_buffer, event_count, p_events, _src_stage_mask, _dst_stage_mask, _memory_barrier_count, _p_memory_barriers, _buffer_memory_barrier_count, _p_buffer_memory_barriers, _image_memory_barrier_count, _p_image_memory_barriers)
    }
    #[inline(always)]
    unsafe fn cmd_wait_events2(
        command_buffer: sys::VkCommandBuffer,
        event_count: u32,
        p_events: *const sys::VkEvent,
        _p_dependency_infos: *const sys::VkDependencyInfo,
    ) {
        VrooomDriver::cmd_wait_events2(command_buffer, event_count, p_events, _p_dependency_infos)
    }
    #[inline(always)]
    unsafe fn create_semaphore(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSemaphoreCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_semaphore: *mut sys::VkSemaphore,
    ) -> sys::VkResult {
        VrooomDriver::create_semaphore(device, p_create_info, _p_allocator, p_semaphore)
    }
    #[inline(always)]
    unsafe fn get_semaphore_counter_value(
        device: sys::VkDevice,
        semaphore: sys::VkSemaphore,
        p_value: *mut u64,
    ) -> sys::VkResult {
        VrooomDriver::get_semaphore_counter_value(device, semaphore, p_value)
    }
    #[inline(always)]
    unsafe fn signal_semaphore(
        device: sys::VkDevice,
        p_signal_info: *const sys::VkSemaphoreSignalInfo,
    ) -> sys::VkResult {
        VrooomDriver::signal_semaphore(device, p_signal_info)
    }
    #[inline(always)]
    unsafe fn wait_semaphores(
        device: sys::VkDevice,
        p_wait_info: *const sys::VkSemaphoreWaitInfo,
        timeout: u64,
    ) -> sys::VkResult {
        VrooomDriver::wait_semaphores(device, p_wait_info, timeout)
    }
    #[inline(always)]
    unsafe fn get_semaphore_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkSemaphoreGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        VrooomDriver::get_semaphore_fd_khr(device, p_get_fd_info, p_fd)
    }
    #[inline(always)]
    unsafe fn import_semaphore_fd_khr(
        device: sys::VkDevice,
        p_import_semaphore_fd_info: *const sys::VkImportSemaphoreFdInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::import_semaphore_fd_khr(device, p_import_semaphore_fd_info)
    }
    #[inline(always)]
    unsafe fn create_sampler_ycbcr_conversion(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSamplerYcbcrConversionCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_ycbcr_conversion: *mut sys::VkSamplerYcbcrConversion,
    ) -> sys::VkResult {
        VrooomDriver::create_sampler_ycbcr_conversion(device, p_create_info, _p_allocator, p_ycbcr_conversion)
    }
    #[inline(always)]
    unsafe fn destroy_sampler_ycbcr_conversion(
        device: sys::VkDevice,
        ycbcr_conversion: sys::VkSamplerYcbcrConversion,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_sampler_ycbcr_conversion(device, ycbcr_conversion, _p_allocator)
    }
    #[inline(always)]
    unsafe fn destroy_semaphore(
        device: sys::VkDevice,
        semaphore: sys::VkSemaphore,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_semaphore(device, semaphore, _p_allocator)
    }
    #[inline(always)]
    unsafe fn create_fence(
        device: sys::VkDevice,
        p_create_info: *const sys::VkFenceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_fence: *mut sys::VkFence,
    ) -> sys::VkResult {
        VrooomDriver::create_fence(device, p_create_info, _p_allocator, p_fence)
    }
    #[inline(always)]
    unsafe fn get_fence_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkFenceGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        VrooomDriver::get_fence_fd_khr(device, p_get_fd_info, p_fd)
    }
    #[inline(always)]
    unsafe fn import_fence_fd_khr(
        device: sys::VkDevice,
        p_import_fence_fd_info: *const sys::VkImportFenceFdInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::import_fence_fd_khr(device, p_import_fence_fd_info)
    }
    #[inline(always)]
    unsafe fn destroy_fence(
        device: sys::VkDevice,
        fence: sys::VkFence,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_fence(device, fence, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_fence_status(device: sys::VkDevice, fence: sys::VkFence) -> sys::VkResult {
        VrooomDriver::get_fence_status(device, fence)
    }
    #[inline(always)]
    unsafe fn reset_fences(
        device: sys::VkDevice,
        fence_count: u32,
        p_fences: *const sys::VkFence,
    ) -> sys::VkResult {
        VrooomDriver::reset_fences(device, fence_count, p_fences)
    }
    #[inline(always)]
    unsafe fn wait_for_fences(
        device: sys::VkDevice,
        fence_count: u32,
        p_fences: *const sys::VkFence,
        wait_all: sys::VkBool32,
        timeout: u64,
    ) -> sys::VkResult {
        VrooomDriver::wait_for_fences(device, fence_count, p_fences, wait_all, timeout)
    }
    #[inline(always)]
    unsafe fn queue_submit(
        queue: sys::VkQueue,
        submit_count: u32,
        p_submits: *const sys::VkSubmitInfo,
        fence: sys::VkFence,
    ) -> sys::VkResult {
        VrooomDriver::queue_submit(queue, submit_count, p_submits, fence)
    }
    #[inline(always)]
    unsafe fn queue_submit2(
        queue: sys::VkQueue,
        submit_count: u32,
        p_submits: *const sys::VkSubmitInfo2,
        fence: sys::VkFence,
    ) -> sys::VkResult {
        VrooomDriver::queue_submit2(queue, submit_count, p_submits, fence)
    }
    #[inline(always)]
    unsafe fn create_private_data_slot(
        device: sys::VkDevice,
        _p_create_info: *const sys::VkPrivateDataSlotCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_private_data_slot: *mut sys::VkPrivateDataSlot,
    ) -> sys::VkResult {
        VrooomDriver::create_private_data_slot(device, _p_create_info, _p_allocator, p_private_data_slot)
    }
    #[inline(always)]
    unsafe fn destroy_private_data_slot(
        device: sys::VkDevice,
        private_data_slot: sys::VkPrivateDataSlot,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_private_data_slot(device, private_data_slot, _p_allocator)
    }
    #[inline(always)]
    unsafe fn set_private_data(
        device: sys::VkDevice,
        object_type: sys::VkObjectType,
        object_handle: u64,
        private_data_slot: sys::VkPrivateDataSlot,
        data: u64,
    ) -> sys::VkResult {
        VrooomDriver::set_private_data(device, object_type, object_handle, private_data_slot, data)
    }
    #[inline(always)]
    unsafe fn get_private_data(
        device: sys::VkDevice,
        object_type: sys::VkObjectType,
        object_handle: u64,
        private_data_slot: sys::VkPrivateDataSlot,
        p_data: *mut u64,
    ) {
        VrooomDriver::get_private_data(device, object_type, object_handle, private_data_slot, p_data)
    }
    #[inline(always)]
    unsafe fn create_debug_utils_messenger_ext(
        instance: sys::VkInstance,
        p_create_info: *const sys::VkDebugUtilsMessengerCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_messenger: *mut sys::VkDebugUtilsMessengerEXT,
    ) -> sys::VkResult {
        VrooomDriver::create_debug_utils_messenger_ext(instance, p_create_info, _p_allocator, p_messenger)
    }
    #[inline(always)]
    unsafe fn destroy_debug_utils_messenger_ext(
        instance: sys::VkInstance,
        messenger: sys::VkDebugUtilsMessengerEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_debug_utils_messenger_ext(instance, messenger, _p_allocator)
    }
    #[inline(always)]
    unsafe fn submit_debug_utils_message_ext(
        instance: sys::VkInstance,
        message_severity: sys::VkDebugUtilsMessageSeverityFlagBitsEXT,
        message_types: sys::VkDebugUtilsMessageTypeFlagsEXT,
        p_callback_data: *const sys::VkDebugUtilsMessengerCallbackDataEXT,
    ) {
        VrooomDriver::submit_debug_utils_message_ext(instance, message_severity, message_types, p_callback_data)
    }
    #[inline(always)]
    unsafe fn set_debug_utils_object_name_ext(
        _device: sys::VkDevice,
        _p_name_info: *const sys::VkDebugUtilsObjectNameInfoEXT,
    ) -> sys::VkResult {
        VrooomDriver::set_debug_utils_object_name_ext(_device, _p_name_info)
    }
    #[inline(always)]
    unsafe fn set_debug_utils_object_tag_ext(
        _device: sys::VkDevice,
        _p_tag_info: *const sys::VkDebugUtilsObjectTagInfoEXT,
    ) -> sys::VkResult {
        VrooomDriver::set_debug_utils_object_tag_ext(_device, _p_tag_info)
    }
    #[inline(always)]
    unsafe fn queue_begin_debug_utils_label_ext(
        _queue: sys::VkQueue,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        VrooomDriver::queue_begin_debug_utils_label_ext(_queue, _p_label_info)
    }
    #[inline(always)]
    unsafe fn queue_end_debug_utils_label_ext(_queue: sys::VkQueue) {
        VrooomDriver::queue_end_debug_utils_label_ext(_queue)
    }
    #[inline(always)]
    unsafe fn queue_insert_debug_utils_label_ext(
        _queue: sys::VkQueue,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        VrooomDriver::queue_insert_debug_utils_label_ext(_queue, _p_label_info)
    }
    #[inline(always)]
    unsafe fn cmd_begin_debug_utils_label_ext(
        _command_buffer: sys::VkCommandBuffer,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        VrooomDriver::cmd_begin_debug_utils_label_ext(_command_buffer, _p_label_info)
    }
    #[inline(always)]
    unsafe fn cmd_end_debug_utils_label_ext(_command_buffer: sys::VkCommandBuffer) {
        VrooomDriver::cmd_end_debug_utils_label_ext(_command_buffer)
    }
    #[inline(always)]
    unsafe fn cmd_insert_debug_utils_label_ext(
        _command_buffer: sys::VkCommandBuffer,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        VrooomDriver::cmd_insert_debug_utils_label_ext(_command_buffer, _p_label_info)
    }
    #[inline(always)]
    unsafe fn create_debug_report_callback_ext(
        instance: sys::VkInstance,
        p_create_info: *const sys::VkDebugReportCallbackCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_callback: *mut sys::VkDebugReportCallbackEXT,
    ) -> sys::VkResult {
        VrooomDriver::create_debug_report_callback_ext(instance, p_create_info, _p_allocator, p_callback)
    }
    #[inline(always)]
    unsafe fn destroy_debug_report_callback_ext(
        instance: sys::VkInstance,
        callback: sys::VkDebugReportCallbackEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_debug_report_callback_ext(instance, callback, _p_allocator)
    }
    #[inline(always)]
    unsafe fn debug_report_message_ext(
        instance: sys::VkInstance,
        flags: sys::VkDebugReportFlagsEXT,
        object_type: sys::VkDebugReportObjectTypeEXT,
        object: u64,
        location: usize,
        message_code: i32,
        p_layer_prefix: *const c_char,
        p_message: *const c_char,
    ) {
        VrooomDriver::debug_report_message_ext(instance, flags, object_type, object, location, message_code, p_layer_prefix, p_message)
    }
    #[inline(always)]
    unsafe fn create_headless_surface_ext(
        _instance: sys::VkInstance,
        _p_create_info: *const sys::VkHeadlessSurfaceCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_headless_surface_ext(_instance, _p_create_info, _p_allocator, p_surface)
    }
    #[inline(always)]
    unsafe fn create_wayland_surface_khr(
        _instance: sys::VkInstance,
        p_create_info: *const sys::VkWaylandSurfaceCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_wayland_surface_khr(_instance, p_create_info, _p_allocator, p_surface)
    }
    #[inline(always)]
    unsafe fn create_xcb_surface_khr(
        _instance: sys::VkInstance,
        p_create_info: *const sys::VkXcbSurfaceCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_xcb_surface_khr(_instance, p_create_info, _p_allocator, p_surface)
    }
    #[inline(always)]
    unsafe fn get_physical_device_xcb_presentation_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        connection: *mut sys::xcb_connection_t,
        _visual_id: sys::xcb_visualid_t,
    ) -> sys::VkBool32 {
        VrooomDriver::get_physical_device_xcb_presentation_support_khr(_physical_device, queue_family_index, connection, _visual_id)
    }
    #[inline(always)]
    unsafe fn destroy_surface_khr(
        _instance: sys::VkInstance,
        surface: sys::VkSurfaceKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_surface_khr(_instance, surface, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_physical_device_wayland_presentation_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        display: *mut sys::wl_display,
    ) -> sys::VkBool32 {
        VrooomDriver::get_physical_device_wayland_presentation_support_khr(_physical_device, queue_family_index, display)
    }
    #[inline(always)]
    unsafe fn get_physical_device_surface_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        surface: sys::VkSurfaceKHR,
        p_supported: *mut sys::VkBool32,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_surface_support_khr(_physical_device, queue_family_index, surface, p_supported)
    }
    #[inline(always)]
    unsafe fn get_physical_device_surface_capabilities_khr(
        _physical_device: sys::VkPhysicalDevice,
        surface: sys::VkSurfaceKHR,
        p_surface_capabilities: *mut sys::VkSurfaceCapabilitiesKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_surface_capabilities_khr(_physical_device, surface, p_surface_capabilities)
    }
    #[inline(always)]
    unsafe fn get_physical_device_surface_capabilities2_khr(
        physical_device: sys::VkPhysicalDevice,
        p_surface_info: *const sys::VkPhysicalDeviceSurfaceInfo2KHR,
        p_surface_capabilities: *mut sys::VkSurfaceCapabilities2KHR,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_surface_capabilities2_khr(physical_device, p_surface_info, p_surface_capabilities)
    }
    #[inline(always)]
    unsafe fn get_physical_device_surface_formats_khr(
        _physical_device: sys::VkPhysicalDevice,
        _surface: sys::VkSurfaceKHR,
        p_surface_format_count: *mut u32,
        p_surface_formats: *mut sys::VkSurfaceFormatKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_surface_formats_khr(_physical_device, _surface, p_surface_format_count, p_surface_formats)
    }
    #[inline(always)]
    unsafe fn get_physical_device_surface_formats2_khr(
        _physical_device: sys::VkPhysicalDevice,
        p_surface_info: *const sys::VkPhysicalDeviceSurfaceInfo2KHR,
        p_surface_format_count: *mut u32,
        p_surface_formats: *mut sys::VkSurfaceFormat2KHR,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_surface_formats2_khr(_physical_device, p_surface_info, p_surface_format_count, p_surface_formats)
    }
    #[inline(always)]
    unsafe fn get_physical_device_surface_present_modes_khr(
        _physical_device: sys::VkPhysicalDevice,
        surface: sys::VkSurfaceKHR,
        p_present_mode_count: *mut u32,
        p_present_modes: *mut sys::VkPresentModeKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_surface_present_modes_khr(_physical_device, surface, p_present_mode_count, p_present_modes)
    }
    #[inline(always)]
    unsafe fn get_device_group_present_capabilities_khr(
        _device: sys::VkDevice,
        p_device_group_present_capabilities: *mut sys::VkDeviceGroupPresentCapabilitiesKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_device_group_present_capabilities_khr(_device, p_device_group_present_capabilities)
    }
    #[inline(always)]
    unsafe fn get_device_group_surface_present_modes_khr(
        _device: sys::VkDevice,
        _surface: sys::VkSurfaceKHR,
        p_modes: *mut sys::VkDeviceGroupPresentModeFlagsKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_device_group_surface_present_modes_khr(_device, _surface, p_modes)
    }
    #[inline(always)]
    unsafe fn get_physical_device_present_rectangles_khr(
        _physical_device: sys::VkPhysicalDevice,
        _surface: sys::VkSurfaceKHR,
        p_rect_count: *mut u32,
        p_rects: *mut sys::VkRect2D,
    ) -> sys::VkResult {
        VrooomDriver::get_physical_device_present_rectangles_khr(_physical_device, _surface, p_rect_count, p_rects)
    }
    #[inline(always)]
    unsafe fn create_swapchain_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSwapchainCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_swapchain: *mut sys::VkSwapchainKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_swapchain_khr(device, p_create_info, _p_allocator, p_swapchain)
    }
    #[inline(always)]
    unsafe fn get_swapchain_status_khr(
        _device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_swapchain_status_khr(_device, swapchain)
    }
    #[inline(always)]
    unsafe fn destroy_swapchain_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_swapchain_khr(device, swapchain, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_swapchain_images_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_image_count: *mut u32,
        p_swapchain_images: *mut sys::VkImage,
    ) -> sys::VkResult {
        VrooomDriver::get_swapchain_images_khr(device, swapchain, p_swapchain_image_count, p_swapchain_images)
    }
    #[inline(always)]
    unsafe fn acquire_next_image_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        timeout: u64,
        semaphore: sys::VkSemaphore,
        fence: sys::VkFence,
        p_image_index: *mut u32,
    ) -> sys::VkResult {
        VrooomDriver::acquire_next_image_khr(device, swapchain, timeout, semaphore, fence, p_image_index)
    }
    #[inline(always)]
    unsafe fn acquire_next_image2_khr(
        device: sys::VkDevice,
        p_acquire_info: *const sys::VkAcquireNextImageInfoKHR,
        p_image_index: *mut u32,
    ) -> sys::VkResult {
        VrooomDriver::acquire_next_image2_khr(device, p_acquire_info, p_image_index)
    }
    #[inline(always)]
    unsafe fn queue_present_khr(
        queue: sys::VkQueue,
        p_present_info: *const sys::VkPresentInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::queue_present_khr(queue, p_present_info)
    }
    #[inline(always)]
    unsafe fn release_swapchain_images_khr(
        device: sys::VkDevice,
        p_release_info: *const sys::VkReleaseSwapchainImagesInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::release_swapchain_images_khr(device, p_release_info)
    }
    #[inline(always)]
    unsafe fn set_hdr_metadata_ext(
        device: sys::VkDevice,
        swapchain_count: u32,
        p_swapchains: *const sys::VkSwapchainKHR,
        p_metadata: *const sys::VkHdrMetadataEXT,
    ) {
        VrooomDriver::set_hdr_metadata_ext(device, swapchain_count, p_swapchains, p_metadata)
    }
    #[inline(always)]
    unsafe fn wait_for_present_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        present_id: u64,
        timeout: u64,
    ) -> sys::VkResult {
        VrooomDriver::wait_for_present_khr(device, swapchain, present_id, timeout)
    }
    #[inline(always)]
    unsafe fn wait_for_present2_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_present_wait2_info: *const sys::VkPresentWait2InfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::wait_for_present2_khr(device, swapchain, p_present_wait2_info)
    }
    #[inline(always)]
    unsafe fn get_refresh_cycle_duration_google(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_display_timing_properties: *mut sys::VkRefreshCycleDurationGOOGLE,
    ) -> sys::VkResult {
        VrooomDriver::get_refresh_cycle_duration_google(device, swapchain, p_display_timing_properties)
    }
    #[inline(always)]
    unsafe fn get_past_presentation_timing_google(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_presentation_timing_count: *mut u32,
        p_presentation_timings: *mut sys::VkPastPresentationTimingGOOGLE,
    ) -> sys::VkResult {
        VrooomDriver::get_past_presentation_timing_google(device, swapchain, p_presentation_timing_count, p_presentation_timings)
    }
    #[inline(always)]
    unsafe fn set_swapchain_present_timing_queue_size_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        size: u32,
    ) -> sys::VkResult {
        VrooomDriver::set_swapchain_present_timing_queue_size_ext(device, swapchain, size)
    }
    #[inline(always)]
    unsafe fn get_swapchain_timing_properties_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_timing_properties: *mut sys::VkSwapchainTimingPropertiesEXT,
        p_swapchain_timing_properties_counter: *mut u64,
    ) -> sys::VkResult {
        VrooomDriver::get_swapchain_timing_properties_ext(device, swapchain, p_swapchain_timing_properties, p_swapchain_timing_properties_counter)
    }
    #[inline(always)]
    unsafe fn get_swapchain_time_domain_properties_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_time_domain_properties: *mut sys::VkSwapchainTimeDomainPropertiesEXT,
        p_time_domains_counter: *mut u64,
    ) -> sys::VkResult {
        VrooomDriver::get_swapchain_time_domain_properties_ext(device, swapchain, p_swapchain_time_domain_properties, p_time_domains_counter)
    }
    #[inline(always)]
    unsafe fn get_past_presentation_timing_ext(
        device: sys::VkDevice,
        p_past_presentation_timing_info: *const sys::VkPastPresentationTimingInfoEXT,
        p_past_presentation_timing_properties: *mut sys::VkPastPresentationTimingPropertiesEXT,
    ) -> sys::VkResult {
        VrooomDriver::get_past_presentation_timing_ext(device, p_past_presentation_timing_info, p_past_presentation_timing_properties)
    }
    #[inline(always)]
    unsafe fn create_deferred_operation_khr(
        device: sys::VkDevice,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_deferred_operation: *mut sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_deferred_operation_khr(device, _p_allocator, p_deferred_operation)
    }
    #[inline(always)]
    unsafe fn destroy_deferred_operation_khr(
        device: sys::VkDevice,
        operation: sys::VkDeferredOperationKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_deferred_operation_khr(device, operation, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_deferred_operation_max_concurrency_khr(
        _device: sys::VkDevice,
        _operation: sys::VkDeferredOperationKHR,
    ) -> u32 {
        VrooomDriver::get_deferred_operation_max_concurrency_khr(_device, _operation)
    }
    #[inline(always)]
    unsafe fn get_deferred_operation_result_khr(
        device: sys::VkDevice,
        operation: sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        VrooomDriver::get_deferred_operation_result_khr(device, operation)
    }
    #[inline(always)]
    unsafe fn deferred_operation_join_khr(
        _device: sys::VkDevice,
        _operation: sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        VrooomDriver::deferred_operation_join_khr(_device, _operation)
    }
    #[inline(always)]
    unsafe fn create_acceleration_structure_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkAccelerationStructureCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_acceleration_structure: *mut sys::VkAccelerationStructureKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_acceleration_structure_khr(device, p_create_info, _p_allocator, p_acceleration_structure)
    }
    #[inline(always)]
    unsafe fn create_acceleration_structure2_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkAccelerationStructureCreateInfo2KHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_acceleration_structure: *mut sys::VkAccelerationStructureKHR,
    ) -> sys::VkResult {
        VrooomDriver::create_acceleration_structure2_khr(device, p_create_info, _p_allocator, p_acceleration_structure)
    }
    #[inline(always)]
    unsafe fn destroy_acceleration_structure_khr(
        device: sys::VkDevice,
        acceleration_structure: sys::VkAccelerationStructureKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        VrooomDriver::destroy_acceleration_structure_khr(device, acceleration_structure, _p_allocator)
    }
    #[inline(always)]
    unsafe fn get_acceleration_structure_build_sizes_khr(
        _device: sys::VkDevice,
        _build_type: sys::VkAccelerationStructureBuildTypeKHR,
        p_build_info: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        p_max_primitive_counts: *const u32,
        p_size_info: *mut sys::VkAccelerationStructureBuildSizesInfoKHR,
    ) {
        VrooomDriver::get_acceleration_structure_build_sizes_khr(_device, _build_type, p_build_info, p_max_primitive_counts, p_size_info)
    }
    #[inline(always)]
    unsafe fn get_acceleration_structure_device_address_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkAccelerationStructureDeviceAddressInfoKHR,
    ) -> sys::VkDeviceAddress {
        VrooomDriver::get_acceleration_structure_device_address_khr(device, p_info)
    }
    #[inline(always)]
    unsafe fn get_device_acceleration_structure_compatibility_khr(
        _device: sys::VkDevice,
        p_version_info: *const sys::VkAccelerationStructureVersionInfoKHR,
        p_compatibility: *mut sys::VkAccelerationStructureCompatibilityKHR,
    ) {
        VrooomDriver::get_device_acceleration_structure_compatibility_khr(_device, p_version_info, p_compatibility)
    }
    #[inline(always)]
    unsafe fn cmd_build_acceleration_structures_khr(
        command_buffer: sys::VkCommandBuffer,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        pp_build_range_infos: *const *const sys::VkAccelerationStructureBuildRangeInfoKHR,
    ) {
        VrooomDriver::cmd_build_acceleration_structures_khr(command_buffer, info_count, p_infos, pp_build_range_infos)
    }
    #[inline(always)]
    unsafe fn cmd_build_acceleration_structures_indirect_khr(
        command_buffer: sys::VkCommandBuffer,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        p_indirect_device_addresses: *const sys::VkDeviceAddress,
        p_indirect_strides: *const u32,
        _pp_max_primitive_counts: *const *const u32,
    ) {
        VrooomDriver::cmd_build_acceleration_structures_indirect_khr(command_buffer, info_count, p_infos, p_indirect_device_addresses, p_indirect_strides, _pp_max_primitive_counts)
    }
    #[inline(always)]
    unsafe fn cmd_copy_acceleration_structure_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyAccelerationStructureInfoKHR,
    ) {
        VrooomDriver::cmd_copy_acceleration_structure_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_acceleration_structure_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyAccelerationStructureToMemoryInfoKHR,
    ) {
        VrooomDriver::cmd_copy_acceleration_structure_to_memory_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_copy_memory_to_acceleration_structure_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyMemoryToAccelerationStructureInfoKHR,
    ) {
        VrooomDriver::cmd_copy_memory_to_acceleration_structure_khr(command_buffer, p_info)
    }
    #[inline(always)]
    unsafe fn cmd_write_acceleration_structures_properties_khr(
        command_buffer: sys::VkCommandBuffer,
        acceleration_structure_count: u32,
        p_acceleration_structures: *const sys::VkAccelerationStructureKHR,
        query_type: sys::VkQueryType,
        query_pool: sys::VkQueryPool,
        first_query: u32,
    ) {
        VrooomDriver::cmd_write_acceleration_structures_properties_khr(command_buffer, acceleration_structure_count, p_acceleration_structures, query_type, query_pool, first_query)
    }
    #[inline(always)]
    unsafe fn build_acceleration_structures_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        pp_build_range_infos: *const *const sys::VkAccelerationStructureBuildRangeInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::build_acceleration_structures_khr(device, deferred_operation, info_count, p_infos, pp_build_range_infos)
    }
    #[inline(always)]
    unsafe fn copy_acceleration_structure_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyAccelerationStructureInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::copy_acceleration_structure_khr(device, deferred_operation, p_info)
    }
    #[inline(always)]
    unsafe fn copy_acceleration_structure_to_memory_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyAccelerationStructureToMemoryInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::copy_acceleration_structure_to_memory_khr(device, deferred_operation, p_info)
    }
    #[inline(always)]
    unsafe fn copy_memory_to_acceleration_structure_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyMemoryToAccelerationStructureInfoKHR,
    ) -> sys::VkResult {
        VrooomDriver::copy_memory_to_acceleration_structure_khr(device, deferred_operation, p_info)
    }
    #[inline(always)]
    unsafe fn write_acceleration_structures_properties_khr(
        device: sys::VkDevice,
        acceleration_structure_count: u32,
        p_acceleration_structures: *const sys::VkAccelerationStructureKHR,
        query_type: sys::VkQueryType,
        data_size: usize,
        p_data: *mut c_void,
        stride: usize,
    ) -> sys::VkResult {
        VrooomDriver::write_acceleration_structures_properties_khr(device, acceleration_structure_count, p_acceleration_structures, query_type, data_size, p_data, stride)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_layout_sets_luma_stride_of_multiplane_image() {
        let mut info: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
        info.imageType = sys::VK_IMAGE_TYPE_2D;
        info.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        info.extent = sys::VkExtent3D { width: 64, height: 32, depth: 1 };
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = sys::VK_SAMPLE_COUNT_1_BIT;
        let mut img = ImageState::new(&info);

        let plane = |offset, row_pitch| sys::VkSubresourceLayout {
            offset,
            size: 0,
            rowPitch: row_pitch,
            arrayPitch: 0,
            depthPitch: 0,
        };
        apply_drm_modifier_explicit_layout(&mut img, &[plane(4096, 256), plane(12288, 256)]);

        assert_eq!(img.plane_offsets[..2], [4096, 12288]);
        assert_eq!(img.plane_strides[..2], [256, 256]);
        assert_eq!(img.mip_strides[0], 256);
        assert_eq!(img.mip_offsets[0], 0);
        assert_eq!(img.layer_stride, 256 * 32);
        assert_eq!(img.alloc_size, 12288 + 256 * 16);
    }
}
