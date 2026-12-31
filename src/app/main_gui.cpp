#include "app/audio_engine.hpp"
#include "app/workstation.hpp"
#include "core/pipeline.hpp"

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_vulkan.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_SignalQuitRequested{false};

void handle_termination_signal(int /*signum*/) {
    g_SignalQuitRequested.store(true, std::memory_order_release);
}

struct GuiCliOptions {
    std::filesystem::path models_dir;
    std::filesystem::path open_path;
    std::filesystem::path capture_screenshots_dir;
    std::string           theme_slug;
    int                   vulkan_device       = 0;
    bool                  force_cpu           = false;
    bool                  headless_smoke_test = false;
    bool                  no_restore          = false;
};

GuiCliOptions parse_cli(int argc, char** argv) {
    GuiCliOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--models-dir" || arg == "-m") && i + 1 < argc) {
            opt.models_dir = argv[++i];
        } else if ((arg == "--open-audio" || arg == "--open") && i + 1 < argc) {
            opt.open_path = argv[++i];
        } else if (arg == "--capture-screenshots" && i + 1 < argc) {
            opt.capture_screenshots_dir = argv[++i];
        } else if (arg == "--theme" && i + 1 < argc) {
            opt.theme_slug = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            opt.vulkan_device = std::atoi(argv[++i]);
        } else if (arg == "--cpu") {
            opt.force_cpu = true;
        } else if (arg == "--fresh" || arg == "--no-restore") {
            opt.no_restore = true;
        } else if (arg == "--headless-smoke-test") {
            opt.headless_smoke_test = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Stem — Native Vulkan Stem Splitter, Tempo Warp & Chord Analysis Studio\n"
                      << "Usage: stem [options] [audio_or_project_file]\n"
                      << "  --models-dir <dir>            Path to models/ directory containing manifest.json\n"
                      << "  --open-audio <path>           Open and analyze audio file on launch\n"
                      << "  --fresh, --no-restore         Start clean without restoring the previous session\n"
                      << "  --theme <slug>                Launch with specific DAW theme (e.g. impulse_tracker)\n"
                      << "  --device <idx>                Vulkan GPU index for ggml inference (default: 0)\n"
                      << "  --cpu                         Use CPU fallback for ggml inference\n"
                      << "  --headless-smoke-test         Run offscreen Pipeline + Audio + ImGui verification and exit\n"
                      << "  --capture-screenshots <dir>   Render offscreen Vulkan 1600x960 PNG screenshots and exit\n";
            std::exit(0);
        } else if (!arg.empty() && arg[0] != '-' && opt.open_path.empty()) {
            opt.open_path = arg;
        }
    }
    return opt;
}

void configure_ui_fonts(ImGuiIO& io, float scale) {
    const float px_reg   = std::round(15.0f * std::max(1.0f, scale));
    const float px_mono  = std::round(14.0f * std::max(1.0f, scale));
    const float px_title = std::round(23.0f * std::max(1.0f, scale));

    const std::vector<std::filesystem::path> sans_candidates = {
        std::filesystem::current_path() / "third_party/imgui/misc/fonts/Roboto-Medium.ttf",
        std::filesystem::current_path().parent_path() / "third_party/imgui/misc/fonts/Roboto-Medium.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
    };
    const std::vector<std::filesystem::path> mono_candidates = {
        "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf",
        std::filesystem::current_path() / "third_party/imgui/misc/fonts/Cousine-Regular.ttf",
        std::filesystem::current_path().parent_path() / "third_party/imgui/misc/fonts/Cousine-Regular.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "C:\\Windows\\Fonts\\consolab.ttf",
    };

    auto& fonts   = stem::ui_fonts();
    fonts.regular = nullptr;
    fonts.mono    = nullptr;
    fonts.title   = nullptr;

    std::filesystem::path chosen_sans;
    for (const auto& p : sans_candidates) {
        if (std::filesystem::is_regular_file(p)) {
            if (ImFont* f = io.Fonts->AddFontFromFileTTF(p.string().c_str(), px_reg)) {
                fonts.regular = f;
                chosen_sans   = p;
                break;
            }
        }
    }
    if (!fonts.regular) {
        ImFontConfig cfg{};
        cfg.SizePixels = px_reg;
        fonts.regular  = io.Fonts->AddFontDefaultVector(&cfg);
    }

    for (const auto& p : mono_candidates) {
        if (std::filesystem::is_regular_file(p)) {
            if (ImFont* f = io.Fonts->AddFontFromFileTTF(p.string().c_str(), px_mono)) {
                fonts.mono = f;
                break;
            }
        }
    }
    if (!fonts.mono) fonts.mono = fonts.regular;

    if (!chosen_sans.empty()) {
        fonts.title = io.Fonts->AddFontFromFileTTF(chosen_sans.string().c_str(), px_title);
    }
    if (!fonts.title) fonts.title = fonts.regular;
}

bool write_rgba8_png(const std::filesystem::path& path, int width, int height, const uint8_t* rgba) {
    if (width <= 0 || height <= 0 || !rgba) return false;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    auto crc32_calc = [](const uint8_t* data, size_t len) -> uint32_t {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            c ^= data[i];
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
        }
        return c ^ 0xFFFFFFFFu;
    };

    auto push_u32_be = [](std::vector<uint8_t>& out, uint32_t v) {
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>(v & 0xFF));
    };

    auto write_chunk = [&](std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
        push_u32_be(out, static_cast<uint32_t>(payload.size()));
        const size_t crc_start = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), payload.begin(), payload.end());
        const uint32_t crc = crc32_calc(out.data() + crc_start, out.size() - crc_start);
        push_u32_be(out, crc);
    };

    // Build raw scanlines (1 filter byte 0x00 + width * 4 RGBA bytes per row)
    const size_t row_bytes = static_cast<size_t>(width) * 4;
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(height) * (row_bytes + 1));
    uint32_t s1 = 1, s2 = 0;
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);
        s1 = (s1 + 0) % 65521u;
        s2 = (s2 + s1) % 65521u;
        const uint8_t* src_row = rgba + static_cast<size_t>(y) * row_bytes;
        for (size_t x = 0; x < row_bytes; ++x) {
            const uint8_t b = src_row[x];
            raw.push_back(b);
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
    }
    const uint32_t adler = (s2 << 16) | s1;

    // Wrap raw scanlines in stored DEFLATE blocks inside a zlib stream
    std::vector<uint8_t> zstream;
    zstream.push_back(0x78);
    zstream.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t chunk = std::min<size_t>(65535, raw.size() - pos);
        const bool   last  = (pos + chunk == raw.size());
        zstream.push_back(last ? 0x01 : 0x00);
        const uint16_t len  = static_cast<uint16_t>(chunk);
        const uint16_t nlen = static_cast<uint16_t>(~len);
        zstream.push_back(static_cast<uint8_t>(len & 0xFF));
        zstream.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        zstream.push_back(static_cast<uint8_t>(nlen & 0xFF));
        zstream.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFF));
        zstream.insert(zstream.end(), raw.begin() + static_cast<ptrdiff_t>(pos),
                       raw.begin() + static_cast<ptrdiff_t>(pos + chunk));
        pos += chunk;
    }
    push_u32_be(zstream, adler);

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<uint8_t> ihdr;
    push_u32_be(ihdr, static_cast<uint32_t>(width));
    push_u32_be(ihdr, static_cast<uint32_t>(height));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0}); // 8-bit RGBA
    write_chunk(png, "IHDR", ihdr);
    write_chunk(png, "IDAT", zstream);
    write_chunk(png, "IEND", {});

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return ofs.good();
}

// ============================================================================
// Headless Offscreen Smoke Test Mode (for automated CTest & CI verification)
// ============================================================================
int run_headless_smoke_test(const GuiCliOptions& opt) {
    std::cout << "[stem] Running --headless-smoke-test...\n";
    stem::AudioEngine audio(44100);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io    = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.DisplaySize = ImVec2(1600.0f, 960.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0, font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    io.Fonts->SetTexID((ImTextureID)(uintptr_t)1);

    stem::WorkstationUI::apply_stem_theme();
    stem::WorkstationUI ui(audio, opt.models_dir, opt.vulkan_device, opt.force_cpu);

    if (!opt.open_path.empty()) {
        if (opt.open_path.extension() == ".stem" || opt.open_path.extension() == ".json") {
            if (!ui.load_project_file(opt.open_path)) {
                std::cerr << "[stem] Headless project load failed: " << ui.status_message() << "\n";
                ImGui::DestroyContext();
                return 1;
            }
        } else {
            ui.start_open_audio_async(opt.open_path);
            ui.wait_for_worker();
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ui.render_frame();
            ImGui::Render();

            ui.start_separate_stems_async();
            ui.wait_for_worker();
        }
    }

    int max_vertices = 0;
    for (int frame = 0; frame < 6; ++frame) {
        io.DeltaTime = 1.0f / 60.0f;
        if (frame == 1) ui.select_stem(stem::StemKind::Vocals);
        if (frame == 3) ui.open_export_modal();
        ImGui::NewFrame();
        ui.render_frame();
        ImGui::Render();
        ImDrawData* dd = ImGui::GetDrawData();
        if (dd) {
            max_vertices = std::max(max_vertices, dd->TotalVtxCount);
        }
    }

    audio.play();
    std::vector<float> mix_buf(4096 * 2, 0.0f);
    audio.render_frames(mix_buf.data(), 4096);
    float peak = 0.0f;
    for (float v : mix_buf) peak = std::max(peak, std::abs(v));

    std::cout << "[stem] Headless UI max vertices: " << max_vertices
              << " | Mixed stereo peak: " << peak
              << " | Status: " << ui.status_message() << "\n";

    ImGui::DestroyContext();
    if (max_vertices <= 100) {
        std::cerr << "[stem] Expected non-trivial ImGui geometry in headless smoke test!\n";
        return 1;
    }
    return 0;
}

// ============================================================================
// Dedicated Graphics Vulkan Context (Decoupled from ggml-vulkan Compute Device)
// ============================================================================
VkAllocationCallbacks*   g_Allocator      = nullptr;
VkInstance               g_Instance       = VK_NULL_HANDLE;
VkPhysicalDevice         g_PhysicalDevice = VK_NULL_HANDLE;
VkDevice                 g_Device         = VK_NULL_HANDLE;
uint32_t                 g_QueueFamily    = static_cast<uint32_t>(-1);
VkQueue                  g_Queue          = VK_NULL_HANDLE;
VkPipelineCache          g_PipelineCache  = VK_NULL_HANDLE;
VkDescriptorPool         g_DescriptorPool = VK_NULL_HANDLE;
ImGui_ImplVulkanH_Window g_MainWindowData;
uint32_t                 g_MinImageCount    = 2;
bool                     g_SwapChainRebuild = false;

void check_vk_result(VkResult err) {
    if (err == VK_SUCCESS) return;
    std::fprintf(stderr, "[stem-vulkan] VkResult = %d\n", static_cast<int>(err));
    if (err < 0) std::abort();
}

bool is_ext_available(const std::vector<VkExtensionProperties>& props, const char* ext) {
    for (const auto& p : props) {
        if (std::strcmp(p.extensionName, ext) == 0) return true;
    }
    return false;
}

uint32_t find_vk_memory_type(VkMemoryPropertyFlags properties, uint32_t type_bits) {
    VkPhysicalDeviceMemoryProperties prop{};
    vkGetPhysicalDeviceMemoryProperties(g_PhysicalDevice, &prop);
    for (uint32_t i = 0; i < prop.memoryTypeCount; ++i) {
        if ((prop.memoryTypes[i].propertyFlags & properties) == properties && (type_bits & (1u << i))) {
            return i;
        }
    }
    return 0xFFFFFFFFu;
}

void setup_vulkan(std::vector<const char*>& instance_extensions, bool enable_swapchain_ext = true) {
    uint32_t prop_count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &prop_count, nullptr);
    std::vector<VkExtensionProperties> props(prop_count);
    check_vk_result(vkEnumerateInstanceExtensionProperties(nullptr, &prop_count, props.data()));

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    if (is_ext_available(props, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) {
        instance_extensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    }
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
    if (is_ext_available(props, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        instance_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
#endif
    ci.enabledExtensionCount   = static_cast<uint32_t>(instance_extensions.size());
    ci.ppEnabledExtensionNames = instance_extensions.data();
    check_vk_result(vkCreateInstance(&ci, g_Allocator, &g_Instance));

    g_PhysicalDevice = ImGui_ImplVulkanH_SelectPhysicalDevice(g_Instance, false);
    if (g_PhysicalDevice == VK_NULL_HANDLE) {
        std::fprintf(stderr, "[stem] No suitable Vulkan physical device found.\n");
        std::exit(1);
    }

    g_QueueFamily = ImGui_ImplVulkanH_SelectQueueFamilyIndex(g_PhysicalDevice);

    std::vector<const char*> dev_exts;
    if (enable_swapchain_ext) {
        dev_exts.push_back("VK_KHR_swapchain");
    }
    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo q_info{};
    q_info.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_info.queueFamilyIndex = g_QueueFamily;
    q_info.queueCount       = 1;
    q_info.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.queueCreateInfoCount    = 1;
    dev_ci.pQueueCreateInfos       = &q_info;
    dev_ci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dev_ci.ppEnabledExtensionNames = dev_exts.data();
    check_vk_result(vkCreateDevice(g_PhysicalDevice, &dev_ci, g_Allocator, &g_Device));
    vkGetDeviceQueue(g_Device, g_QueueFamily, 0, &g_Queue);

    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool_info.maxSets       = 144;
    pool_info.poolSizeCount = static_cast<uint32_t>(sizeof(pool_sizes) / sizeof(pool_sizes[0]));
    pool_info.pPoolSizes    = pool_sizes;
    check_vk_result(vkCreateDescriptorPool(g_Device, &pool_info, g_Allocator, &g_DescriptorPool));
}

void setup_vulkan_window(ImGui_ImplVulkanH_Window* wd, VkSurfaceKHR surface, int width, int height) {
    VkBool32 res = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(g_PhysicalDevice, g_QueueFamily, surface, &res);
    if (res != VK_TRUE) {
        std::fprintf(stderr, "[stem] Selected Vulkan queue lacks WSI surface presentation support.\n");
        std::exit(1);
    }
    const VkFormat req_formats[] = {
        VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8_UNORM, VK_FORMAT_R8G8B8_UNORM};
    wd->Surface       = surface;
    wd->SurfaceFormat = ImGui_ImplVulkanH_SelectSurfaceFormat(
        g_PhysicalDevice, wd->Surface, req_formats, 4, VK_COLORSPACE_SRGB_NONLINEAR_KHR);
    const VkPresentModeKHR present_modes[] = {VK_PRESENT_MODE_FIFO_KHR};
    wd->PresentMode = ImGui_ImplVulkanH_SelectPresentMode(g_PhysicalDevice, wd->Surface, present_modes, 1);
    ImGui_ImplVulkanH_CreateOrResizeWindow(
        g_Instance, g_PhysicalDevice, g_Device, wd, g_QueueFamily, g_Allocator, width, height, g_MinImageCount, 0);
}

void frame_render(ImGui_ImplVulkanH_Window* wd, ImDrawData* draw_data) {
    VkSemaphore img_acq_sem  = wd->FrameSemaphores[wd->SemaphoreIndex].ImageAcquiredSemaphore;
    VkSemaphore rnd_done_sem = wd->FrameSemaphores[wd->SemaphoreIndex].RenderCompleteSemaphore;
    VkResult err = vkAcquireNextImageKHR(g_Device, wd->Swapchain, UINT64_MAX, img_acq_sem, VK_NULL_HANDLE, &wd->FrameIndex);
    if (err == VK_ERROR_OUT_OF_DATE_KHR || err == VK_SUBOPTIMAL_KHR) g_SwapChainRebuild = true;
    if (err == VK_ERROR_OUT_OF_DATE_KHR) return;
    if (err != VK_SUBOPTIMAL_KHR) check_vk_result(err);

    ImGui_ImplVulkanH_Frame* fd = &wd->Frames[wd->FrameIndex];
    check_vk_result(vkWaitForFences(g_Device, 1, &fd->Fence, VK_TRUE, UINT64_MAX));
    check_vk_result(vkResetFences(g_Device, 1, &fd->Fence));
    check_vk_result(vkResetCommandPool(g_Device, fd->CommandPool, 0));

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check_vk_result(vkBeginCommandBuffer(fd->CommandBuffer, &bi));

    VkRenderPassBeginInfo rp{};
    rp.sType                    = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp.renderPass               = wd->RenderPass;
    rp.framebuffer              = fd->Framebuffer;
    rp.renderArea.extent.width  = static_cast<uint32_t>(wd->Width);
    rp.renderArea.extent.height = static_cast<uint32_t>(wd->Height);
    rp.clearValueCount          = 1;
    rp.pClearValues             = &wd->ClearValue;
    vkCmdBeginRenderPass(fd->CommandBuffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

    ImGui_ImplVulkan_RenderDrawData(draw_data, fd->CommandBuffer);
    vkCmdEndRenderPass(fd->CommandBuffer);
    check_vk_result(vkEndCommandBuffer(fd->CommandBuffer));

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{};
    si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount   = 1;
    si.pWaitSemaphores      = &img_acq_sem;
    si.pWaitDstStageMask    = &wait_stage;
    si.commandBufferCount   = 1;
    si.pCommandBuffers      = &fd->CommandBuffer;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores    = &rnd_done_sem;
    check_vk_result(vkQueueSubmit(g_Queue, 1, &si, fd->Fence));
}

void frame_present(ImGui_ImplVulkanH_Window* wd) {
    if (g_SwapChainRebuild) return;
    VkSemaphore rnd_done_sem = wd->FrameSemaphores[wd->SemaphoreIndex].RenderCompleteSemaphore;
    VkPresentInfoKHR pi{};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores    = &rnd_done_sem;
    pi.swapchainCount     = 1;
    pi.pSwapchains        = &wd->Swapchain;
    pi.pImageIndices      = &wd->FrameIndex;
    VkResult err          = vkQueuePresentKHR(g_Queue, &pi);
    if (err == VK_ERROR_OUT_OF_DATE_KHR || err == VK_SUBOPTIMAL_KHR) g_SwapChainRebuild = true;
    if (err == VK_ERROR_OUT_OF_DATE_KHR) return;
    if (err != VK_SUBOPTIMAL_KHR) check_vk_result(err);
    wd->SemaphoreIndex = (wd->SemaphoreIndex + 1) % wd->SemaphoreCount;
}

struct DialogCallbackContext {
    stem::WorkstationUI* ui     = nullptr;
    const char*              action = "";
};

void SDLCALL sdl_file_dialog_cb(void* userdata, const char* const* filelist, int /*filter*/) {
    auto* ctx = static_cast<DialogCallbackContext*>(userdata);
    if (!ctx || !ctx->ui || !filelist || !filelist[0]) return;
    ctx->ui->enqueue_external_path(std::filesystem::path(filelist[0]), ctx->action);
}

int run_offscreen_screenshot_capture(const GuiCliOptions& opt) {
    constexpr int kWidth  = 1600;
    constexpr int kHeight = 960;

    std::vector<const char*> no_wsi_exts;
    setup_vulkan(no_wsi_exts, false);

    // 1. Create Offscreen RGBA8 Color Target VkImage + VkImageView
    VkImage off_img        = VK_NULL_HANDLE;
    VkDeviceMemory off_mem = VK_NULL_HANDLE;
    VkImageView off_view   = VK_NULL_HANDLE;

    VkImageCreateInfo img_ci{};
    img_ci.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.imageType     = VK_IMAGE_TYPE_2D;
    img_ci.format        = VK_FORMAT_R8G8B8A8_UNORM;
    img_ci.extent        = {static_cast<uint32_t>(kWidth), static_cast<uint32_t>(kHeight), 1};
    img_ci.mipLevels     = 1;
    img_ci.arrayLayers   = 1;
    img_ci.samples       = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling        = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    img_ci.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check_vk_result(vkCreateImage(g_Device, &img_ci, g_Allocator, &off_img));

    VkMemoryRequirements img_req{};
    vkGetImageMemoryRequirements(g_Device, off_img, &img_req);
    VkMemoryAllocateInfo img_ai{};
    img_ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    img_ai.allocationSize  = img_req.size;
    img_ai.memoryTypeIndex = find_vk_memory_type(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, img_req.memoryTypeBits);
    check_vk_result(vkAllocateMemory(g_Device, &img_ai, g_Allocator, &off_mem));
    check_vk_result(vkBindImageMemory(g_Device, off_img, off_mem, 0));

    VkImageViewCreateInfo view_ci{};
    view_ci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_ci.image                           = off_img;
    view_ci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    view_ci.format                          = VK_FORMAT_R8G8B8A8_UNORM;
    view_ci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    view_ci.subresourceRange.levelCount     = 1;
    view_ci.subresourceRange.layerCount     = 1;
    check_vk_result(vkCreateImageView(g_Device, &view_ci, g_Allocator, &off_view));

    // 2. Create Offscreen VkRenderPass + VkFramebuffer
    VkAttachmentDescription att{};
    att.format         = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples        = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout    = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments    = &color_ref;

    VkSubpassDependency dep{};
    dep.srcSubpass    = 0;
    dep.dstSubpass    = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask  = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.attachmentCount = 1;
    rp_ci.pAttachments    = &att;
    rp_ci.subpassCount    = 1;
    rp_ci.pSubpasses      = &subpass;
    rp_ci.dependencyCount = 1;
    rp_ci.pDependencies   = &dep;
    check_vk_result(vkCreateRenderPass(g_Device, &rp_ci, g_Allocator, &render_pass));

    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fb_ci{};
    fb_ci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_ci.renderPass      = render_pass;
    fb_ci.attachmentCount = 1;
    fb_ci.pAttachments    = &off_view;
    fb_ci.width           = static_cast<uint32_t>(kWidth);
    fb_ci.height          = static_cast<uint32_t>(kHeight);
    fb_ci.layers          = 1;
    check_vk_result(vkCreateFramebuffer(g_Device, &fb_ci, g_Allocator, &fb));

    // 3. Host-Visible Readback Buffer + Command Pool/Buffer
    const VkDeviceSize readback_bytes = static_cast<VkDeviceSize>(kWidth) * static_cast<VkDeviceSize>(kHeight) * 4;
    VkBuffer read_buf                 = VK_NULL_HANDLE;
    VkDeviceMemory read_mem           = VK_NULL_HANDLE;
    VkBufferCreateInfo b_ci{};
    b_ci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    b_ci.size        = readback_bytes;
    b_ci.usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    b_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check_vk_result(vkCreateBuffer(g_Device, &b_ci, g_Allocator, &read_buf));

    VkMemoryRequirements b_req{};
    vkGetBufferMemoryRequirements(g_Device, read_buf, &b_req);
    VkMemoryAllocateInfo b_ai{};
    b_ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    b_ai.allocationSize  = b_req.size;
    b_ai.memoryTypeIndex = find_vk_memory_type(
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, b_req.memoryTypeBits);
    check_vk_result(vkAllocateMemory(g_Device, &b_ai, g_Allocator, &read_mem));
    check_vk_result(vkBindBufferMemory(g_Device, read_buf, read_mem, 0));

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = g_QueueFamily;
    check_vk_result(vkCreateCommandPool(g_Device, &pool_ci, g_Allocator, &cmd_pool));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cmd_ai{};
    cmd_ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_ai.commandPool        = cmd_pool;
    cmd_ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_ai.commandBufferCount = 1;
    check_vk_result(vkAllocateCommandBuffers(g_Device, &cmd_ai, &cmd));

    // 4. Initialize AudioEngine + Dear ImGui + ImGui_ImplVulkan
    stem::AudioEngine audio(44100);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io    = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.DisplaySize = ImVec2(static_cast<float>(kWidth), static_cast<float>(kHeight));
    const auto start_theme = opt.theme_slug.empty()
                                 ? stem::DawThemeId::MidnightStudio
                                 : stem::daw_theme_from_slug(opt.theme_slug);
    stem::WorkstationUI::apply_stem_theme(start_theme, false);
    configure_ui_fonts(io, 1.0f);

    ImGui_ImplVulkan_InitInfo init_info{};
    init_info.Instance                     = g_Instance;
    init_info.PhysicalDevice               = g_PhysicalDevice;
    init_info.Device                       = g_Device;
    init_info.QueueFamily                  = g_QueueFamily;
    init_info.Queue                        = g_Queue;
    init_info.DescriptorPool               = g_DescriptorPool;
    init_info.MinImageCount                = 2;
    init_info.ImageCount                   = 2;
    init_info.Allocator                    = g_Allocator;
    init_info.PipelineInfoMain.RenderPass  = render_pass;
    init_info.PipelineInfoMain.Subpass     = 0;
    init_info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init_info.CheckVkResultFn              = check_vk_result;
    ImGui_ImplVulkan_Init(&init_info);

    {
        stem::WorkstationUI ui(audio, opt.models_dir, opt.vulkan_device, opt.force_cpu);

        auto render_to_png = [&](const std::filesystem::path& out_png, int settle_frames = 4) {
            for (int f = 0; f < settle_frames; ++f) {
                io.DeltaTime   = 1.0f / 60.0f;
                io.DisplaySize = ImVec2(static_cast<float>(kWidth), static_cast<float>(kHeight));
                ImGui_ImplVulkan_NewFrame();
                ImGui::NewFrame();
                ui.render_frame();
                ImGui::Render();

                check_vk_result(vkResetCommandBuffer(cmd, 0));
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                check_vk_result(vkBeginCommandBuffer(cmd, &bi));

                const auto& th = stem::current_daw_theme();
                VkClearValue cv{};
                cv.color.float32[0] = th.bg_root.x;
                cv.color.float32[1] = th.bg_root.y;
                cv.color.float32[2] = th.bg_root.z;
                cv.color.float32[3] = 1.00f;

                VkRenderPassBeginInfo rpi{};
                rpi.sType                    = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpi.renderPass               = render_pass;
                rpi.framebuffer              = fb;
                rpi.renderArea.extent.width  = static_cast<uint32_t>(kWidth);
                rpi.renderArea.extent.height = static_cast<uint32_t>(kHeight);
                rpi.clearValueCount          = 1;
                rpi.pClearValues             = &cv;
                vkCmdBeginRenderPass(cmd, &rpi, VK_SUBPASS_CONTENTS_INLINE);
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
                vkCmdEndRenderPass(cmd);

                if (f + 1 == settle_frames) {
                    VkBufferImageCopy copy_reg{};
                    copy_reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    copy_reg.imageSubresource.layerCount = 1;
                    copy_reg.imageExtent = {static_cast<uint32_t>(kWidth), static_cast<uint32_t>(kHeight), 1};
                    vkCmdCopyImageToBuffer(cmd, off_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, read_buf, 1, &copy_reg);
                }

                check_vk_result(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{};
                si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers    = &cmd;
                check_vk_result(vkQueueSubmit(g_Queue, 1, &si, VK_NULL_HANDLE));
                check_vk_result(vkQueueWaitIdle(g_Queue));
            }

            void* mapped = nullptr;
            check_vk_result(vkMapMemory(g_Device, read_mem, 0, readback_bytes, 0, &mapped));
            const bool ok = write_rgba8_png(out_png, kWidth, kHeight, static_cast<const uint8_t*>(mapped));
            vkUnmapMemory(g_Device, read_mem);
            std::cout << "[stem] Wrote screenshot: " << out_png.string() << (ok ? " [OK]\n" : " [FAILED]\n");
        };

        render_to_png(opt.capture_screenshots_dir / "00_welcome_landing.png", 3);

        ui.open_settings(stem::SettingsTab::Models);
        render_to_png(opt.capture_screenshots_dir / "09_settings_models.png", 3);
        ui.set_settings_tab(stem::SettingsTab::Appearance);
        render_to_png(opt.capture_screenshots_dir / "10_settings_appearance.png", 3);
        ui.set_settings_tab(stem::SettingsTab::Separation);
        render_to_png(opt.capture_screenshots_dir / "11_settings_separation.png", 3);
        ui.set_settings_tab(stem::SettingsTab::Studio);
        render_to_png(opt.capture_screenshots_dir / "12_settings_studio.png", 3);
        ui.close_settings();

        if (!opt.open_path.empty()) {
            if (opt.open_path.extension() == ".stem" || opt.open_path.extension() == ".json") {
                ui.load_project_file(opt.open_path);
            } else {
                ui.start_open_audio_async(opt.open_path);
                bool captured_live_beat = false;
                while (ui.is_busy()) {
                    ImGui_ImplVulkan_NewFrame();
                    ImGuiIO& cur_io = ImGui::GetIO();
                    cur_io.DisplaySize = ImVec2(static_cast<float>(kWidth), static_cast<float>(kHeight));
                    cur_io.DeltaTime   = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    ui.render_frame();
                    ImGui::Render();
                    if (!captured_live_beat && ui.is_busy() &&
                        ui.active_view_stage() == stem::WorkflowStage::BeatSetup &&
                        !ui.project().session.source_beat_grid.bar_pivots.empty()) {
                        render_to_png(opt.capture_screenshots_dir / "15_live_beat_scan.png", 2);
                        captured_live_beat = true;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                ui.wait_for_worker();
                audio.seek_seconds(1.25);
                render_to_png(opt.capture_screenshots_dir / "01_stage1_beat_warp.png", 4);

                ui.start_separate_stems_async();
                bool captured_live_stems = false;
                int  live_sep_ticks      = 0;
                while (ui.is_busy()) {
                    ImGui_ImplVulkan_NewFrame();
                    ImGuiIO& cur_io = ImGui::GetIO();
                    cur_io.DisplaySize = ImVec2(static_cast<float>(kWidth), static_cast<float>(kHeight));
                    cur_io.DeltaTime   = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    ui.render_frame();
                    ImGui::Render();
                    ++live_sep_ticks;
                    // Capture mid-flight once ~25-40% of stems + live chords have streamed in
                    if (!captured_live_stems && ui.is_busy() &&
                        ui.project().session.harmony.analyzed &&
                        ui.project().session.harmony.chords.size() >= 16 &&
                        live_sep_ticks >= 14) {
                        render_to_png(opt.capture_screenshots_dir / "16_live_stem_extract.png", 2);
                        captured_live_stems = true;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                ui.wait_for_worker();
            }

            // Pump 2 frames so any post-load `need_zoom_to_fit_` settles before scrolling to the chorus
            for (int pf = 0; pf < 2; ++pf) {
                ImGui_ImplVulkan_NewFrame();
                ImGuiIO& cur_io = ImGui::GetIO();
                cur_io.DisplaySize = ImVec2(static_cast<float>(kWidth), static_cast<float>(kHeight));
                cur_io.DeltaTime   = 1.0f / 60.0f;
                ImGui::NewFrame();
                ui.render_frame();
                ImGui::Render();
            }

            auto& proj = ui.project();
            const double dur = std::max(2.0, proj.session.active_duration_sec());
            // Center Studio screenshots on an energetic full-band region (past quiet intros)
            const double focus_t = (dur > 40.0) ? std::clamp(dur * 0.28, 12.0, dur - 20.0)
                                                : std::min(dur * 0.20, 4.0);
            proj.ui.timeline_px_per_sec = 62.0f;
            proj.ui.timeline_scroll_s   = static_cast<float>(std::max(0.0, focus_t - 4.0));
            ui.set_timeline_scroll(proj.ui.timeline_scroll_s);
            proj.ui.loop_enabled    = true;
            proj.ui.loop_start_sec  = focus_t;
            proj.ui.loop_end_sec    = std::min(dur - 0.5, focus_t + 8.0);
            audio.set_loop(true, proj.ui.loop_start_sec, proj.ui.loop_end_sec);
            audio.seek_seconds(std::min(dur - 0.2, focus_t + 2.5));
            // Place a subtle demonstration duck region on a non-empty harmonic or vocal stem
            stem::StemKind duck_stem = stem::StemKind::Vocals;
            if (proj.session.stem_rms_db[static_cast<size_t>(duck_stem)] < -32.0f &&
                proj.session.stem_rms_db[static_cast<size_t>(stem::StemKind::EGuitar)] > -30.0f) {
                duck_stem = stem::StemKind::EGuitar;
            }
            proj.session.stem_duck_regions[static_cast<size_t>(duck_stem)].push_back(
                stem::DuckRegion{focus_t + 0.5, std::min(dur - 0.2, focus_t + 2.8), -18.0f, 35.0f});

            ui.select_stem(duck_stem);
            render_to_png(opt.capture_screenshots_dir / "02_studio_stems_chords.png", 4);

            ui.open_export_modal();
            render_to_png(opt.capture_screenshots_dir / "03_studio_export_modal.png", 4);
            // Close modal cleanly via Escape key on next frame
            io.AddKeyEvent(ImGuiKey_Escape, true);
            io.AddKeyEvent(ImGuiKey_Escape, false);

            stem::WorkstationUI::apply_stem_theme(stem::DawThemeId::ImpulseTracker, false);
            render_to_png(opt.capture_screenshots_dir / "04_theme_impulse_tracker.png", 4);

            stem::WorkstationUI::apply_stem_theme(stem::DawThemeId::PaperStudio, false);
            render_to_png(opt.capture_screenshots_dir / "05_theme_paper_studio.png", 4);

            proj.ui.show_silent_stems = true;
            stem::WorkstationUI::apply_stem_theme(stem::DawThemeId::MidnightStudio, false);
            render_to_png(opt.capture_screenshots_dir / "06_studio_all_extract.png", 4);

            proj.ui.show_silent_stems = false;
            stem::WorkstationUI::apply_stem_theme(stem::DawThemeId::CatppuccinMocha, false);
            render_to_png(opt.capture_screenshots_dir / "07_theme_catppuccin_mocha.png", 4);
            stem::WorkstationUI::apply_stem_theme(stem::DawThemeId::SolarizedLight, false);
            render_to_png(opt.capture_screenshots_dir / "08_theme_solarized_light.png", 4);
        }
    }

    check_vk_result(vkDeviceWaitIdle(g_Device));

    ImGui_ImplVulkan_Shutdown();
    ImGui::DestroyContext();

    vkDestroyCommandPool(g_Device, cmd_pool, g_Allocator);
    vkDestroyBuffer(g_Device, read_buf, g_Allocator);
    vkFreeMemory(g_Device, read_mem, g_Allocator);
    vkDestroyFramebuffer(g_Device, fb, g_Allocator);
    vkDestroyRenderPass(g_Device, render_pass, g_Allocator);
    vkDestroyImageView(g_Device, off_view, g_Allocator);
    vkDestroyImage(g_Device, off_img, g_Allocator);
    vkFreeMemory(g_Device, off_mem, g_Allocator);
    vkDestroyDescriptorPool(g_Device, g_DescriptorPool, g_Allocator);
    vkDestroyDevice(g_Device, g_Allocator);
    vkDestroyInstance(g_Instance, g_Allocator);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_termination_signal);
    std::signal(SIGTERM, handle_termination_signal);

    const GuiCliOptions opt = parse_cli(argc, argv);
    if (opt.headless_smoke_test) {
        return run_headless_smoke_test(opt);
    }
    if (!opt.capture_screenshots_dir.empty()) {
        return run_offscreen_screenshot_capture(opt);
    }

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "[stem] SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    const auto state_dir = stem::default_app_state_dir();
    stem::AppWindowState win_state;
    const float main_scale = std::max(1.0f, SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay()));
    win_state.width        = static_cast<int>(1540 * main_scale);
    win_state.height       = static_cast<int>(920 * main_scale);
    if (!opt.no_restore) {
        if (auto saved_win = stem::load_last_window_state(state_dir)) {
            win_state = *saved_win;
        }
    }

    const SDL_WindowFlags win_flags =
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    SDL_Window* window = SDL_CreateWindow(
        "Stem — Vulkan Audio Stem Splitter, Tempo Warp & Chord Studio",
        std::clamp(win_state.width, 960, 7680),
        std::clamp(win_state.height, 600, 4320),
        win_flags);
    if (!window) {
        std::fprintf(stderr, "[stem] SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    std::vector<const char*> vk_exts;
    {
        uint32_t ext_count = 0;
        const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&ext_count);
        for (uint32_t i = 0; i < ext_count; ++i) vk_exts.push_back(sdl_exts[i]);
    }
    setup_vulkan(vk_exts);

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(window, g_Instance, g_Allocator, &surface)) {
        std::fprintf(stderr, "[stem] SDL_Vulkan_CreateSurface failed: %s\n", SDL_GetError());
        return 1;
    }

    int fb_w = 0, fb_h = 0;
    SDL_GetWindowSizeInPixels(window, &fb_w, &fb_h);
    ImGui_ImplVulkanH_Window* wd = &g_MainWindowData;
    setup_vulkan_window(wd, surface, fb_w, fb_h);

    bool pos_valid = false;
    if (win_state.has_pos) {
        int disp_count = 0;
        if (SDL_DisplayID* disps = SDL_GetDisplays(&disp_count)) {
            for (int di = 0; di < disp_count; ++di) {
                SDL_Rect bounds{};
                if (SDL_GetDisplayUsableBounds(disps[di], &bounds)) {
                    if (win_state.x + 120 >= bounds.x && win_state.x <= bounds.x + bounds.w - 120 &&
                        win_state.y + 80 >= bounds.y && win_state.y <= bounds.y + bounds.h - 80) {
                        pos_valid = true;
                        break;
                    }
                }
            }
            SDL_free(disps);
        }
    }
    if (pos_valid) {
        SDL_SetWindowPosition(window, win_state.x, win_state.y);
    } else {
        SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    }
    if (win_state.maximized) {
        SDL_MaximizeWindow(window);
    }
    SDL_ShowWindow(window);
    SDL_RaiseWindow(window);

    // Initialize Real-Time Studio Audio Engine
    stem::AudioEngine audio_engine(44100);
    audio_engine.start_device();

    // Initialize Dear ImGui + Docking
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    std::string imgui_ini_path;
    if (!state_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(state_dir, ec);
        imgui_ini_path = (state_dir / "imgui.ini").string();
        io.IniFilename = imgui_ini_path.c_str();
    } else {
        io.IniFilename = nullptr;
    }
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    const auto initial_theme = opt.theme_slug.empty()
                                   ? stem::load_ui_theme_preference()
                                   : stem::daw_theme_from_slug(opt.theme_slug);
    stem::WorkstationUI::apply_stem_theme(initial_theme, false);
    ImGuiStyle& style   = ImGui::GetStyle();
    style.ScaleAllSizes(main_scale);
    configure_ui_fonts(io, main_scale);

    ImGui_ImplSDL3_InitForVulkan(window);
    ImGui_ImplVulkan_InitInfo init_info{};
    init_info.Instance                    = g_Instance;
    init_info.PhysicalDevice              = g_PhysicalDevice;
    init_info.Device                      = g_Device;
    init_info.QueueFamily                 = g_QueueFamily;
    init_info.Queue                       = g_Queue;
    init_info.PipelineCache               = g_PipelineCache;
    init_info.DescriptorPool              = g_DescriptorPool;
    init_info.MinImageCount               = g_MinImageCount;
    init_info.ImageCount                  = wd->ImageCount;
    init_info.Allocator                   = g_Allocator;
    init_info.PipelineInfoMain.RenderPass = wd->RenderPass;
    init_info.PipelineInfoMain.Subpass    = 0;
    init_info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init_info.CheckVkResultFn             = check_vk_result;
    ImGui_ImplVulkan_Init(&init_info);

    static constexpr SDL_DialogFileFilter kAudioFilters[] = {
        {"Audio & Stem Projects", "wav;mp3;flac;ogg;stem"},
        {"All Files", "*"},
    };
    static constexpr SDL_DialogFileFilter kProjectFilters[] = {
        {"Stem Project (.stem)", "stem;json"},
        {"All Files", "*"},
    };
    static constexpr SDL_DialogFileFilter kExportWavFilters[] = {
        {"WAV Audio (.wav)", "wav"},
        {"MP3 Audio (.mp3)", "mp3"},
        {"FLAC Lossless (.flac)", "flac"},
        {"All Files", "*"},
    };
    static constexpr SDL_DialogFileFilter kExportMp3Filters[] = {
        {"MP3 Audio (.mp3)", "mp3"},
        {"WAV Audio (.wav)", "wav"},
        {"FLAC Lossless (.flac)", "flac"},
        {"All Files", "*"},
    };
    static constexpr SDL_DialogFileFilter kExportFlacFilters[] = {
        {"FLAC Lossless (.flac)", "flac"},
        {"WAV Audio (.wav)", "wav"},
        {"MP3 Audio (.mp3)", "mp3"},
        {"All Files", "*"},
    };
    static constexpr SDL_DialogFileFilter kExportChordsFilters[] = {
        {"Markdown Chord Chart (.md)", "md"},
        {"All Files", "*"},
    };

    {
        stem::WorkstationUI workstation(audio_engine, opt.models_dir, opt.vulkan_device, opt.force_cpu);

        DialogCallbackContext cb_open_audio{&workstation, "open_audio"};
        DialogCallbackContext cb_open_proj{&workstation, "open_project"};
        DialogCallbackContext cb_save_proj{&workstation, "save_project"};
        DialogCallbackContext cb_exp_mix{&workstation, "export_mix"};
        DialogCallbackContext cb_exp_stems{&workstation, "export_stems"};
        DialogCallbackContext cb_exp_chords{&workstation, "export_chords"};

        workstation.set_dialog_hooks({
            [&]() { SDL_ShowOpenFileDialog(sdl_file_dialog_cb, &cb_open_audio, window, kAudioFilters, 2, nullptr, false); },
            [&]() { SDL_ShowOpenFileDialog(sdl_file_dialog_cb, &cb_open_proj, window, kProjectFilters, 2, nullptr, false); },
            [&]() { SDL_ShowSaveFileDialog(sdl_file_dialog_cb, &cb_save_proj, window, kProjectFilters, 2, "session.stem"); },
            [&]() {
                const auto fmt = workstation.export_format();
                const SDL_DialogFileFilter* flt = stem::export_format_is_mp3(fmt)
                                                      ? kExportMp3Filters
                                                      : ((fmt == stem::ExportFormat::Flac16 || fmt == stem::ExportFormat::Flac24)
                                                             ? kExportFlacFilters
                                                             : kExportWavFilters);
                const std::string def_name = workstation.suggested_export_filename();
                SDL_ShowSaveFileDialog(sdl_file_dialog_cb, &cb_exp_mix, window, flt, 4, def_name.c_str());
            },
            [&]() { SDL_ShowOpenFolderDialog(sdl_file_dialog_cb, &cb_exp_stems, window, nullptr, false); },
            [&]() {
                const auto& sp = workstation.project().session.source_path;
                const std::string def_name =
                    (sp.empty() ? std::string("chords") : stem::sanitize_song_backup_name(sp.stem().string())) + "_chords.md";
                SDL_ShowSaveFileDialog(sdl_file_dialog_cb, &cb_exp_chords, window, kExportChordsFilters, 2, def_name.c_str());
            },
        });

        workstation.enable_state_persistence(state_dir);
        workstation.enable_song_backup();
        workstation.set_window_state_provider([&]() { return win_state; });
        const bool models_already_ready = workstation.check_and_bootstrap_models_on_startup();
        if (!opt.no_restore) {
            // Restore lightweight UI preferences immediately (<1 ms) and load previous audio/stems
            // asynchronously in the background so Frame 1 presents and the window is visible right away!
            workstation.start_restore_last_state_async(/*restore_session=*/models_already_ready && opt.open_path.empty());
        }

        if (!opt.open_path.empty()) {
            workstation.enqueue_external_path(opt.open_path, "auto");
        }

        auto capture_normal_window_bounds = [&]() {
            const SDL_WindowFlags fl = SDL_GetWindowFlags(window);
            win_state.maximized      = (fl & SDL_WINDOW_MAXIMIZED) != 0;
            if (!win_state.maximized && (fl & SDL_WINDOW_MINIMIZED) == 0) {
                int wx = 0, wy = 0, ww = 0, wh = 0;
                SDL_GetWindowSize(window, &ww, &wh);
                if (ww >= 640 && wh >= 480) {
                    win_state.width  = ww;
                    win_state.height = wh;
                }
                if (SDL_GetWindowPosition(window, &wx, &wy)) {
                    win_state.x       = wx;
                    win_state.y       = wy;
                    win_state.has_pos = true;
                }
            }
        };

        bool done = false;
        std::string last_window_title = "Stem — Vulkan Audio Stem Splitter, Tempo Warp & Chord Studio";
        auto last_input_tp  = std::chrono::steady_clock::now();
        auto last_render_tp = last_input_tp;
        while (!done && !workstation.should_quit() && !g_SignalQuitRequested.load(std::memory_order_acquire)) {
            const auto loop_now      = std::chrono::steady_clock::now();
            const bool recent_input  = std::chrono::duration_cast<std::chrono::milliseconds>(loop_now - last_input_tp).count() < 350;
            const bool active_redraw = workstation.needs_continuous_redraw();
            const bool bg_gpu_only   = workstation.is_busy() && !audio_engine.is_playing() && !recent_input;

            SDL_Event event;
            bool got_event = false;
            if (!active_redraw && !recent_input) {
                // Truly idle: sleep cleanly with zero CPU/GPU spin, waking instantly on any OS/input event
                // or every 100ms for background completion / periodic autosave checks.
                got_event = SDL_WaitEventTimeout(&event, 100);
            } else if (bg_gpu_only) {
                // Background GPU separation running while user isn't interacting: pace UI to ~30 Hz so
                // ggml-vulkan owns the AMD GPU queues without 120-144 Hz graphics submission contention!
                const auto since_render_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(loop_now - last_render_tp).count();
                const int wait_ms = static_cast<int>(std::clamp<int64_t>(33 - since_render_ms, 1, 33));
                got_event = SDL_WaitEventTimeout(&event, wait_ms);
            } else {
                got_event = SDL_PollEvent(&event);
            }

            while (got_event) {
                last_input_tp = std::chrono::steady_clock::now();
                ImGui_ImplSDL3_ProcessEvent(&event);
                if (event.type == SDL_EVENT_QUIT) {
                    workstation.cancel_active_job();
                    done = true;
                } else if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                           event.window.windowID == SDL_GetWindowID(window)) {
                    workstation.cancel_active_job();
                    done = true;
                } else if ((event.type == SDL_EVENT_WINDOW_RESIZED ||
                            event.type == SDL_EVENT_WINDOW_MOVED ||
                            event.type == SDL_EVENT_WINDOW_MAXIMIZED ||
                            event.type == SDL_EVENT_WINDOW_RESTORED) &&
                           event.window.windowID == SDL_GetWindowID(window)) {
                    capture_normal_window_bounds();
                } else if (event.type == SDL_EVENT_DROP_FILE && event.drop.data != nullptr) {
                    workstation.enqueue_external_path(std::filesystem::path(event.drop.data), "drop");
                }
                got_event = SDL_PollEvent(&event);
            }

            if (done || workstation.should_quit() || g_SignalQuitRequested.load(std::memory_order_acquire)) {
                break;
            }

            if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) {
                SDL_Delay(25);
                continue;
            }

            last_render_tp = std::chrono::steady_clock::now();

            SDL_GetWindowSizeInPixels(window, &fb_w, &fb_h);
            if (fb_w > 0 && fb_h > 0 && (g_SwapChainRebuild || wd->Width != fb_w || wd->Height != fb_h)) {
                ImGui_ImplVulkan_SetMinImageCount(g_MinImageCount);
                ImGui_ImplVulkanH_CreateOrResizeWindow(
                    g_Instance, g_PhysicalDevice, g_Device, wd, g_QueueFamily, g_Allocator, fb_w, fb_h, g_MinImageCount, 0);
                wd->FrameIndex     = 0;
                g_SwapChainRebuild = false;
            }

            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplSDL3_NewFrame();
            ImGui::NewFrame();

            workstation.render_frame();

            const std::string desired_title = workstation.window_title();
            if (desired_title != last_window_title) {
                SDL_SetWindowTitle(window, desired_title.c_str());
                last_window_title = desired_title;
            }

            ImGui::Render();
            ImDrawData* draw_data      = ImGui::GetDrawData();
            const bool  is_minimized   = (draw_data->DisplaySize.x <= 0.0f || draw_data->DisplaySize.y <= 0.0f);
            const auto& th = stem::current_daw_theme();
            wd->ClearValue.color.float32[0] = th.bg_root.x;
            wd->ClearValue.color.float32[1] = th.bg_root.y;
            wd->ClearValue.color.float32[2] = th.bg_root.z;
            wd->ClearValue.color.float32[3] = 1.00f;
            if (!is_minimized) {
                frame_render(wd, draw_data);
                frame_present(wd);
            }
        }

        // Capture final window geometry before hiding, silence audio immediately for instant close feel,
        // stop any active GPU worker cleanly, then persist last state atomically (< 1 ms for JSON).
        capture_normal_window_bounds();
        workstation.cancel_active_job();
        audio_engine.stop_device();
        SDL_HideWindow(window);
        SDL_PumpEvents();
        workstation.shutdown_gracefully();
        workstation.save_last_state(&win_state, /*wait_for_cache=*/true);
    }

    audio_engine.stop_device();
    check_vk_result(vkDeviceWaitIdle(g_Device));

    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    ImGui_ImplVulkanH_DestroyWindow(g_Instance, g_Device, wd, g_Allocator);
    vkDestroySurfaceKHR(g_Instance, wd->Surface, g_Allocator);
    vkDestroyDescriptorPool(g_Device, g_DescriptorPool, g_Allocator);
    vkDestroyDevice(g_Device, g_Allocator);
    vkDestroyInstance(g_Instance, g_Allocator);

    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
