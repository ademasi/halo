// GenAI shim: shared VDevice, Speech2Text, LLM, VLM.
//
// Chunking, retries, stop sequences and message shaping live in Rust
// (src/hailo/genai.rs); this file is a thin, exception-safe layer over the
// HailoRT C++ API.
#include "common.h"

#include <hailo/genai/llm/llm.hpp>
#include <hailo/genai/speech2text/speech2text.hpp>
#include <hailo/genai/vlm/vlm.hpp>
#include <hailo/hailort_common.hpp>
#include <hailo/hailort_defaults.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

using namespace hailort;

namespace {

// The first token can wait behind a long prefill or another process's work
// on the shared chip; 10 s (the API default) is too tight for that.
constexpr auto READ_TIMEOUT = std::chrono::seconds(120);

void check(hailo_status status, const char *what)
{
    // The Rust side appends the numeric status.
    if (status != HAILO_SUCCESS) throw hailort_error(status, std::string(what) + ": " + hailo_get_status_message(status));
}

template <class T>
T take(Expected<T> &&e, const char *what)
{
    if (!e) check(e.status(), what);
    return e.release();
}

Device &physical(HaloDevice *dev)
{
    auto devices = take(dev->vdevice->get_physical_devices(), "get_physical_devices");
    if (devices.empty()) throw hailort_error(HAILO_NOT_FOUND, "the VDevice has no physical device");
    return devices.front().get();
}

// Buffers handed to Speech2Text/VLM must be DMA-able.
Buffer dma_copy(const void *data, size_t size)
{
    auto buf = take(Buffer::create(size, BufferStorageParams::create_dma()), "Buffer::create");
    std::memcpy(buf.data(), data, size);
    return buf;
}

std::vector<std::string> strings(const char *const *ptrs, const size_t *lens, size_t n)
{
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; i++) out.emplace_back(ptrs[i], lens[i]);
    return out;
}

} // namespace

// ---------------------------------------------------------------- device

extern "C" int halo_hailort_version(char *out, size_t out_len, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        hailo_version_t v{};
        check(hailo_get_library_version(&v), "hailo_get_library_version");
        std::snprintf(out, out_len, "%u.%u.%u", v.major, v.minor, v.revision);
        return 0;
    });
}

extern "C" int halo_device_open(const char *group_id, HaloDevice **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        auto params = HailoRTDefaults::get_vdevice_params();
        params.group_id = group_id;
        params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;
        auto dev = std::make_unique<HaloDevice>();
        dev->vdevice = take(VDevice::create_shared(params), "VDevice::create_shared");
        *out = dev.release();
        return 0;
    });
}

extern "C" void halo_device_close(HaloDevice *dev)
{
    delete dev;
}

extern "C" int halo_device_info(HaloDevice *dev, char *arch, size_t arch_len, char *fw, size_t fw_len, char *err,
    size_t err_len)
{
    halo::set_err(arch, arch_len, "");
    halo::set_err(fw, fw_len, "");
    return halo::guard(err, err_len, [&] {
        std::lock_guard<std::mutex> lock(dev->control);
        auto id = take(physical(dev).identify(), "identify");
        halo::set_err(arch, arch_len, HailoRTCommon::get_device_arch_str(id.device_architecture));
        std::snprintf(fw, fw_len, "%u.%u.%u", id.fw_version.major, id.fw_version.minor, id.fw_version.revision);
        return 0;
    });
}

extern "C" int halo_device_temperature(HaloDevice *dev, float *celsius, char *err, size_t err_len)
{
    *celsius = 0;
    return halo::guard(err, err_len, [&] {
        std::lock_guard<std::mutex> lock(dev->control);
        auto t = take(physical(dev).get_chip_temperature(), "get_chip_temperature");
        *celsius = std::max(t.ts0_temperature, t.ts1_temperature);
        return 0;
    });
}

// Memory of the accelerator's own Linux (total − available), in KiB, read over
// the device connection halod already holds: a new Device per reading (as
// `hailortcli monitor` opens) costs the 10H a session each time.
extern "C" int halo_device_memory(HaloDevice *dev, int64_t *used_kib, int64_t *total_kib, char *err, size_t err_len)
{
    *used_kib = -1;
    *total_kib = -1;
    return halo::guard(err, err_len, [&] {
        std::lock_guard<std::mutex> lock(dev->control);
        auto s = take(physical(dev).query_performance_stats(), "query_performance_stats");
        *used_kib = s.ram_size_used;
        *total_kib = s.ram_size_total;
        return 0;
    });
}

// ---------------------------------------------------------------- speech2text

struct HaloAsr {
    genai::Speech2Text s2t;
    genai::Speech2TextGeneratorParams defaults;
};

extern "C" {
// One segment of a generate call, times relative to the buffer start.
typedef void (*halo_segment_cb)(void *user, float start, float end, const char *text, size_t len);
}

extern "C" int halo_asr_open(HaloDevice *dev, const char *hef, HaloAsr **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        auto s2t = take(genai::Speech2Text::create(dev->vdevice, genai::Speech2TextParams(hef)), "Speech2Text::create");
        auto defaults = take(s2t.create_generator_params(), "create_generator_params");
        *out = new HaloAsr{std::move(s2t), defaults};
        return 0;
    });
}

extern "C" void halo_asr_close(HaloAsr *asr)
{
    delete asr;
}

extern "C" float halo_asr_default_penalty(HaloAsr *asr)
{
    return asr->defaults.repetition_penalty();
}

// One generate call over `pcm` (16 kHz mono). `language` "" = auto-detect;
// `repetition_penalty` <= 0 keeps the HEF default.
extern "C" int halo_asr_generate(HaloAsr *asr, const float *pcm, size_t samples, const char *language, int translate,
    float repetition_penalty, halo_segment_cb cb, void *user, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        auto params = asr->defaults;
        check(params.set_task(translate ? genai::Speech2TextTask::TRANSLATE : genai::Speech2TextTask::TRANSCRIBE), "set_task");
        check(params.set_language(language), "set_language");
        if (repetition_penalty > 0) check(params.set_repetition_penalty(repetition_penalty), "set_repetition_penalty");
        auto buf = dma_copy(pcm, samples * sizeof(float));
        auto segments = take(asr->s2t.generate_all_segments(MemoryView(buf), params), "generate_all_segments");
        for (const auto &s : segments) cb(user, s.start_sec, s.end_sec, s.text.data(), s.text.size());
        return 0;
    });
}

// ---------------------------------------------------------------- llm / vlm
//
// Measured on HailoRT 5.4.0 (Qwen2.5-1.5B, Qwen2-VL-2B):
//  - the end-of-turn token comes back from read() as text ("<|im_end|>");
//  - after abort() generation_status() still says GENERATING;
//  - a prompt longer than the context is NOT rejected: the model silently
//    produces garbage, so the Rust side counts the prompt first.

// Mirrors the Rust `HaloGenParams`; out-of-range values mean "model default".
struct HaloGenParams {
    uint32_t max_tokens;
    float temperature; // < 0: default; 0: greedy
    float top_p;       // <= 0: default
    uint32_t top_k;    // 0: default
    int64_t seed;      // < 0: default (random)
};

struct HaloGenResult {
    uint32_t context_used; // prompt + every token read
    uint32_t reads;        // tokens read, end-of-turn token included
    uint32_t emitted;      // tokens passed to the callback
    int finish;            // 0 stop, 1 length, 2 aborted
};

// Exactly one of `llm`/`vlm` is set.
struct HaloLlm {
    std::optional<genai::LLM> llm;
    std::optional<genai::VLM> vlm;
    std::vector<std::string> stop_tokens;

    template <class F>
    auto with(F &&f)
    {
        return llm ? f(*llm) : f(*vlm);
    }
};

namespace {

template <class M>
genai::LLMGeneratorParams generator_params(M &model, const HaloGenParams &p)
{
    auto g = take(model.create_generator_params(), "create_generator_params");
    check(g.set_max_generated_tokens(p.max_tokens), "set_max_generated_tokens");
    if (p.temperature == 0) {
        check(g.set_do_sample(false), "set_do_sample");
    } else if (p.temperature > 0) {
        check(g.set_do_sample(true), "set_do_sample");
        check(g.set_temperature(p.temperature), "set_temperature");
    }
    if (p.top_p > 0) check(g.set_top_p(p.top_p), "set_top_p");
    if (p.top_k > 0) check(g.set_top_k(p.top_k), "set_top_k");
    if (p.seed >= 0) check(g.set_seed(static_cast<uint32_t>(p.seed)), "set_seed");
    return g;
}

// Streams every token but the end-of-turn token to `cb`; a nonzero return
// aborts the generation.
void stream(HaloLlm &model, genai::LLMGeneratorCompletion &completion, halo_text_cb cb, void *user, HaloGenResult *out)
{
    using Status = genai::LLMGeneratorCompletion::Status;
    const auto &stops = model.stop_tokens;
    while (completion.generation_status() == Status::GENERATING) {
        auto token = take(completion.read(READ_TIMEOUT), "read");
        if (token.empty()) continue;
        out->reads++;
        if (std::find(stops.begin(), stops.end(), token) != stops.end()) continue;
        out->emitted++;
        if (cb(user, token.data(), token.size()) != 0) {
            check(completion.abort(), "abort");
            out->finish = 2;
            return;
        }
    }
    out->finish = completion.generation_status() == Status::MAX_TOKENS_REACHED ? 1 : 0;
}

} // namespace

extern "C" int halo_llm_open(HaloDevice *dev, const char *hef, int vision, HaloLlm **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        auto model = std::make_unique<HaloLlm>();
        if (vision) model->vlm.emplace(take(genai::VLM::create(dev->vdevice, genai::VLMParams(hef)), "VLM::create"));
        else model->llm.emplace(take(genai::LLM::create(dev->vdevice, genai::LLMParams(hef)), "LLM::create"));
        model->with([&](auto &m) {
            // Requests are stateless (the context is cleared before each
            // one), so the text injected after an abort or max_tokens is
            // wasted work.
            check(m.set_generation_recovery_sequence(""), "set_generation_recovery_sequence");
            model->stop_tokens = take(m.get_stop_tokens(), "get_stop_tokens");
        });
        *out = model.release();
        return 0;
    });
}

extern "C" void halo_llm_close(HaloLlm *model)
{
    delete model;
}

extern "C" int halo_llm_max_context(HaloLlm *model, uint32_t *out, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        *out = static_cast<uint32_t>(model->with([](auto &m) { return take(m.max_context_capacity(), "max_context_capacity"); }));
        return 0;
    });
}

// The model's Jinja chat template, handed to `cb` in one piece.
extern "C" int halo_llm_prompt_template(HaloLlm *model, halo_text_cb cb, void *user, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        auto tpl = model->with([](auto &m) { return take(m.prompt_template(), "prompt_template"); });
        cb(user, tpl.data(), tpl.size());
        return 0;
    });
}

// (height, width, channels) of a VLM input frame; frames are uint8 RGB HWC.
extern "C" int halo_vlm_frame_shape(HaloLlm *model, uint32_t *h, uint32_t *w, uint32_t *c, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        if (!model->vlm) {
            halo::set_err(err, err_len, "not a VLM");
            return HALO_ERR_UNSUPPORTED;
        }
        const auto &vlm = *model->vlm;
        const auto &shape = vlm.input_frame_shape();
        if (vlm.input_frame_format_type() != HAILO_FORMAT_TYPE_UINT8 ||
            vlm.input_frame_format_order() != HAILO_FORMAT_ORDER_NHWC || shape.features != 3) {
            halo::set_err(err, err_len, "VLM frame format is not uint8 RGB HWC: " +
                HailoRTCommon::get_format_type_str(vlm.input_frame_format_type()) + " " +
                HailoRTCommon::get_format_order_str(vlm.input_frame_format_order()) + " x" +
                std::to_string(shape.features));
            return HALO_ERR_UNSUPPORTED;
        }
        *h = shape.height;
        *w = shape.width;
        *c = shape.features;
        return 0;
    });
}

extern "C" int halo_llm_tokenize(HaloLlm *model, const char *text, size_t len, uint32_t *count, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        std::string s(text, len);
        *count = static_cast<uint32_t>(model->with([&](auto &m) { return take(m.tokenize(s), "tokenize").size(); }));
        return 0;
    });
}

// Clears the context, then generates from `messages` (JSON, one per message)
// with `tools` (LLM only) and `frames` (VLM only, each exactly the frame
// size). Every token goes to `cb`; nonzero aborts.
extern "C" int halo_llm_generate(HaloLlm *model, const char *const *messages, const size_t *message_lens, size_t n_messages,
    const char *const *tools, const size_t *tool_lens, size_t n_tools, const uint8_t *const *frames, size_t n_frames,
    const HaloGenParams *params, halo_text_cb cb, void *user, HaloGenResult *out, char *err, size_t err_len)
{
    *out = HaloGenResult{0, 0, 0, 0};
    return halo::guard(err, err_len, [&] {
        auto msgs = strings(messages, message_lens, n_messages);
        if (model->llm) {
            auto &llm = *model->llm;
            check(llm.clear_context(), "clear_context");
            auto g = generator_params(llm, *params);
            auto completion = take(llm.generate(g, msgs, strings(tools, tool_lens, n_tools)), "generate");
            stream(*model, completion, cb, user, out);
            out->context_used = static_cast<uint32_t>(take(llm.get_context_usage_size(), "get_context_usage_size"));
            return 0;
        }
        auto &vlm = *model->vlm;
        if (n_tools) {
            halo::set_err(err, err_len, "VLM models do not take tools");
            return HALO_ERR_UNSUPPORTED;
        }
        std::vector<Buffer> buffers;
        std::vector<MemoryView> views;
        buffers.reserve(n_frames);
        for (size_t i = 0; i < n_frames; i++) {
            buffers.push_back(dma_copy(frames[i], vlm.input_frame_size()));
            views.emplace_back(buffers.back());
        }
        check(vlm.clear_context(), "clear_context");
        auto g = generator_params(vlm, *params);
        auto completion = take(vlm.generate(g, msgs, views), "generate");
        stream(*model, completion, cb, user, out);
        out->context_used = static_cast<uint32_t>(take(vlm.get_context_usage_size(), "get_context_usage_size"));
        return 0;
    });
}
