// Classic vision nets through the InferModel API.
//
// A net is one HEF configured on the shared VDevice. Each HaloNet is a lane
// of it: its own page-aligned DMA buffers and bindings, bound once when the
// lane opens, on a configured model shared by every lane of the net
// (halo_net_open makes the first lane, halo_net_open_lane more). A lane is
// used by one thread at a time; lanes may infer concurrently from different
// threads. A lane waits for room in the net's queue and submits its frame
// under the net's own mutex, then waits for the frame without it, so the
// device queues and pipelines the frames of several lanes. Not through
// ConfiguredInferModel::run: in HailoRT 5.4.0 it keeps the configured
// model's mutex until its frame is done (ConfiguredInferModelBase::run), so
// lanes using it take turns. The configured model is released with the last
// lane.
//
// halo_net_infer copies the RGB frame in, runs it through the scheduler and
// copies every output out as float32:
//  - ordinary outputs are dequantized by HailoRT (format type FLOAT32, from
//    the HEF's UINT8 or UINT16, e.g. YOLOv8 pose keypoints), laid out as the
//    HEF says (NHWC, or NC for vectors);
//  - NMS outputs use HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS: for each class in
//    order a float32 box count, then that many hailo_bbox_float32_t
//    {y_min, x_min, y_max, x_max, score}, coordinates normalized to the input.
//    The classes are packed back to back; the frame is sized for the maximum
//    (classes * (1 + 5 * max_bboxes_per_class) floats).
//
// The NMS post-process (decoding the raw heads, then NMS) is an op of the
// HEF that HailoRT runs on the CPU. On the 10H that is the accelerator's own
// CPU: configure() sends the stream settings to hailort_server, which builds
// the pipeline there, and only the NMS output crosses PCIe. Its score
// threshold, IoU threshold and boxes per class can be set at open; the
// classes filter mask is not sent over hRPC in 5.4.0, so it is not offered.
#include "common.h"

#include <hailo/infer_model.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace hailort;

namespace {

// Generous: the scheduler may be busy with a long LLM turn or a whisper chunk.
constexpr auto INFER_TIMEOUT = std::chrono::seconds(30);

void check(hailo_status status, const char *what)
{
    if (status != HAILO_SUCCESS) throw hailort_error(status, what);
}

struct OutputDesc {
    std::string name;
    uint32_t shape[3];
    bool nms;
    size_t frame_size;
};

// What every lane of a net shares. Destroyed bottom-up: the configured model,
// the device last. `model` is released once the net is configured.
struct Shared {
    std::shared_ptr<VDevice> vdevice;
    std::shared_ptr<InferModel> model;
    ConfiguredInferModel configured;
    hailo_3d_image_shape_t input_shape{};
    size_t input_frame_size = 0;
    std::vector<OutputDesc> outputs;
    // Frames HailoRT queues for the net at once (0 if it did not say).
    size_t queue_size = 0;
    // Held by a lane while it waits for room in the queue and submits.
    std::mutex submit;
};

} // namespace

struct HaloNet {
    // Destroyed bottom-up: the bindings go before the buffers they map, and
    // the shared net (when this is its last lane) goes last.
    std::shared_ptr<Shared> net;
    Buffer input;
    std::vector<Buffer> outputs;
    ConfiguredInferModel::Bindings bindings;
};

namespace {

// A lane of `shared`: buffers sized from the descriptors, bound once.
std::unique_ptr<HaloNet> make_lane(std::shared_ptr<Shared> shared)
{
    auto lane = std::make_unique<HaloNet>();
    lane->net = std::move(shared);
    auto &net = *lane->net;
    lane->bindings = net.configured.create_bindings().expect("create_bindings");
    lane->input = Buffer::create(net.input_frame_size, BufferStorageParams::create_dma()).expect("input buffer");
    check(lane->bindings.input().expect("input binding").set_buffer(MemoryView(lane->input)), "bind input");
    lane->outputs.reserve(net.outputs.size());
    for (const auto &o : net.outputs) {
        lane->outputs.push_back(Buffer::create(o.frame_size, BufferStorageParams::create_dma()).expect("output buffer"));
        check(lane->bindings.output(o.name).expect("output binding").set_buffer(MemoryView(lane->outputs.back())),
            "bind output");
    }
    return lane;
}

} // namespace

// `batch_size` 0 leaves the batch to HailoRT (1 for multi-context nets);
// above 1 the scheduler runs up to that many queued frames through each
// context of a multi-context net before switching. The NMS settings apply
// to NMS outputs; a negative threshold or 0 boxes keeps the HEF's value.
extern "C" int halo_net_open(HaloDevice *dev, const char *hef, uint16_t batch_size, float nms_score_threshold,
    float nms_iou_threshold, uint32_t nms_max_boxes_per_class, HaloNet **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        auto net = std::make_shared<Shared>();
        net->vdevice = dev->vdevice;
        net->model = net->vdevice->create_infer_model(hef).expect("create_infer_model");
        if (net->model->inputs().size() != 1) {
            halo::set_err(err, err_len, "vision nets must have exactly one input");
            return HALO_ERR_UNSUPPORTED;
        }
        auto in = net->model->input().expect("input stream");
        in.set_format_type(HAILO_FORMAT_TYPE_UINT8);
        in.set_format_order(HAILO_FORMAT_ORDER_NHWC);
        net->input_shape = in.shape();
        if (net->input_shape.features != 3) {
            halo::set_err(err, err_len, "vision nets must take 3-channel images");
            return HALO_ERR_UNSUPPORTED;
        }
        for (auto &o : net->model->outputs()) {
            auto stream = net->model->output(o.name()).expect("output stream");
            stream.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
            if (!stream.is_nms()) continue;
            stream.set_format_order(HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS);
            if (nms_score_threshold >= 0) stream.set_nms_score_threshold(nms_score_threshold);
            if (nms_iou_threshold >= 0) stream.set_nms_iou_threshold(nms_iou_threshold);
            // Also shrinks the stream's NMS shape and frame size.
            if (nms_max_boxes_per_class > 0) stream.set_nms_max_proposals_per_class(nms_max_boxes_per_class);
        }
        if (batch_size > 0) net->model->set_batch_size(batch_size);

        net->configured = net->model->configure().expect("configure");
        auto queue_size = net->configured.get_async_queue_size();
        net->queue_size = queue_size ? *queue_size : 0;
        net->input_frame_size = in.get_frame_size();
        net->outputs.reserve(net->model->outputs().size());
        for (auto &o : net->model->outputs()) {
            OutputDesc desc{o.name(), {}, o.is_nms(), o.get_frame_size()};
            if (desc.nms) {
                auto nms = o.get_nms_shape().expect("nms shape");
                desc.shape[0] = nms.number_of_classes;
                desc.shape[1] = nms.max_bboxes_per_class;
                desc.shape[2] = 5;
            } else {
                auto s = o.shape();
                desc.shape[0] = s.height;
                desc.shape[1] = s.width;
                desc.shape[2] = s.features;
            }
            net->outputs.push_back(std::move(desc));
        }
        // Release the host-side InferModel and its full copy of the HEF; the
        // configured net does not need it (see halo_tensor_net_open).
        net->model.reset();
        *out = make_lane(std::move(net)).release();
        return 0;
    });
}

// Another lane of the net `net` belongs to, with buffers of its own.
extern "C" int halo_net_open_lane(const HaloNet *net, HaloNet **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        *out = make_lane(net->net).release();
        return 0;
    });
}

extern "C" void halo_net_close(HaloNet *net)
{
    delete net;
}

extern "C" void halo_net_input_shape(const HaloNet *net, uint32_t *h, uint32_t *w, uint32_t *c)
{
    *h = net->net->input_shape.height;
    *w = net->net->input_shape.width;
    *c = net->net->input_shape.features;
}

extern "C" size_t halo_net_output_count(const HaloNet *net)
{
    return net->net->outputs.size();
}

// Frames HailoRT queues for the net at once; 0 if unknown.
extern "C" size_t halo_net_queue_size(const HaloNet *net)
{
    return net->net->queue_size;
}

// Output `i`: name, shape ([classes, max_boxes, 5] for NMS, else [h, w, c])
// and length in floats.
extern "C" int halo_net_output_info(const HaloNet *net, size_t i, char *name, size_t name_len, uint32_t *shape,
    int *is_nms, size_t *floats)
{
    const auto &outputs = net->net->outputs;
    if (i >= outputs.size()) return HALO_ERR_OTHER;
    const auto &o = outputs[i];
    halo::set_err(name, name_len, o.name);
    std::memcpy(shape, o.shape, sizeof o.shape);
    *is_nms = o.nms ? 1 : 0;
    *floats = o.frame_size / sizeof(float);
    return 0;
}

// `rgb` must be exactly the input frame (h * w * 3 bytes); `outs[i]` must hold
// the float count halo_net_output_info reported for output i. Lanes of one
// net may call this at the same time; one lane may not.
extern "C" int halo_net_infer(HaloNet *lane, const uint8_t *rgb, size_t rgb_len, float *const *outs,
    const size_t *out_lens, size_t n_outs, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        if (rgb_len != lane->input.size() || n_outs != lane->outputs.size()) {
            halo::set_err(err, err_len, "input or output buffers do not match the net");
            return HALO_ERR_OTHER;
        }
        for (size_t i = 0; i < n_outs; i++) {
            if (out_lens[i] * sizeof(float) != lane->outputs[i].size()) {
                halo::set_err(err, err_len, "output buffer size mismatch");
                return HALO_ERR_OTHER;
            }
        }
        std::memcpy(lane->input.data(), rgb, rgb_len);
        auto &net = *lane->net;
        AsyncInferJob job;
        {
            std::lock_guard<std::mutex> lock(net.submit);
            check(net.configured.wait_for_async_ready(INFER_TIMEOUT), "wait for room in the queue");
            job = net.configured.run_async(lane->bindings).expect("run_async");
        }
        check(job.wait(INFER_TIMEOUT), "wait for the frame");
        for (size_t i = 0; i < n_outs; i++) {
            std::memcpy(outs[i], lane->outputs[i].data(), lane->outputs[i].size());
        }
        return 0;
    });
}

// Network groups in a HEF, read from the file without the device. Each one
// takes one of the device's context-switch slots once configured (26 on the
// 10H, shared by every process). Hef::create reads the HEF's header and
// metadata, not its weights: ~0.1 s for a 3 GB LLM.
extern "C" int halo_hef_network_groups(const char *hef, uint32_t *count, char *err, size_t err_len)
{
    *count = 0;
    return halo::guard(err, err_len, [&] {
        auto parsed = Hef::create(hef).expect("parse HEF");
        *count = static_cast<uint32_t>(parsed.get_network_groups_names().size());
        return 0;
    });
}
