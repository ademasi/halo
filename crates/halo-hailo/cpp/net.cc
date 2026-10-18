// Classic vision nets through the InferModel API.
//
// A HaloNet is one HEF configured on the shared VDevice, with page-aligned
// DMA buffers bound once at open. halo_net_infer copies the RGB frame in, runs
// one frame through the scheduler and copies every output out as float32:
//  - ordinary outputs are dequantized by HailoRT (format type FLOAT32, from
//    the HEF's UINT8 or UINT16, e.g. YOLOv8 pose keypoints), laid out as the
//    HEF says (NHWC, or NC for vectors);
//  - NMS outputs use HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS: for each class in
//    order a float32 box count, then that many hailo_bbox_float32_t
//    {y_min, x_min, y_max, x_max, score}, coordinates normalized to the input.
//    The classes are packed back to back; the frame is sized for the maximum
//    (classes * (1 + 5 * max_bboxes_per_class) floats).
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

struct Output {
    std::string name;
    uint32_t shape[3];
    bool nms;
    Buffer buf;
};

} // namespace

struct HaloNet {
    // Destroyed bottom-up: the bindings and configured model go before the
    // buffers they map, and the device goes last.
    std::shared_ptr<VDevice> vdevice;
    Buffer input;
    std::vector<Output> outputs;
    std::shared_ptr<InferModel> model;
    ConfiguredInferModel configured;
    ConfiguredInferModel::Bindings bindings;
    hailo_3d_image_shape_t input_shape{};
};

extern "C" int halo_net_open(HaloDevice *dev, const char *hef, HaloNet **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        auto net = std::make_unique<HaloNet>();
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
            if (stream.is_nms()) stream.set_format_order(HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS);
        }

        net->configured = net->model->configure().expect("configure");
        net->bindings = net->configured.create_bindings().expect("create_bindings");

        net->input = Buffer::create(in.get_frame_size(), BufferStorageParams::create_dma()).expect("input buffer");
        net->outputs.reserve(net->model->outputs().size());
        check(net->bindings.input().expect("input binding").set_buffer(MemoryView(net->input)), "bind input");
        for (auto &o : net->model->outputs()) {
            Output desc{o.name(), {}, o.is_nms(), Buffer::create(o.get_frame_size(), BufferStorageParams::create_dma()).expect("output buffer")};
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
            auto &bound = net->outputs.back();
            check(net->bindings.output(bound.name).expect("output binding").set_buffer(MemoryView(bound.buf)),
                "bind output");
        }
        *out = net.release();
        return 0;
    });
}

extern "C" void halo_net_close(HaloNet *net)
{
    delete net;
}

extern "C" void halo_net_input_shape(const HaloNet *net, uint32_t *h, uint32_t *w, uint32_t *c)
{
    *h = net->input_shape.height;
    *w = net->input_shape.width;
    *c = net->input_shape.features;
}

extern "C" size_t halo_net_output_count(const HaloNet *net)
{
    return net->outputs.size();
}

// Output `i`: name, shape ([classes, max_boxes, 5] for NMS, else [h, w, c])
// and length in floats.
extern "C" int halo_net_output_info(const HaloNet *net, size_t i, char *name, size_t name_len, uint32_t *shape,
    int *is_nms, size_t *floats)
{
    if (i >= net->outputs.size()) return HALO_ERR_OTHER;
    const auto &o = net->outputs[i];
    halo::set_err(name, name_len, o.name);
    std::memcpy(shape, o.shape, sizeof o.shape);
    *is_nms = o.nms ? 1 : 0;
    *floats = o.buf.size() / sizeof(float);
    return 0;
}

// `rgb` must be exactly the input frame (h * w * 3 bytes); `outs[i]` must hold
// the float count halo_net_output_info reported for output i.
extern "C" int halo_net_infer(HaloNet *net, const uint8_t *rgb, size_t rgb_len, float *const *outs,
    const size_t *out_lens, size_t n_outs, char *err, size_t err_len)
{
    return halo::guard(err, err_len, [&] {
        if (rgb_len != net->input.size() || n_outs != net->outputs.size()) {
            halo::set_err(err, err_len, "input or output buffers do not match the net");
            return HALO_ERR_OTHER;
        }
        for (size_t i = 0; i < n_outs; i++) {
            if (out_lens[i] * sizeof(float) != net->outputs[i].buf.size()) {
                halo::set_err(err, err_len, "output buffer size mismatch");
                return HALO_ERR_OTHER;
            }
        }
        std::memcpy(net->input.data(), rgb, rgb_len);
        check(net->configured.wait_for_async_ready(INFER_TIMEOUT), "wait_for_async_ready");
        check(net->configured.run(net->bindings, INFER_TIMEOUT), "run");
        for (size_t i = 0; i < n_outs; i++) {
            std::memcpy(outs[i], net->outputs[i].buf.data(), net->outputs[i].buf.size());
        }
        return 0;
    });
}
