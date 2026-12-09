// Nets with several float tensors in and out, through the InferModel API
// (Cohere Transcribe's encoder and decoder; cohere-hailo builds them).
//
// One HaloTensorNet is one HEF configured on the shared VDevice, with a
// page-aligned DMA buffer per stream, bound once at open. Every stream uses
// FLOAT32 user buffers: HailoRT quantizes the inputs and dequantizes the
// outputs with the HEF's own scales. Buffers are in the HEF's stream layout
// (h, w, c as halo_tensor_net_stream reports); the Rust side converts from
// the ONNX layouts. One thread at a time per net.
#include "common.h"

#include <hailo/infer_model.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace hailort;

namespace {

// Generous: the scheduler may be busy with a long LLM turn.
constexpr auto INFER_TIMEOUT = std::chrono::seconds(30);

void check(hailo_status status, const char *what)
{
    if (status != HAILO_SUCCESS) throw hailort_error(status, what);
}

struct Stream {
    std::string name;
    uint32_t shape[3]; // h, w, c
    Buffer buf;
};

} // namespace

struct HaloTensorNet {
    // Destroyed bottom-up: bindings before the buffers they map, the
    // configured model before the model, the device last.
    std::shared_ptr<VDevice> vdevice;
    std::shared_ptr<InferModel> model;
    ConfiguredInferModel configured;
    std::vector<Stream> inputs, outputs;
    ConfiguredInferModel::Bindings bindings;
};

extern "C" int halo_tensor_net_open(HaloDevice *dev, const char *hef, HaloTensorNet **out, char *err, size_t err_len)
{
    *out = nullptr;
    return halo::guard(err, err_len, [&] {
        auto net = std::make_unique<HaloTensorNet>();
        net->vdevice = dev->vdevice;
        net->model = net->vdevice->create_infer_model(hef).expect("create_infer_model");
        for (auto &i : net->model->inputs()) net->model->input(i.name()).expect("input").set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        for (auto &o : net->model->outputs()) {
            auto s = net->model->output(o.name()).expect("output");
            if (s.is_nms()) {
                halo::set_err(err, err_len, "tensor nets have no NMS outputs");
                return HALO_ERR_UNSUPPORTED;
            }
            s.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        }
        net->configured = net->model->configure().expect("configure");
        net->bindings = net->configured.create_bindings().expect("create_bindings");
        for (int is_in = 1; is_in >= 0; is_in--) {
            auto streams = is_in ? net->model->inputs() : net->model->outputs();
            for (auto &s : streams) {
                Stream st;
                st.name = s.name();
                auto sh = s.shape();
                st.shape[0] = sh.height;
                st.shape[1] = sh.width;
                st.shape[2] = sh.features;
                st.buf = Buffer::create(s.get_frame_size(), BufferStorageParams::create_dma()).expect("buffer");
                auto b = (is_in ? net->bindings.input(st.name) : net->bindings.output(st.name)).expect("binding");
                check(b.set_buffer(MemoryView(st.buf)), "bind");
                (is_in ? net->inputs : net->outputs).push_back(std::move(st));
            }
        }
        *out = net.release();
        return 0;
    });
}

extern "C" void halo_tensor_net_close(HaloTensorNet *net)
{
    delete net;
}

extern "C" size_t halo_tensor_net_count(const HaloTensorNet *net, int is_input)
{
    return is_input ? net->inputs.size() : net->outputs.size();
}

// Stream `i`: name, shape {h, w, c} and length in floats.
extern "C" int halo_tensor_net_stream(const HaloTensorNet *net, int is_input, size_t i, char *name, size_t name_len,
    uint32_t *shape, size_t *floats)
{
    const auto &v = is_input ? net->inputs : net->outputs;
    if (i >= v.size()) return HALO_ERR_OTHER;
    halo::set_err(name, name_len, v[i].name);
    std::memcpy(shape, v[i].shape, sizeof v[i].shape);
    *floats = v[i].buf.size() / sizeof(float);
    return 0;
}

// ins[i] / outs[i]: the float count of stream i, in stream order.
// times_us: copy-in, device (submit to done), copy-out.
extern "C" int halo_tensor_net_infer(HaloTensorNet *net, const float *const *ins, float *const *outs,
    double *times_us, char *err, size_t err_len)
{
    using clk = std::chrono::steady_clock;
    return halo::guard(err, err_len, [&] {
        auto t0 = clk::now();
        for (size_t i = 0; i < net->inputs.size(); i++)
            std::memcpy(net->inputs[i].buf.data(), ins[i], net->inputs[i].buf.size());
        auto t1 = clk::now();
        check(net->configured.wait_for_async_ready(INFER_TIMEOUT), "wait for room in the queue");
        auto job = net->configured.run_async(net->bindings).expect("run_async");
        check(job.wait(INFER_TIMEOUT), "wait for the frame");
        auto t2 = clk::now();
        for (size_t i = 0; i < net->outputs.size(); i++)
            std::memcpy(outs[i], net->outputs[i].buf.data(), net->outputs[i].buf.size());
        auto t3 = clk::now();
        if (times_us) {
            times_us[0] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            times_us[1] = std::chrono::duration<double, std::micro>(t2 - t1).count();
            times_us[2] = std::chrono::duration<double, std::micro>(t3 - t2).count();
        }
        return 0;
    });
}
