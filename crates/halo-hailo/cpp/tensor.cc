// Nets with several tensors in and out, through the InferModel API (Cohere
// Transcribe's encoder and decoder nets).
//
// One HaloTensorNet is one HEF configured on the shared VDevice, with a
// page-aligned DMA buffer per stream, bound once at open. The buffers keep
// the HEF's own element type (uint8 or uint16) and HailoRT's default host
// order: the Rust side quantizes the inputs and dequantizes the outputs
// itself with each stream's scale and zero point, writing and reading the
// bound buffers in place (no copy, and a rounding it controls). One thread
// at a time per net.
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
    float scale, zp;   // the stream's (first) quantization
    Buffer buf;
};

} // namespace

struct HaloTensorNet {
    // Destroyed bottom-up: bindings before the buffers they map, the
    // configured model, the device last. `model` is released once the net is
    // configured (see halo_tensor_net_open).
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
        for (auto &o : net->model->outputs()) {
            if (o.is_nms()) {
                halo::set_err(err, err_len, "tensor nets have no NMS outputs");
                return HALO_ERR_UNSUPPORTED;
            }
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
                auto q = s.get_quant_infos();
                st.scale = q.empty() ? 1.f : q[0].qp_scale;
                st.zp = q.empty() ? 0.f : q[0].qp_zp;
                st.buf = Buffer::create(s.get_frame_size(), BufferStorageParams::create_dma()).expect("buffer");
                std::memset(st.buf.data(), 0, st.buf.size());
                auto b = (is_in ? net->bindings.input(st.name) : net->bindings.output(st.name)).expect("binding");
                check(b.set_buffer(MemoryView(st.buf)), "bind");
                (is_in ? net->inputs : net->outputs).push_back(std::move(st));
            }
        }
        // The host-side InferModel holds a full copy of the HEF (the hRPC
        // client keeps it for metadata). Nothing here needs it once the net is
        // configured, and the configured net on the device keeps its own
        // reference to the device's HEF buffer, so release it: it is the size
        // of the HEF (hundreds of MB for large nets) in host RAM otherwise.
        net->model.reset();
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

// Stream `i`: name, shape {h, w, c}, quantization, and its bound buffer
// (`bytes` long; the element size is bytes / (h * w * c)). The buffer lives
// as long as the net.
extern "C" int halo_tensor_net_stream(const HaloTensorNet *net, int is_input, size_t i, char *name, size_t name_len,
    uint32_t *shape, float *scale, float *zp, uint8_t **data, size_t *bytes)
{
    const auto &v = is_input ? net->inputs : net->outputs;
    if (i >= v.size()) return HALO_ERR_OTHER;
    halo::set_err(name, name_len, v[i].name);
    std::memcpy(shape, v[i].shape, sizeof v[i].shape);
    *scale = v[i].scale;
    *zp = v[i].zp;
    *data = const_cast<uint8_t *>(v[i].buf.data());
    *bytes = v[i].buf.size();
    return 0;
}

// One frame with the bound buffers as they are. times_us: wait for room in
// the queue, then submit to done.
extern "C" int halo_tensor_net_run(HaloTensorNet *net, double *times_us, char *err, size_t err_len)
{
    using clk = std::chrono::steady_clock;
    return halo::guard(err, err_len, [&] {
        auto t0 = clk::now();
        check(net->configured.wait_for_async_ready(INFER_TIMEOUT), "wait for room in the queue");
        auto t1 = clk::now();
        auto job = net->configured.run_async(net->bindings).expect("run_async");
        check(job.wait(INFER_TIMEOUT), "wait for the frame");
        auto t2 = clk::now();
        if (times_us) {
            times_us[0] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            times_us[1] = std::chrono::duration<double, std::micro>(t2 - t1).count();
        }
        return 0;
    });
}
