// C ABI shared by every cpp/*.cc file and mirrored in src/hailo/mod.rs.
//
// Conventions for every exported function:
//  - `extern "C"`, names prefixed `halo_`;
//  - returns int: 0 on success, otherwise a hailo_status code (e.g. 74 =
//    HAILO_OUT_OF_PHYSICAL_DEVICES) or one of the HALO_ERR_* values below,
//    with a NUL-terminated message written to `err[err_len]`;
//  - C++ objects cross as opaque pointers made by halo_*_open and freed by the
//    matching halo_*_close; never shared between threads;
//  - callbacks receive the caller's `void *user` and return nonzero to stop.
#pragma once

#include <hailo/hailort.hpp>

#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <string>

#define HALO_ERR_OTHER (-1)
#define HALO_ERR_UNSUPPORTED (-2)
#define HALO_ERR_ABORTED (-3)

// The process-wide VDevice, created once with group id "SHARED" and the
// scheduler on, so halod can share the chip with other Hailo processes.
struct HaloDevice {
    std::shared_ptr<hailort::VDevice> vdevice;
    // Serialises firmware control calls (identify, temperature).
    std::mutex control;
};

extern "C" {
// Streamed text (LLM/VLM deltas, ASR segment text). Nonzero return = abort.
typedef int (*halo_text_cb)(void *user, const char *text, size_t len);
}

namespace halo {

inline void set_err(char *err, size_t err_len, const std::string &msg)
{
    if (err && err_len) std::snprintf(err, err_len, "%s", msg.c_str());
}

// Runs `f` (returning int status), turning exceptions into status + message.
template <class F>
int guard(char *err, size_t err_len, F &&f)
{
    try {
        return f();
    } catch (const hailort::hailort_error &e) {
        set_err(err, err_len, e.what());
        return static_cast<int>(e.status());
    } catch (const std::exception &e) {
        set_err(err, err_len, e.what());
        return HALO_ERR_OTHER;
    } catch (...) {
        set_err(err, err_len, "unknown C++ exception");
        return HALO_ERR_OTHER;
    }
}

} // namespace halo
