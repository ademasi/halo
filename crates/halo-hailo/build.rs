//! With feature "hailo": compile every `cpp/*.cc` into one static library and
//! link libhailort. Each backend has its own `.cc` file, so adding one
//! needs no change here.

use std::path::PathBuf;

fn main() {
    println!("cargo::rerun-if-changed=cpp");
    if std::env::var_os("CARGO_FEATURE_HAILO").is_none() {
        return;
    }

    let mut sources: Vec<PathBuf> = std::fs::read_dir("cpp")
        .expect("cpp/ directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "cc"))
        .collect();
    sources.sort();
    for entry in std::fs::read_dir("cpp").expect("cpp/ directory").flatten() {
        println!("cargo::rerun-if-changed={}", entry.path().display());
    }

    let include = std::env::var("HAILORT_INCLUDE").unwrap_or_else(|_| "/usr/include".into());
    println!("cargo::rerun-if-env-changed=HAILORT_INCLUDE");
    println!("cargo::rerun-if-env-changed=HAILORT_LIB");

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(&include)
        .include("cpp")
        .files(&sources)
        .flag_if_supported("-Wno-unused-parameter")
        .compile("halo_hailo_shim");

    if let Ok(lib) = std::env::var("HAILORT_LIB") {
        println!("cargo::rustc-link-search=native={lib}");
    }
    println!("cargo::rustc-link-lib=dylib=hailort");
}
