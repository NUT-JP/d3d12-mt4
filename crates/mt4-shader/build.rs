//! Build script for `mt4-shader`.
//!
//! On `aarch64-apple-darwin`, compiles the tiny `x86_64` `dlopen` bridge helper
//! (`irconv_x86_64_helper.c`) using Xcode's `clang -arch x86_64` so `x86_64`-only
//! `D3DMetal.framework` dylibs (`libmetalirconverter.dylib` / `libdxilconv.dylib`)
//! can also be invoked via Rosetta 2 when an `arm64` slice is unavailable.
//! Zero compile-time link to LLVM or `libmetalirconverter`.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/irconv_x86_64_helper.c");
    println!("cargo:rerun-if-env-changed=DOCS_RS");

    if env::var_os("DOCS_RS").is_some() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if target_os == "macos" && target_arch == "aarch64" {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let helper_bin = out_dir.join("mt4_irconv_x86_64_helper");

        let status = Command::new("xcrun")
            .args([
                "--sdk",
                "macosx",
                "clang",
                "-arch",
                "x86_64",
                "-O2",
                "-Wall",
                "-Wextra",
                "src/irconv_x86_64_helper.c",
                "-o",
            ])
            .arg(&helper_bin)
            .status();

        if let Ok(st) = status {
            if st.success() {
                println!(
                    "cargo:rustc-env=MT4_IRCONV_X86_64_HELPER={}",
                    helper_bin.display()
                );
            }
        }
    }
}
