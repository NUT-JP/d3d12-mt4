use std::process::Command;

fn xcrun(args: &[&str]) -> String {
    let out = Command::new("xcrun")
        .args(args)
        .output()
        .expect("failed to invoke xcrun");
    assert!(
        out.status.success(),
        "xcrun {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("non-UTF8 xcrun output")
        .trim()
        .to_string()
}

fn main() {
    println!("cargo:rerun-if-changed=objc/mt4_bridge.h");
    println!("cargo:rerun-if-changed=objc/mt4_bridge.m");
    println!("cargo:rerun-if-env-changed=DOCS_RS");

    if std::env::var_os("DOCS_RS").is_some() {
        return;
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    assert!(
        target_os == "macos",
        "mt4-sys requires macOS 26+ with Xcode Metal 4 SDK headers (found target_os={target_os:?})"
    );

    let clang = xcrun(&["--sdk", "macosx", "--find", "clang"]);
    let sdk_path = xcrun(&["--sdk", "macosx", "--show-sdk-path"]);

    cc::Build::new()
        .compiler(&clang)
        .file("objc/mt4_bridge.m")
        .include("objc")
        .flag("-isysroot")
        .flag(&sdk_path)
        .flag("-fobjc-arc")
        .flag("-fobjc-abi-version=2")
        .flag("-mmacosx-version-min=26.0")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .compile("mt4_bridge");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=QuartzCore");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
}
