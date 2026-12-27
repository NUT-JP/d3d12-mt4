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
    println!("cargo:rerun-if-changed=objc/m3_baseline.h");
    println!("cargo:rerun-if-changed=objc/m3_baseline.m");

    let clang = xcrun(&["--sdk", "macosx", "--find", "clang"]);
    let sdk_path = xcrun(&["--sdk", "macosx", "--show-sdk-path"]);

    cc::Build::new()
        .compiler(&clang)
        .file("objc/m3_baseline.m")
        .include("objc")
        .flag("-isysroot")
        .flag(&sdk_path)
        .flag("-fobjc-arc")
        .flag("-fobjc-abi-version=2")
        .flag("-mmacosx-version-min=26.0")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .compile("m3_baseline");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
}
