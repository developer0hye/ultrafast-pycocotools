use std::{env, fs, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(legacy_polygon_rounding)");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    if arch != "aarch64" || !matches!(os.as_str(), "macos" | "linux") {
        return;
    }

    // The last pycocotools release for Python 3.8 is 2.0.7. Its ARM64
    // rasterizer rounds the multiply and add separately. Maturin supplies
    // the target Python configuration or interpreter for extension builds.
    for var in [
        "PYO3_CONFIG_FILE",
        "PYO3_CROSS_PYTHON_VERSION",
        "PYO3_PYTHON",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let legacy = if let Some(path) = env::var_os("PYO3_CONFIG_FILE") {
        println!("cargo:rerun-if-changed={}", path.to_string_lossy());
        fs::read_to_string(path)
            .expect("read the PyO3 target config")
            .lines()
            .any(|line| line.trim() == "version=3.8")
    } else if let Ok(version) = env::var("PYO3_CROSS_PYTHON_VERSION") {
        version == "3.8"
    } else if let Some(python) = env::var_os("PYO3_PYTHON") {
        let output = Command::new(python)
            .args([
                "-c",
                "import sys; sys.stdout.write('%d.%d' % sys.version_info[:2])",
            ])
            .output()
            .expect("run the Python interpreter selected by PyO3");
        assert!(output.status.success(), "read the PyO3 Python version");
        output.stdout == b"3.8"
    } else {
        false
    };
    if legacy {
        println!("cargo:rustc-cfg=legacy_polygon_rounding");
    }
}
