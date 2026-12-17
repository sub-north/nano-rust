fn main() {
    // Keep the app's original Windows resource path. The headless Linux
    // build has no GUI resources and never calls the resource compiler.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    println!("cargo:rerun-if-changed=../Nanolize.ico");
    winresource::WindowsResource::new()
        .set_icon("../Nanolize.ico")
        .compile()
        .expect("Windows app icon");
}
