fn main() {
    println!("cargo:rerun-if-changed=../Nanolize.ico");
    winresource::WindowsResource::new()
        .set_icon("../Nanolize.ico")
        .compile()
        .expect("Windows app icon");
}
