#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

use gpui::{
    actions, px, size, AppContext, Application, Bounds, KeyBinding, Menu, MenuItem, WindowBounds,
    WindowOptions,
};
use manga_remake_ui::app::MangaRemakeApp;
use manga_remake_ui::state::AppState;

actions!(manga_remake_ui, [Quit]);

fn main() {
    if std::env::args_os().any(|v| v == "--check-models") {
        if let Err(e) = check_models(std::env::args_os().any(|v| v == "--directml")) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }
    Application::new().run(|cx| {
        cx.on_action(|_: &Quit, cx| cx.quit());
        cx.bind_keys([KeyBinding::new("cmd-q", Quit, None)]);
        cx.set_menus(vec![Menu {
            name: "manga-remake-ui".into(),
            items: vec![MenuItem::action("退出 manga-remake-ui", Quit)],
        }]);
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let state = AppState::load_or_default();
        let theme = state.theme;

        let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
        let window_opts = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(gpui::TitlebarOptions {
                title: Some(concat!("manga-remake-ui v", env!("CARGO_PKG_VERSION")).into()),
                appears_transparent: false,
                traffic_light_position: None,
            }),
            ..Default::default()
        };

        let _ = cx.open_window(window_opts, |_window, cx| {
            cx.new(|cx| MangaRemakeApp::new(state, theme, cx))
        });
        cx.activate(true);
    });
}

// No GPUI window, user settings, network or user images are needed for a package smoke check.
fn check_models(gpu: bool) -> Result<(), Box<dyn std::error::Error>> {
    use manga_core::adapters::onnx::*;
    let resolve = |filename: &str| -> Result<std::path::PathBuf, Box<dyn std::error::Error>> { manga_core::adapters::resolve_model_path(filename, None).ok_or_else(|| format!("missing model: {filename}").into()) };




    let sessions = SessionManager::new();
    for descriptor in [
        matcher_resnet50_descriptor(),
        ctd_descriptor(),
        xfeat_descriptor(),
        dino_descriptor(),
    ] {
        let path = resolve(&descriptor.filename)?;
        verify_weight(&path)?;
        let loaded = sessions.get_or_load(&descriptor, &path, gpu, true)?;
        let diag = loaded.lock().map_err(|_| "session poisoned")?.diagnostic();
        println!(
            "{} {:?} {:?}",
            descriptor.filename, diag.actual_device, diag.device_warning
        );
        sessions.release_all();
    }
    for file in ["koharu.safetensors", "roma.pt"] {
        verify_weight(&resolve(file)?)?;
        println!("{file} SHA256 OK");
    }
    Ok(())
}
