use crate::engine;
use anyhow::{Context, Result, bail};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path as FsPath, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::net::TcpListener;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    FindWindowW, FlashWindow, GetWindowThreadProcessId, IsIconic, SW_RESTORE, SetForegroundWindow,
    ShowWindow,
};

struct Session {
    dir: PathBuf,
    host: String,
    token: String,
    activity: Mutex<(Instant, bool, bool)>,
    serial: tokio::sync::Mutex<()>,
}

fn assets(path: &str) -> Option<(&'static str, &'static [u8])> {
    Some(match path {
        "/" => ("text/html", include_bytes!("../../index.html")),
        "/app.css" => ("text/css", include_bytes!("../../app.css")),
        "/app.js" => ("text/javascript", include_bytes!("../../app.js")),
        "/icon.png" => ("image/png", include_bytes!("../../icon.png")),
        "/theme.css" => (
            "text/css",
            include_bytes!("../../upstream/src/nanolize/assets/theme.css"),
        ),
        "/fonts.css" => (
            "text/css",
            include_bytes!("../../upstream/src/nanolize/assets/theme-assets.css"),
        ),
        _ => return None,
    })
}
async fn asset(
    State(s): State<Arc<Session>>,
    headers: HeaderMap,
    uri: axum::http::Uri,
) -> Response {
    if !local(&s, &headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Some((mime, data)) = assets(uri.path()) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    ([(header::CONTENT_TYPE,format!("{mime}; charset=utf-8")),
        (header::CACHE_CONTROL,"no-store".into()),
        (header::X_CONTENT_TYPE_OPTIONS,"nosniff".into()),
        (header::X_FRAME_OPTIONS,"DENY".into()),
        (header::REFERRER_POLICY,"no-referrer".into()),
        (header::CONTENT_SECURITY_POLICY, concat!("default-src 'none'; img-src 'self' data: blob:; ",
           "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; font-src data:; ",
           "connect-src 'self'; frame-src 'self' blob:; base-uri 'none'; form-action 'none'").into())],data).into_response()
}
fn local(s: &Session, headers: &HeaderMap) -> bool {
    headers.get("host").is_some_and(|v| v == s.host.as_str())
}
async fn api(
    State(s): State<Arc<Session>>,
    Path(action): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !local(&s, &headers)
        || headers
            .get("origin")
            .is_none_or(|v| v != format!("http://{}", s.host).as_str())
        || headers
            .get("x-session")
            .is_none_or(|v| v != s.token.as_str())
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error":"Reopen the Nanolize workspace."})),
        )
            .into_response();
    }
    *s.activity.lock().unwrap_or_else(|e| e.into_inner()) =
        (Instant::now(), true, action == "close");
    if matches!(action.as_str(), "ping" | "close") {
        return Json(json!({})).into_response();
    }
    let Ok(data) = serde_json::from_slice::<Value>(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"Invalid JSON."})),
        )
            .into_response();
    };
    if !data.is_object() {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let _guard = s.serial.lock().await;
    let dir = s.dir.clone();
    let result = tokio::task::spawn_blocking(move || engine::operate(&dir, &action, data)).await;
    let message = match result {
        Ok(Ok(payload)) => {
            return ([(header::CACHE_CONTROL, "no-store")], Json(payload)).into_response();
        }
        Ok(Err(err)) => format!("{err:#}"),
        Err(err) => err.to_string(),
    };
    (StatusCode::BAD_REQUEST, Json(json!({"error":message}))).into_response()
}

fn focus(pid_file: &FsPath) -> bool {
    let Some(pid) = fs::read_to_string(pid_file)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
    else {
        return false;
    };
    let title: Vec<u16> = "Nanolize — Native Rust test\0".encode_utf16().collect();
    // SAFETY: title is a live nul-terminated UTF-16 string. Check window ownership
    // before using the borrowed HWND, and never take ownership of the window.
    unsafe {
        let window = FindWindowW(std::ptr::null(), title.as_ptr());
        if window.is_null() {
            return false;
        }
        let mut owner = 0;
        GetWindowThreadProcessId(window, &mut owner);
        if owner != pid {
            return false;
        }
        if IsIconic(window) != 0 {
            ShowWindow(window, SW_RESTORE);
        }
        if SetForegroundWindow(window) == 0 {
            FlashWindow(window, 1);
        }
        true
    }
}
fn acquire(dir: &FsPath) -> Result<Option<File>> {
    let guard = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("workspace.lock"))?;
    for _ in 0..60 {
        match guard.try_lock() {
            Ok(()) => return Ok(Some(guard)),
            Err(std::fs::TryLockError::WouldBlock) => {
                if focus(&dir.join("window.pid")) {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    }
    bail!("Nanolize is already running.")
}

pub async fn run(test_server: bool) -> Result<()> {
    let dir = engine::app_dir()?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let shared = Arc::new(Session {
        dir,
        host: listener.local_addr()?.to_string(),
        token: format!(
            "{:032x}{:032x}",
            rand::random::<u128>(),
            rand::random::<u128>()
        ),
        activity: Mutex::new((Instant::now(), false, false)),
        serial: tokio::sync::Mutex::new(()),
    });
    let router = Router::new()
        .route("/", get(asset))
        .route("/{action}", get(asset).post(api))
        .layer(DefaultBodyLimit::max(16_000_000))
        .with_state(shared.clone());
    let url = format!("http://{}/#{}", shared.host, shared.token);
    let local = PathBuf::from(std::env::var_os("LOCALAPPDATA").context("Missing Local AppData")?);
    let profile = local.join("Nanolize-Native-Test");
    let _guard;
    let mut browser = None;
    if test_server {
        println!("{url}");
        std::io::stdout().flush()?;
    } else {
        fs::create_dir_all(&profile)?;
        let Some(lock) = acquire(&profile)? else {
            return Ok(());
        };
        _guard = lock;
        let child = Command::new(local.join("imput/Helium/Application/chrome.exe"))
            .arg(format!(
                "--user-data-dir={}",
                profile.join("Profile").display()
            ))
            .args([
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-mode",
                "--window-size=1240,860",
                "--class=NanolizeNative",
            ])
            .arg(format!("--app={url}"))
            .spawn()
            .context("Could not open Helium")?;
        fs::write(profile.join("window.pid"), child.id().to_string())?;
        browser = Some(child);
    }
    let shutdown = async move {
        loop {
            tokio::time::sleep(Duration::from_millis(400)).await;
            let (last, opened, closing) =
                *shared.activity.lock().unwrap_or_else(|e| e.into_inner());
            let age = last.elapsed();
            if closing && age > Duration::from_millis(1800) {
                break;
            }
            if !opened && age.as_secs() > 75 {
                break;
            }
            if test_server && opened && age.as_secs() >= 7 && shared.serial.try_lock().is_ok() {
                break;
            }
            if age.as_secs() > 3
                && browser
                    .as_mut()
                    .is_some_and(|b| matches!(b.try_wait(), Ok(Some(_))))
            {
                break;
            }
        }
    };
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await?;
    if !test_server {
        let _ = fs::remove_file(profile.join("window.pid"));
    }
    Ok(())
}
