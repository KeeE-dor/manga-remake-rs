use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../assets/app-icon.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is not set"),
    );
    let icon_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("app-icon.ico");
    let icon_path = icon_path
        .canonicalize()
        .unwrap_or(icon_path);

    if !icon_path.is_file() {
        panic!("application icon not found: {}", icon_path.display());
    }

    // Strip the Windows verbatim prefix (\\?\) so rc.exe accepts the quoted path.
    let icon_str = icon_path.to_string_lossy();
    let icon_clean = icon_str.strip_prefix(r"\\?\").unwrap_or(&icon_str);
    let icon_escaped = icon_clean.replace('\\', r"\\");

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is not set"));
    let rc_file = out_dir.join("manga-remaker-ui.rc");
    let out_res = out_dir.join("manga-remaker-ui.res");

    let pkg_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".into());
    let mut parts = pkg_version.split('.');
    let v_major: u32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0);
    let v_minor: u32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0);
    let v_patch: u32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0);
    let rc_content = format!(
        r#"1 ICON "{icon_escaped}"

1 VERSIONINFO
FILEVERSION {v_major},{v_minor},{v_patch},0
PRODUCTVERSION {v_major},{v_minor},{v_patch},0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "FileDescription", "manga-translator-rs\0"
            VALUE "FileVersion", "{pkg_version}\0"
            VALUE "OriginalFilename", "manga-remaker-ui.exe\0"
            VALUE "ProductName", "manga-translator-rs\0"
            VALUE "ProductVersion", "{pkg_version}\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#
    );

    std::fs::write(&rc_file, rc_content).expect("failed to write .rc resource script");

    let rc_exe = find_rc_exe().expect(
        "could not locate rc.exe in PATH or Windows Kits 10 bin directory",
    );

    let status = Command::new(&rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&out_res)
        .arg(&rc_file)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", rc_exe.display()));

    if !status.success() {
        panic!("rc.exe failed with status: {status}");
    }

    println!(
        "cargo:rustc-link-arg-bin=manga-remaker-ui={}",
        out_res.display()
    );
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let kits_bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let entries = std::fs::read_dir(kits_bin).ok()?;
    let mut best: Option<(Vec<u32>, PathBuf)> = None;

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let version: Vec<u32> = match name_str
            .split('.')
            .map(|p| p.parse::<u32>())
            .collect::<Result<Vec<u32>, _>>()
        {
            Ok(v) if !v.is_empty() => v,
            _ => continue,
        };
        let candidate = path.join("x64").join("rc.exe");
        if candidate.is_file() {
            let replace = match &best {
                None => true,
                Some((best_ver, _)) => version > *best_ver,
            };
            if replace {
                best = Some((version, candidate));
            }
        }
    }

    best.map(|(_, p)| p)
}
