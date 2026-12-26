use crate::adapters::onnx::{
    expected_model_sha256, expected_model_size, resolve_model_path, sha256_file,
    user_config_models_dir,
};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const DEFAULT_REQUIRED_MODELS: &[&str] = &[
    "matcher_resnet50.onnx",
    "ctd.onnx",
    "xfeat_backbone.onnx",
    "xfeat_backbone.onnx.data",
    "koharu.safetensors",
    "roma.pt",
];

const GH_MIRRORS: &[&str] = &[
    "https://gh-proxy.com/",
    "https://ghproxy.net/",
    "https://mirror.ghproxy.com/",
];

const MODELS_RELEASE_BASE: &str =
    "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1";
const ROMA_RELEASE_URL: &str =
    "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt";

pub fn candidate_urls_for_model(filename: &str) -> Vec<String> {
    let mut urls = Vec::new();
    if let Ok(base) = std::env::var("MANGA_MODEL_BASE_URL") {
        let trimmed = base.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            urls.push(format!("{trimmed}/{filename}"));
        }
    }
    match filename {
        "koharu.safetensors" => {
            urls.push(
                "https://hf-mirror.com/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
                    .to_string(),
            );
            urls.push(
                "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
                    .to_string(),
            );
        }
        "roma.pt" => {
            for mirror in GH_MIRRORS {
                urls.push(format!("{mirror}{ROMA_RELEASE_URL}"));
            }
            urls.push(ROMA_RELEASE_URL.to_string());
        }
        "matcher_resnet50.onnx"
        | "ctd.onnx"
        | "xfeat_backbone.onnx"
        | "xfeat_backbone.onnx.data"
        | "dinov2_vits14.onnx" => {
            let direct = format!("{MODELS_RELEASE_BASE}/{filename}");
            for mirror in GH_MIRRORS {
                urls.push(format!("{mirror}{direct}"));
            }
            urls.push(direct);
        }
        _ => {}
    }
    urls
}

pub fn default_models_dir() -> PathBuf {
    user_config_models_dir().unwrap_or_else(|| PathBuf::from("models"))
}

fn is_inside_macos_app_bundle(exe_dir: &Path) -> bool {
    exe_dir.file_name().is_some_and(|n| n == "MacOS")
        && exe_dir
            .parent()
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == "Contents")
        && exe_dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.extension())
            .is_some_and(|ext| ext == "app")
}

pub fn writable_models_dir() -> PathBuf {
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            // Never write 1.6 GB of models inside a signed macOS `.app` bundle
            // (breaks codesign and gets wiped on app upgrade).
            if !is_inside_macos_app_bundle(exe_dir) {
                let candidate = exe_dir.join("models");
                if std::fs::create_dir_all(&candidate).is_ok() {
                    let probe = candidate.join(format!(".write_probe_{}", std::process::id()));
                    if std::fs::write(&probe, b"").is_ok() {
                        let _ = std::fs::remove_file(&probe);
                        return candidate;
                    }
                }
            }
        }
    }
    default_models_dir()
}

pub fn missing_models(filenames: &[&str], user_dir: Option<&Path>) -> Vec<String> {
    filenames
        .iter()
        .filter(|name| resolve_model_path(name, user_dir).is_none())
        .map(|name| (*name).to_string())
        .collect()
}

pub fn part_path_for_url(dest_dir: &Path, filename: &str, url: &str) -> PathBuf {
    let digest = crate::adapters::onnx::sha256_hex(url.as_bytes());
    dest_dir.join(format!("{filename}.{}.part", &digest[..12]))
}

fn should_remove_part_on_curl_failure(
    exit_code: Option<i32>,
    part_len: Option<u64>,
    expected_size: Option<u64>,
) -> bool {
    if exit_code == Some(33) {
        return true;
    }
    if let (Some(len), Some(exp)) = (part_len, expected_size) {
        if len > exp {
            return true;
        }
    }
    false
}

pub fn download_model_verified(filename: &str, dest_dir: &Path) -> Result<PathBuf, String> {
    let expected_sha = expected_model_sha256(filename)
        .ok_or_else(|| format!("未登记的模型 {filename}，无法校验 SHA-256"))?;
    let expected_size = expected_model_size(filename);
    let urls = candidate_urls_for_model(filename);
    if urls.is_empty() {
        return Err(format!("模型 {filename} 没有可用的下载地址"));
    }
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("无法创建模型目录 {}: {e}", dest_dir.display()))?;

    let dest = dest_dir.join(filename);
    let mut last_err = String::new();

    for url in &urls {
        let part_path = part_path_for_url(dest_dir, filename, url);
        #[cfg(windows)]
        let mut cmd = {
            use std::os::windows::process::CommandExt;
            let mut c = Command::new("curl.exe");
            c.creation_flags(0x08000000); // CREATE_NO_WINDOW
            c
        };
        #[cfg(not(windows))]
        let mut cmd = Command::new("curl");

        let status = cmd
            .args([
                "-fL",
                "--retry",
                "2",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "10240",
                "--speed-time",
                "60",
                "--max-time",
                "1800",
                "--continue-at",
                "-",
                "-o",
            ])
            .arg(&part_path)
            .arg(url)
            .status();

        match status {
            Ok(s) if s.success() => match sha256_file(&part_path) {
                Ok(actual_sha) if actual_sha.eq_ignore_ascii_case(&expected_sha) => {
                    if dest.exists() {
                        let _ = std::fs::remove_file(&dest);
                    }
                    std::fs::rename(&part_path, &dest).map_err(|e| {
                        let _ = std::fs::remove_file(&part_path);
                        format!("移动模型文件到 {} 失败: {e}", dest.display())
                    })?;
                    return Ok(dest);
                }
                Ok(actual_sha) => {
                    last_err = format!(
                        "{filename} SHA-256 校验不通过（实际 {actual_sha}，预期 {expected_sha}）"
                    );
                    let _ = std::fs::remove_file(&part_path);
                }
                Err(e) => {
                    last_err = format!("{filename} 读取哈希失败: {e}");
                    let _ = std::fs::remove_file(&part_path);
                }
            },
            Ok(s) => {
                last_err = format!("{filename} 下载失败（curl 退出码: {s}，地址: {url}）");
                let part_len = std::fs::metadata(&part_path).ok().map(|m| m.len());
                if should_remove_part_on_curl_failure(s.code(), part_len, expected_size) {
                    let _ = std::fs::remove_file(&part_path);
                }
            }
            Err(e) => {
                last_err = format!("启动 curl 失败: {e}");
            }
        }
    }

    Err(if last_err.is_empty() {
        format!("{filename} 所有镜像下载失败")
    } else {
        last_err
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_candidate_urls_order_and_mirrors() {
        let koharu = candidate_urls_for_model("koharu.safetensors");
        let koharu_tail = &koharu[koharu.len() - 2..];
        assert_eq!(
            koharu_tail[0],
            "https://hf-mirror.com/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
        );
        assert_eq!(
            koharu_tail[1],
            "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
        );

        let roma = candidate_urls_for_model("roma.pt");
        let roma_tail = &roma[roma.len() - 4..];
        assert!(roma_tail[0].starts_with("https://gh-proxy.com/"));
        assert!(roma_tail[1].starts_with("https://ghproxy.net/"));
        assert!(roma_tail[2].starts_with("https://mirror.ghproxy.com/"));
        assert_eq!(
            roma_tail[3],
            "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt"
        );

        let resnet = candidate_urls_for_model("matcher_resnet50.onnx");
        let resnet_tail = &resnet[resnet.len() - 4..];
        assert!(resnet_tail[0].starts_with("https://gh-proxy.com/"));
        assert!(resnet_tail[1].starts_with("https://ghproxy.net/"));
        assert!(resnet_tail[2].starts_with("https://mirror.ghproxy.com/"));
        assert_eq!(
            resnet_tail[3],
            "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1/matcher_resnet50.onnx"
        );
    }

    #[test]
    fn test_missing_models_empty_dir() {
        let tmp = std::env::temp_dir().join(format!(
            "manga_missing_models_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let nonexistent = "__definitely_missing_model_for_test__.onnx";
        let missing = missing_models(&[nonexistent], Some(&tmp));
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(missing, vec![nonexistent.to_string()]);
    }

    #[test]
    fn test_macos_app_bundle_detection() {
        assert!(is_inside_macos_app_bundle(Path::new(
            "/Applications/manga-remake-ui.app/Contents/MacOS"
        )));
        assert!(!is_inside_macos_app_bundle(Path::new(
            "/usr/local/bin"
        )));
        assert!(!is_inside_macos_app_bundle(Path::new(
            r"D:\manga-remake\dist\manga-remake-ui"
        )));
    }

    #[test]
    fn test_part_path_isolates_distinct_urls() {
        let dir = Path::new("models");
        let a = part_path_for_url(dir, "roma.pt", "https://mirror-a.example/roma.pt");
        let a2 = part_path_for_url(dir, "roma.pt", "https://mirror-a.example/roma.pt");
        let b = part_path_for_url(dir, "roma.pt", "https://mirror-b.example/roma.pt");
        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_string_lossy().ends_with(".part"));
    }

    #[test]
    fn test_should_remove_part_on_curl_failure() {
        // HTTP Range error (exit 33) or oversized file -> remove
        assert!(should_remove_part_on_curl_failure(Some(33), Some(100), Some(1000)));
        assert!(should_remove_part_on_curl_failure(Some(28), Some(1001), Some(1000)));
        // Normal timeout/interruption -> keep for resume
        assert!(!should_remove_part_on_curl_failure(Some(28), Some(500), Some(1000)));
        assert!(!should_remove_part_on_curl_failure(Some(56), Some(1000), Some(1000)));
        assert!(!should_remove_part_on_curl_failure(None, None, None));
    }
}
