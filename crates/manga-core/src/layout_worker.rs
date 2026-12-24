use image::{GrayImage, RgbImage};
use std::{
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};
pub struct Worker {
    child: Child,
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
pub struct Detection {
    pub top: RgbImage,
    pub mask: GrayImage,
    pub text: GrayImage,
    pub cuda: bool,
    pub counts: [u32; 2],
}
fn resolve_python_executable() -> io::Result<PathBuf> {
    let hint = "请设置环境变量 MANGA_LAYOUT_PYTHON 指向可用的 python.exe，或将运行时放置于程序目录的 python/ 或 venv/Scripts/ 下";
    if let Some(env_py) = std::env::var_os("MANGA_LAYOUT_PYTHON").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_py);
        if path.is_file() {
            return Ok(path);
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "环境变量 MANGA_LAYOUT_PYTHON 指定的 Python 不存在: {}。{hint}",
                path.display()
            ),
        ));
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            for rel in [
                "python/python.exe",
                "venv/Scripts/python.exe",
                "python/bin/python3",
                "venv/bin/python",
            ] {
                let candidate = exe_dir.join(rel);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    if let Some(conda_prefix) = std::env::var_os("CONDA_PREFIX").filter(|v| !v.is_empty()) {
        let prefix = PathBuf::from(conda_prefix);
        for rel in ["python.exe", "bin/python"] {
            let candidate = prefix.join(rel);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    if let Some(paths) = std::env::var_os("PATH") {
        let names: &[&str] = if cfg!(windows) {
            &["python.exe", "python"]
        } else {
            &["python3", "python"]
        };
        for dir in std::env::split_paths(&paths) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("未找到可用的 Python 解释器（用于 Koharu/RoMa 布局推理）。{hint}"),
    ))
}

fn format_dependency_preflight_error(
    python: &Path,
    exit_code: Option<i32>,
    stdout: &str,
    stderr: &str,
) -> String {
    let stderr_trim = stderr.trim();
    let stdout_trim = stdout.trim();
    let missing_line = stderr_trim
        .lines()
        .find(|line| line.starts_with("MISSING_DEPS:"));
    let detail = if let Some(line) = missing_line {
        let mods = line.trim_start_matches("MISSING_DEPS:").trim();
        format!("缺少依赖: {mods}")
    } else if !stderr_trim.is_empty() {
        let summary: Vec<&str> = stderr_trim.lines().take(4).collect();
        format!("错误摘要: {}", summary.join(" | "))
    } else if !stdout_trim.is_empty() {
        let summary: Vec<&str> = stdout_trim.lines().take(4).collect();
        format!("输出摘要: {}", summary.join(" | "))
    } else {
        format!("子进程异常退出（退出码: {:?}）", exit_code)
    };
    format!(
        "Python 依赖预检失败（当前解释器: {}）。{detail}。请设置环境变量 MANGA_LAYOUT_PYTHON 指向已安装 torch / rfdetr / safetensors / opencv-python 的 Python 解释器",
        python.display()
    )
}

fn preflight_python_dependencies(python: &Path, script: &Path) -> io::Result<()> {
    let mut cmd = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let output = cmd
        .args(["-I", "-S", "-B", "-u"])
        .arg(script)
        .arg("--check-deps")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "执行 Python 依赖预检失败（当前解释器: {}）: {e}。请设置环境变量 MANGA_LAYOUT_PYTHON 指向已安装 torch / rfdetr / safetensors / opencv-python 的 Python 解释器",
                    python.display()
                ),
            )
        })?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(io::Error::other(format_dependency_preflight_error(
            python,
            output.status.code(),
            &stdout,
            &stderr,
        )));
    }
    Ok(())
}

impl Worker {
    pub fn start() -> io::Result<Self> {
        let weights = crate::adapters::resolve_model_path("koharu.safetensors", None)
            .ok_or_else(|| io::Error::other("缺少 models/koharu.safetensors"))?;
        let root = weights
            .parent()
            .and_then(|v| v.parent())
            .ok_or_else(|| io::Error::other("模型目录错误"))?
            .canonicalize()?;
        let script = root.join("scripts/koharu_layout.py");
        if !script.is_file() {
            return Err(io::Error::other("缺少 scripts/koharu_layout.py"));
        }
        let python = resolve_python_executable()?;
        preflight_python_dependencies(&python, &script)?;
        let mut cmd = Command::new(&python);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let child = cmd
            .args(["-I", "-S", "-B", "-u"])
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "启动 Python 推理进程失败 ({}): {e}。请检查运行环境或通过环境变量 MANGA_LAYOUT_PYTHON 指定正确的 python.exe",
                        python.display()
                    ),
                )
            })?;
        Ok(Self { child })
    }
    pub fn run(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        roma: bool,
    ) -> io::Result<Detection> {
        let (w, h) = base.dimensions();
        if (w, h) != top.dimensions()
            || (w, h) != prior.dimensions()
            || w as u64 * h as u64 > 100_000_000
        {
            return Err(io::Error::other("输入尺寸不兼容"));
        }
        let input = self.child.stdin.as_mut().unwrap();
        for n in [w, h, roma as u32] {
            input.write_all(&n.to_le_bytes())?;
        }
        input.write_all(base.as_raw())?;
        input.write_all(top.as_raw())?;
        input.write_all(prior.as_raw())?;
        input.flush()?;
        let output = self.child.stdout.as_mut().unwrap();
        let mut header = [0; 16];
        output.read_exact(&mut header)?;
        if &header[..4] != b"KHL1" {
            return Err(io::Error::other("模型进程协议错误"));
        }
        let field = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let mut top = RgbImage::new(w, h);
        let mut mask = GrayImage::new(w, h);
        let mut text = GrayImage::new(w, h);
        output.read_exact(top.as_mut())?;
        output.read_exact(mask.as_mut())?;
        output.read_exact(text.as_mut())?;
        Ok(Detection {
            top,
            mask,
            text,
            cuda: field(4) > 0,
            counts: [field(8), field(12)],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::format_dependency_preflight_error;
    use std::path::Path;

    #[test]
    fn formats_missing_dependencies_clearly_in_chinese() {
        let msg = format_dependency_preflight_error(
            Path::new("C:/Python311/python.exe"),
            Some(2),
            "",
            "MISSING_DEPS: torch, cv2 (opencv-python)\ntorch: ModuleNotFoundError: No module named 'torch'\n",
        );
        assert!(msg.contains("C:/Python311/python.exe"));
        assert!(msg.contains("缺少依赖: torch, cv2 (opencv-python)"));
        assert!(msg.contains("MANGA_LAYOUT_PYTHON"));
        assert!(msg.contains("torch / rfdetr / safetensors / opencv-python"));
    }

    #[test]
    fn formats_generic_stderr_or_exit_code_when_deps_line_absent() {
        let msg = format_dependency_preflight_error(
            Path::new("/usr/bin/python3"),
            Some(1),
            "",
            "ImportError: DLL load failed\nsecond line",
        );
        assert!(msg.contains("/usr/bin/python3"));
        assert!(msg.contains("ImportError: DLL load failed"));
        assert!(msg.contains("MANGA_LAYOUT_PYTHON"));

        let empty_msg = format_dependency_preflight_error(
            Path::new("python.exe"),
            Some(127),
            "",
            "",
        );
        assert!(empty_msg.contains("python.exe"));
        assert!(empty_msg.contains("127"));
        assert!(empty_msg.contains("MANGA_LAYOUT_PYTHON"));
    }
}
