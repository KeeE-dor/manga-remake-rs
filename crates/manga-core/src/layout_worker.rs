use image::{GrayImage, RgbImage};
use std::{
    collections::VecDeque,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
const STDERR_TAIL_LIMIT: usize = 40;
const STDERR_ERROR_LINES: usize = 8;
const PREFLIGHT_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTH_CHECK_TIMEOUT: Duration = Duration::from_secs(90);
const INFERENCE_TIMEOUT: Duration = Duration::from_secs(300);
const POLL_INTERVAL: Duration = Duration::from_millis(50);

type StderrTail = Arc<Mutex<VecDeque<String>>>;

fn push_stderr_line(tail: &StderrTail, line: String) {
    if let Ok(mut buf) = tail.lock() {
        while buf.len() >= STDERR_TAIL_LIMIT {
            buf.pop_front();
        }
        buf.push_back(line);
    }
}

fn format_stderr_tail(tail: &StderrTail, max_lines: usize) -> String {
    let Ok(buf) = tail.lock() else {
        return String::new();
    };
    let start = buf.len().saturating_sub(max_lines);
    let lines: Vec<&str> = buf
        .iter()
        .skip(start)
        .map(|s| s.trim_end())
        .filter(|s| !s.is_empty())
        .collect();
    lines.join("\n")
}

fn with_stderr_context(err: io::Error, tail: &StderrTail) -> io::Error {
    let snippet = format_stderr_tail(tail, STDERR_ERROR_LINES);
    if snippet.is_empty() {
        err
    } else {
        io::Error::new(err.kind(), format!("{err}\n[Python stderr]\n{snippet}"))
    }
}

struct WorkerReq {
    base: RgbImage,
    top: RgbImage,
    prior: GrayImage,
    roma: bool,
}

pub struct Worker {
    child: Child,
    use_gpu: bool,
    stderr_tail: StderrTail,
    stderr_thread: Option<thread::JoinHandle<()>>,
    req_tx: Option<mpsc::Sender<WorkerReq>>,
    resp_rx: Option<mpsc::Receiver<io::Result<Detection>>>,
    io_thread: Option<thread::JoinHandle<()>>,
}
impl Worker {
    fn shutdown(&mut self) {
        drop(self.req_tx.take());
        drop(self.resp_rx.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.io_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown();
    }
}
pub struct Detection {
    pub top: RgbImage,
    pub mask: GrayImage,
    pub text: GrayImage,
    pub cuda: bool,
    pub counts: [u32; 2],
}
fn push_unique_file(out: &mut Vec<PathBuf>, path: PathBuf) {
    if path.is_file() && !out.iter().any(|p| p == &path) {
        out.push(path);
    }
}

fn collect_conda_env_candidates(base_dir: &Path, env_name: &str, out: &mut Vec<PathBuf>) {
    for root in [Some(base_dir), base_dir.parent()].into_iter().flatten() {
        for rel in ["python.exe", "bin/python"] {
            push_unique_file(out, root.join("envs").join(env_name).join(rel));
        }
    }
}

fn resolve_layout_script_from_roots(exe_dir: Option<&Path>, cwd: Option<&Path>) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(exe_dir) = exe_dir {
        // Prefer standard macOS .app bundle location: Contents/MacOS -> Contents/Resources
        if exe_dir.file_name().is_some_and(|n| n == "MacOS") {
            if let Some(contents) = exe_dir.parent().filter(|p| {
                p.file_name().is_some_and(|n| n == "Contents")
            }) {
                roots.push(contents.join("Resources"));
            }
        }
        roots.push(exe_dir.to_path_buf());
        for ancestor in exe_dir.ancestors().skip(1).take(4) {
            if !roots.iter().any(|r| r == ancestor) {
                roots.push(ancestor.to_path_buf());
            }
        }
    }
    if let Some(cwd) = cwd {
        if !roots.iter().any(|r| r == cwd) {
            roots.push(cwd.to_path_buf());
        }
        for ancestor in cwd.ancestors().skip(1).take(4) {
            if !roots.iter().any(|r| r == ancestor) {
                roots.push(ancestor.to_path_buf());
            }
        }
    }
    for root in roots {
        let candidate = root.join("scripts/koharu_layout.py");
        if candidate.is_file() {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
    }
    None
}

fn resolve_layout_script() -> Result<PathBuf, String> {
    let exe_path = std::env::current_exe().ok();
    let exe_dir = exe_path.as_deref().and_then(|p| p.parent());
    let cwd = std::env::current_dir().ok();
    resolve_layout_script_from_roots(exe_dir, cwd.as_deref())
        .ok_or_else(|| "缺少 scripts/koharu_layout.py（已搜索程序目录与当前工作目录）".to_string())
}

fn resolve_python_candidates() -> io::Result<Vec<PathBuf>> {
    let hint = if cfg!(windows) {
        "请设置环境变量 MANGA_LAYOUT_PYTHON 指向可用的 python.exe，或将运行时放置于程序目录的 python/ 或 venv/Scripts/ 下"
    } else {
        "请设置环境变量 MANGA_LAYOUT_PYTHON 指向可用的 python3，或创建 ~/manga-venv（推荐 ~/manga-venv/bin/python3）"
    };
    if let Some(env_py) = std::env::var_os("MANGA_LAYOUT_PYTHON").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_py);
        if path.is_file() {
            return Ok(vec![path]);
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "环境变量 MANGA_LAYOUT_PYTHON 指定的 Python 不存在: {}。{hint}",
                path.display()
            ),
        ));
    }

    let mut candidates = Vec::new();

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            for rel in [
                "python/python.exe",
                "venv/Scripts/python.exe",
                "python/bin/python3",
                "venv/bin/python",
            ] {
                push_unique_file(&mut candidates, exe_dir.join(rel));
            }
        }
    }

    if let Some(conda_prefix) = std::env::var_os("CONDA_PREFIX").filter(|v| !v.is_empty()) {
        let prefix = PathBuf::from(conda_prefix);
        for rel in ["python.exe", "bin/python"] {
            push_unique_file(&mut candidates, prefix.join(rel));
        }
    }

    // Dynamically discover conda `manga-env` next to CONDA_EXE, ~/.conda, or PATH python/conda roots
    // before falling back to generic base Python on PATH.
    if let Some(conda_exe) = std::env::var_os("CONDA_EXE").filter(|v| !v.is_empty()) {
        if let Some(dir) = PathBuf::from(conda_exe).parent() {
            collect_conda_env_candidates(dir, "manga-env", &mut candidates);
        }
    }
    for home_var in ["USERPROFILE", "HOME"] {
        if let Some(home) = std::env::var_os(home_var).filter(|v| !v.is_empty()) {
            collect_conda_env_candidates(&PathBuf::from(home).join(".conda"), "manga-env", &mut candidates);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            collect_conda_env_candidates(&dir, "manga-env", &mut candidates);
        }
    }

    #[cfg(not(windows))]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            let home_dir = PathBuf::from(home);
            for rel in [
                "manga-venv/bin/python3",
                "manga-venv/bin/python",
                ".config/manga-remake-ui/venv/bin/python3",
                ".local/share/manga-remake-ui/venv/bin/python3",
                "Library/Application Support/manga-remake-ui/venv/bin/python3",
                ".pyenv/shims/python3",
                ".local/bin/python3",
            ] {
                push_unique_file(&mut candidates, home_dir.join(rel));
            }
            for base_rel in ["miniconda3", "anaconda3", "miniforge3", "mambaforge"] {
                let base = home_dir.join(base_rel);
                for py_rel in ["envs/manga-env/bin/python", "bin/python3"] {
                    push_unique_file(&mut candidates, base.join(py_rel));
                }
            }
        }
        for abs_base in [
            "/opt/homebrew/Caskroom/miniconda/base",
            "/opt/homebrew/Caskroom/miniforge/base",
        ] {
            let base = Path::new(abs_base);
            for py_rel in ["envs/manga-env/bin/python", "bin/python3"] {
                push_unique_file(&mut candidates, base.join(py_rel));
            }
        }
        for abs_py in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/opt/anaconda3/bin/python3"] {
            push_unique_file(&mut candidates, PathBuf::from(abs_py));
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
                push_unique_file(&mut candidates, dir.join(name));
            }
        }
    }

    if candidates.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("未找到可用的 Python 解释器（用于 Koharu/RoMa 布局推理）。{hint}"),
        ));
    }

    Ok(candidates)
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

fn preflight_python_dependencies_with_timeout(
    python: &Path,
    script: &Path,
    timeout: Duration,
) -> io::Result<()> {
    let mut cmd = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd
        .args(["-I", "-B", "-u"])
        .arg(script)
        .arg("--check-deps")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "执行 Python 依赖预检失败（当前解释器: {}）: {e}。请设置环境变量 MANGA_LAYOUT_PYTHON 指向已安装 torch / rfdetr / safetensors / opencv-python 的 Python 解释器",
                    python.display()
                ),
            )
        })?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "Python 依赖预检超时（>{}s，当前解释器: {}）",
                            timeout.as_secs(),
                            python.display()
                        ),
                    ));
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(e);
            }
        }
    };
    let stdout_bytes = stdout_handle.join().unwrap_or_default();
    let stderr_bytes = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        return Err(io::Error::other(format_dependency_preflight_error(
            python,
            status.code(),
            &stdout,
            &stderr,
        )));
    }
    Ok(())
}

/// Runs a non-invasive startup self-check for Koharu/RoMa weights, script, and Python deps.
pub fn check_environment_health() -> Result<PathBuf, String> {
    check_environment_health_with_dir(None)
}

fn select_python_interpreter(candidates: Vec<PathBuf>, script: &Path) -> io::Result<PathBuf> {
    let start = Instant::now();
    let mut last_err = None;
    for candidate in candidates {
        let remaining = HEALTH_CHECK_TIMEOUT.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "Python 环境体检超时（>{}s）",
                    HEALTH_CHECK_TIMEOUT.as_secs()
                ),
            ));
        }
        let budget = remaining.min(PREFLIGHT_TIMEOUT);
        match preflight_python_dependencies_with_timeout(&candidate, script, budget) {
            Ok(()) => return Ok(candidate),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::other("未找到通过依赖预检的 Python 解释器")))
}

/// Runs a non-invasive startup self-check using an optional explicit models directory.
pub fn check_environment_health_with_dir(user_models_dir: Option<&Path>) -> Result<PathBuf, String> {
    if crate::adapters::resolve_model_path("koharu.safetensors", user_models_dir).is_none() {
        return Err("缺少 models/koharu.safetensors".to_string());
    }
    if crate::adapters::resolve_model_path("roma.pt", user_models_dir).is_none() {
        return Err("缺少 models/roma.pt".to_string());
    }
    let script = resolve_layout_script()?;
    let candidates = resolve_python_candidates().map_err(|e| e.to_string())?;
    select_python_interpreter(candidates, &script).map_err(|e| e.to_string())
}

fn validate_input_dimensions(base: &RgbImage, top: &RgbImage, prior: &GrayImage) -> io::Result<()> {
    let (w, h) = base.dimensions();
    if w == 0
        || h == 0
        || (w, h) != top.dimensions()
        || (w, h) != prior.dimensions()
        || w as u64 * h as u64 > 100_000_000
    {
        return Err(io::Error::other("输入尺寸不兼容"));
    }
    Ok(())
}

impl Worker {
    pub fn uses_gpu(&self) -> bool {
        self.use_gpu
    }

    pub fn start(use_gpu: bool) -> io::Result<Self> {
        Self::start_with_models_dir(use_gpu, None)
    }

    pub fn start_with_models_dir(use_gpu: bool, user_models_dir: Option<&Path>) -> io::Result<Self> {
        let weights = crate::adapters::resolve_model_path("koharu.safetensors", user_models_dir)
            .ok_or_else(|| io::Error::other("缺少 models/koharu.safetensors"))?;
        let roma_weights = crate::adapters::resolve_model_path("roma.pt", user_models_dir);
        let script = resolve_layout_script().map_err(io::Error::other)?;
        let candidates = resolve_python_candidates()?;
        let python = select_python_interpreter(candidates, &script)?;
        let mut cmd = Command::new(&python);
        cmd.env("MANGA_KOHARU_WEIGHTS", &weights);
        if let Some(roma_path) = &roma_weights {
            cmd.env("MANGA_ROMA_WEIGHTS", roma_path);
        }
        if let Some(models_dir) = weights.parent() {
            cmd.env("MANGA_MODELS_DIR", models_dir);
        }
        if !use_gpu {
            cmd.env("CUDA_VISIBLE_DEVICES", "-1")
                .env("MANGA_LAYOUT_FORCE_CPU", "1");
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let py_name = if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        };
        let mut child = cmd
            .args(["-I", "-B", "-u"])
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "启动 Python 推理进程失败 ({}): {e}。请检查运行环境或通过环境变量 MANGA_LAYOUT_PYTHON 指定正确的 {py_name}",
                        python.display()
                    ),
                )
            })?;
        let stderr_tail: StderrTail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LIMIT)));
        let stderr_thread = child.stderr.take().and_then(|stderr| {
            let tail_clone = Arc::clone(&stderr_tail);
            thread::Builder::new()
                .name("koharu-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        push_stderr_line(&tail_clone, line);
                    }
                })
                .ok()
        });
        let mut input = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("无法获取 Python stdin"))?;
        let mut output = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("无法获取 Python stdout"))?;
        let (req_tx, req_rx) = mpsc::channel::<WorkerReq>();
        let (resp_tx, resp_rx) = mpsc::channel::<io::Result<Detection>>();
        let io_thread = thread::Builder::new()
            .name("koharu-io".into())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    let (w, h) = req.base.dimensions();
                    let res = (|| -> io::Result<Detection> {
                        for n in [w, h, req.roma as u32] {
                            input.write_all(&n.to_le_bytes())?;
                        }
                        input.write_all(req.base.as_raw())?;
                        input.write_all(req.top.as_raw())?;
                        input.write_all(req.prior.as_raw())?;
                        input.flush()?;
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
                    })();
                    let is_err = res.is_err();
                    if resp_tx.send(res).is_err() || is_err {
                        break;
                    }
                }
            })
            .ok();
        Ok(Self {
            child,
            use_gpu,
            stderr_tail,
            stderr_thread,
            req_tx: Some(req_tx),
            resp_rx: Some(resp_rx),
            io_thread,
        })
    }
    pub fn run(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        roma: bool,
    ) -> io::Result<Detection> {
        self.run_with_cancel(base, top, prior, roma, None)
    }

    pub fn run_with_cancel(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        roma: bool,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Detection> {
        validate_input_dimensions(base, top, prior)?;
        let Some(req_tx) = self.req_tx.as_ref() else {
            return Err(with_stderr_context(
                io::Error::other("模型进程已关闭"),
                &self.stderr_tail,
            ));
        };
        let req = WorkerReq {
            base: base.clone(),
            top: top.clone(),
            prior: prior.clone(),
            roma,
        };
        if let Err(_e) = req_tx.send(req) {
            self.shutdown();
            return Err(with_stderr_context(
                io::Error::new(io::ErrorKind::BrokenPipe, "模型进程已退出"),
                &self.stderr_tail,
            ));
        }
        let start = Instant::now();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                self.shutdown();
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Koharu 推理已取消",
                ));
            }
            if start.elapsed() >= INFERENCE_TIMEOUT {
                self.shutdown();
                return Err(with_stderr_context(
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("Koharu 推理超时（>{}s）", INFERENCE_TIMEOUT.as_secs()),
                    ),
                    &self.stderr_tail,
                ));
            }
            let wait_res = match self.resp_rx.as_ref() {
                Some(rx) => rx.recv_timeout(POLL_INTERVAL),
                None => Err(mpsc::RecvTimeoutError::Disconnected),
            };
            match wait_res {
                Ok(Ok(det)) => return Ok(det),
                Ok(Err(e)) => {
                    self.shutdown();
                    return Err(with_stderr_context(e, &self.stderr_tail));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.shutdown();
                    return Err(with_stderr_context(
                        io::Error::new(io::ErrorKind::UnexpectedEof, "模型进程意外退出"),
                        &self.stderr_tail,
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        format_dependency_preflight_error, format_stderr_tail, push_stderr_line,
        with_stderr_context, StderrTail, STDERR_TAIL_LIMIT,
    };
    use std::collections::VecDeque;
    use std::io;
    use std::sync::{Arc, Mutex};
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

    #[test]
    fn stderr_tail_is_bounded_and_appended_to_io_errors() {
        let tail: StderrTail = Arc::new(Mutex::new(VecDeque::new()));
        for i in 0..(STDERR_TAIL_LIMIT + 10) {
            push_stderr_line(&tail, format!("line {i}"));
        }
        assert_eq!(tail.lock().unwrap().len(), STDERR_TAIL_LIMIT);

        let snippet = format_stderr_tail(&tail, 3);
        assert_eq!(snippet, "line 47\nline 48\nline 49");

        let enriched = with_stderr_context(
            io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer"),
            &tail,
        );
        assert_eq!(enriched.kind(), io::ErrorKind::UnexpectedEof);
        let msg = enriched.to_string();
        assert!(msg.contains("failed to fill whole buffer"));
        assert!(msg.contains("[Python stderr]"));
        assert!(msg.contains("line 49"));
        assert!(!msg.contains("line 0"));

        let empty_tail: StderrTail = Arc::new(Mutex::new(VecDeque::new()));
        let plain = with_stderr_context(
            io::Error::new(io::ErrorKind::UnexpectedEof, "eof"),
            &empty_tail,
        );
        assert_eq!(plain.to_string(), "eof");
    }

    #[test]
    fn resolves_layout_script_in_macos_app_resources_first() {
        let base = std::env::temp_dir().join(format!(
            "manga_layout_resolve_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let macos_dir = base.join("manga-remake-ui.app/Contents/MacOS");
        let res_script = base.join("manga-remake-ui.app/Contents/Resources/scripts/koharu_layout.py");
        let legacy_script = macos_dir.join("scripts/koharu_layout.py");
        std::fs::create_dir_all(res_script.parent().unwrap()).unwrap();
        std::fs::create_dir_all(legacy_script.parent().unwrap()).unwrap();
        std::fs::write(&res_script, "# resources").unwrap();
        std::fs::write(&legacy_script, "# legacy").unwrap();

        let resolved = super::resolve_layout_script_from_roots(Some(&macos_dir), None)
            .expect("must resolve script");
        let expected = res_script.canonicalize().unwrap_or(res_script);
        assert_eq!(resolved, expected);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rejects_zero_and_mismatched_dimensions() {
        use image::{GrayImage, RgbImage};
        for (w, h) in [(0, 0), (0, 8), (8, 0)] {
            let err = super::validate_input_dimensions(
                &RgbImage::new(w, h),
                &RgbImage::new(w, h),
                &GrayImage::new(w, h),
            )
            .unwrap_err();
            assert!(err.to_string().contains("输入尺寸不兼容"));
        }
        assert!(super::validate_input_dimensions(
            &RgbImage::new(4, 4),
            &RgbImage::new(4, 5),
            &GrayImage::new(4, 4),
        )
        .is_err());
        assert!(super::validate_input_dimensions(
            &RgbImage::new(4, 4),
            &RgbImage::new(4, 4),
            &GrayImage::new(4, 4),
        )
        .is_ok());
    }
}
