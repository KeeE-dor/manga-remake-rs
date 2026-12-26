use super::*;

impl AppState {
    #[cfg(test)]
    pub(super) fn apply_loaded_settings_json(&mut self, text: &str) {
        self.apply_loaded_settings_json_inner(text, false);
    }

    pub(super) fn apply_loaded_settings_json_with_capabilities(&mut self, text: &str) {
        self.apply_loaded_settings_json_inner(text, true);
    }

    fn apply_loaded_settings_json_inner(&mut self, text: &str, use_self_capabilities: bool) {
        let value = match serde_json::from_str::<serde_json::Value>(text) {
            Ok(v) => v,
            Err(err) => {
                let msg = format!("设置文件 JSON 解析失败（已保留默认配置）：{err}");
                eprintln!("[settings] {msg}");
                self.config_warning = Some(msg.clone());
                self.error_message = Some(msg.clone());
                self.status_message = msg;
                return;
            }
        };
        let Some(obj) = value.as_object() else {
            let msg = "设置文件根节点不是 JSON 对象（已保留默认配置）".to_string();
            eprintln!("[settings] {msg}");
            self.config_warning = Some(msg.clone());
            self.error_message = Some(msg.clone());
            self.status_message = msg;
            return;
        };

        if let Some(t) = obj
            .get("theme")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            self.theme = t;
        }
        if let Some(tab) = obj
            .get("active_tab")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            self.active_tab = tab;
        }
        if let Some(v) = obj.get("drawer_open").and_then(|v| v.as_bool()) {
            self.drawer_open = v;
        }
        if let Some(v) = obj
            .get("editor_auto_save_on_switch")
            .and_then(|v| v.as_bool())
        {
            self.editor_auto_save_on_switch = v;
        }

        let cfg_raw = if let Some(cfg_val) = obj.get("config") {
            cfg_val.to_string()
        } else {
            text.to_string()
        };

        match load_config_v2_from_json(&cfg_raw) {
            Ok(report) => {
                self.config = report.config.to_legacy();
                let mut warnings = Vec::new();
                // Earlier releases shipped Homography as the default without XFeat.
                if matches!(self.config.align_mode, AlignMode::Homography) && !model_present("xfeat_backbone.onnx.data") {
                    self.config.align_mode = AlignMode::DirectResize;
                    warnings.push(
                        "旧版默认 Homography 缺少 XFeat，已改用 Resize（仅缩放，不校正透视）"
                            .to_string(),
                    );
                }
                if !report.preserved_unknown_keys.is_empty() {
                    warnings.push(report.diagnostics.join("；"));
                }
                let cap_warnings = if use_self_capabilities {
                    unavailable_capability_warnings_with_registry(
                        &self.config,
                        &self.runtime.capabilities,
                    )
                } else {
                    unavailable_capability_warnings(&self.config)
                };
                let has_cap_warnings = !cap_warnings.is_empty();
                warnings.extend(cap_warnings);
                if !warnings.is_empty() {
                    let msg = format!(
                        "已加载配置（已迁移 v{} -> v{}），注意：{}",
                        report.migrated_from_version,
                        report.config.version,
                        warnings.join("；")
                    );
                    self.config_warning = Some(msg.clone());
                    self.status_message = msg.clone();
                    if has_cap_warnings {
                        self.error_message = Some(msg);
                    }
                }
            }
            Err(err) => {
                let msg = format!("配置解析失败（已保留默认配置）：{err}");
                self.config_warning = Some(msg.clone());
                self.error_message = Some(msg.clone());
                self.status_message = msg;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn apply_loaded_settings(&mut self, saved: PersistedSettings) {
        // Keep the user's loaded config untouched (do not silently rewrite unavailable options).
        self.config = saved.config;
        self.theme = saved.theme;
        self.active_tab = saved.active_tab;
        self.drawer_open = saved.drawer_open;
        self.editor_auto_save_on_switch = saved.editor_auto_save_on_switch;

        let warnings = unavailable_capability_warnings(&self.config);
        if !warnings.is_empty() {
            let msg = format!(
                "已加载旧配置，以下能力暂不可用，请重新选择后再执行：{}",
                warnings.join("；")
            );
            self.config_warning = Some(msg.clone());
            self.status_message = msg.clone();
            self.error_message = Some(msg);
        }
    }

    pub fn blank_patch(&self) -> bool {
        false
    }

    pub fn effective_output(&self) -> OutputMode {
        self.config.output_mode
    }

    pub fn effective_blend(&self) -> BlendMode {
        self.config.blend_mode
    }

    pub(super) fn render_config(&self) -> ConfigV2 {
        let mut cfg = self.config.clone();
        cfg.output_mode = self.effective_output();
        cfg.blend_mode = self.effective_blend();
        ConfigV2::from_legacy(&cfg)
    }

    pub(super) fn freeze_job_plan(&self, job_kind: &str, pages: Vec<PagePlan>) -> Result<JobPlan, String> {
        let cfg_v2 = self.render_config();
        if let Err(errs) = cfg_v2.validate() {
            let detail = errs
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("；");
            return Err(format!("参数校验未通过，已阻止提交任务：{detail}"));
        }
        let job_id = format!(
            "{job_kind}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        );
        let output_root = cfg_v2.output.output_root.clone().unwrap_or_else(|| {
            match self.effective_output() {
                OutputMode::DirectImage => self
                    .config
                    .match_to_dir
                    .join(manga_core::project::REMAKE_WORKSPACE_DIR)
                    .join("remake_output"),
                OutputMode::LayeredFolder => self.config.match_to_dir.join("remake_layers"),
                OutputMode::NativePsd => self.config.match_to_dir.join("remake_psd"),
            }
        });
        let conflict_policy = if cfg_v2.output.overwrite_existing_remake {
            ConflictPolicy::Overwrite
        } else {
            ConflictPolicy::FailOnConflict
        };
        Ok(JobPlan::new(
            job_id,
            output_root,
            cfg_v2,
            BTreeMap::new(),
            pages,
            BTreeMap::new(),
            conflict_policy,
        ))
    }

    #[cfg(test)]
    pub fn settings_path() -> Option<PathBuf> {
        None
    }

    #[cfg(not(test))]
    pub fn settings_path() -> Option<PathBuf> {
        directories::ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
            .map(|d| d.config_dir().join("settings.json"))
    }

    pub fn save_settings(&self) {
        let Some(path) = Self::settings_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            if let Err(err) = fs::create_dir_all(parent) {
                eprintln!("[settings] 创建配置目录失败 {}: {err}", parent.display());
                return;
            }
        }
        let payload = PersistedSettings {
            config: self.config.clone(),
            theme: self.theme,
            active_tab: self.active_tab,
            drawer_open: self.drawer_open,
            editor_auto_save_on_switch: self.editor_auto_save_on_switch,
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => {
                if let Err(err) = write_file_atomic(&path, &json) {
                    eprintln!("[settings] 保存配置失败 {}: {err}", path.display());
                }
            }
            Err(err) => {
                eprintln!("[settings] 序列化配置失败: {err}");
            }
        }
    }
}

pub(super) fn write_file_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    static TEMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = TEMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "settings.json".to_string());
    let tmp = path.with_file_name(format!(".tmp_{file_name}_{ts}_{nonce}"));
    if let Err(err) = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = fs::File::create(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()
    })() {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(rename_err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(rename_err);
    }
    Ok(())
}
