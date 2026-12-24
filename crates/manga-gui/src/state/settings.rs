use super::*;

impl AppState {
    pub(super) fn apply_loaded_settings_json(&mut self, text: &str) {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        let Some(obj) = value.as_object() else {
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
        if let Some(v) = obj.get("show_all_matches").and_then(|v| v.as_bool()) {
            self.show_all_matches = v;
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
                warnings.extend(unavailable_capability_warnings(&self.config));
                if !warnings.is_empty() {
                    let msg = format!(
                        "已加载配置（已迁移 v{} -> v{}），注意：{}",
                        report.migrated_from_version,
                        report.config.version,
                        warnings.join("；")
                    );
                    self.config_warning = Some(msg.clone());
                    self.status_message = msg.clone();
                    if !unavailable_capability_warnings(&self.config).is_empty() {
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
        self.show_all_matches = saved.show_all_matches;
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
        self.active_tab == ActiveTab::PatchMask && !self.patch_prepaint
    }

    pub fn effective_output(&self) -> OutputMode {
        match self.active_tab {
            ActiveTab::PatchMask if self.patch_layers => OutputMode::LayeredFolder,
            ActiveTab::PatchMask => OutputMode::NativePsd,
            _ => self.config.output_mode,
        }
    }

    pub fn effective_blend(&self) -> BlendMode {
        if self.active_tab == ActiveTab::PatchMask {
            BlendMode::SoftAlpha
        } else {
            self.config.blend_mode
        }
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
            self.config
                .match_to_dir
                .join(match self.effective_output() {
                    OutputMode::DirectImage => "remake_output",
                    OutputMode::LayeredFolder => "remake_layers",
                    OutputMode::NativePsd => "remake_psd",
                })
        });
        Ok(JobPlan::new(
            job_id,
            output_root,
            cfg_v2,
            BTreeMap::new(),
            pages,
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        ))
    }

    #[cfg(test)]
    pub fn settings_path() -> Option<PathBuf> {
        None
    }

    #[cfg(not(test))]
    pub fn settings_path() -> Option<PathBuf> {
        ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
            .map(|d| d.config_dir().join("settings.json"))
    }

    pub fn feature_cache_dir() -> PathBuf {
        ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
            .map(|d| d.cache_dir().join("feature_cache"))
            .unwrap_or_else(|| std::env::temp_dir().join("manga_remake_feature_cache"))
    }

    pub fn save_settings(&self) {
        let Some(path) = Self::settings_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = PersistedSettings {
            config: self.config.clone(),
            theme: self.theme,
            active_tab: self.active_tab,
            show_all_matches: self.show_all_matches,
            drawer_open: self.drawer_open,
            editor_auto_save_on_switch: self.editor_auto_save_on_switch,
        };
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            let _ = write_file_atomic(&path, &json);
        }
    }


    pub fn cycle_blend_mode(&mut self) {
        self.config.blend_mode = match self.config.blend_mode {
            BlendMode::SoftAlpha => BlendMode::Poisson,
            BlendMode::Poisson => BlendMode::SoftAlpha,
        };
        self.save_settings();
    }

    pub fn cycle_output_mode(&mut self) {
        self.config.output_mode = match self.config.output_mode {
            OutputMode::DirectImage => OutputMode::NativePsd,
            OutputMode::NativePsd => OutputMode::LayeredFolder,
            OutputMode::LayeredFolder => OutputMode::DirectImage,
        };
        self.save_settings();
    }

    pub fn cycle_output_format(&mut self) {
        self.config.output_format = match self.config.output_format {
            OutputFormat::Png => OutputFormat::Jpg,
            OutputFormat::Jpg => OutputFormat::Webp,
            OutputFormat::Webp => OutputFormat::Png,
        };
        self.save_settings();
    }
}

pub(super) fn write_file_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    if let Err(err) = fs::write(&tmp, content) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(rename_err) = fs::rename(&tmp, path) {
        if path.exists() {
            let _ = fs::remove_file(path);
            if let Err(retry_err) = fs::rename(&tmp, path) {
                let _ = fs::remove_file(&tmp);
                return Err(retry_err);
            }
        } else {
            let _ = fs::remove_file(&tmp);
            return Err(rename_err);
        }
    }
    Ok(())
}
