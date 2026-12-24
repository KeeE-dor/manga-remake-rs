use crate::config::RemakeConfig;
use crate::ort_session::CoreError;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn escape_jsx_string(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\r', "\\r")
        .replace('\n', "\\n")
}

fn escape_jsx_path(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    escape_jsx_string(&s)
}

fn build_jsx_script(
    bg_path: &Path,
    top_path: &Path,
    mask_path: Option<&Path>,
    save_psd_path: &Path,
    config: &RemakeConfig,
) -> String {
    let bg_js = escape_jsx_path(bg_path);
    let top_js = escape_jsx_path(top_path);
    let save_js = escape_jsx_path(save_psd_path);

    let mask_block = if let Some(m_path) = mask_path {
        let m_js = escape_jsx_path(m_path);
        format!(
            r#"
    var maskFile = new File("{m_js}");
    if (!maskFile.exists) {{
        throw new Error("Mask file does not exist: " + maskFile.fsName);
    }}
    maskDoc = app.open(maskFile);
    if (maskDoc.mode !== DocumentMode.GRAYSCALE) {{
        maskDoc.changeMode(ChangeMode.GRAYSCALE);
    }}
    if (maskDoc.layers.length > 1) {{
        maskDoc.flatten();
    }}
    if (maskDoc.width.as("px") !== doc.width.as("px") || maskDoc.height.as("px") !== doc.height.as("px")) {{
        maskDoc.resizeImage(doc.width, doc.height, doc.resolution, ResampleMethod.BILINEAR);
    }}
    maskDoc.selection.selectAll();
    maskDoc.selection.copy();
    maskDoc.close(SaveOptions.DONOTSAVECHANGES);
    maskDoc = null;

    app.activeDocument = doc;
    doc.activeLayer = topLayer;

    // Create a Reveal-All layer mask on topLayer.
    var makeMaskDesc = new ActionDescriptor();
    makeMaskDesc.putClass(charIDToTypeID("Nw  "), charIDToTypeID("Chnl"));
    var maskRef = new ActionReference();
    maskRef.putEnumerated(charIDToTypeID("Chnl"), charIDToTypeID("Chnl"), charIDToTypeID("Msk "));
    makeMaskDesc.putReference(charIDToTypeID("At  "), maskRef);
    makeMaskDesc.putEnumerated(charIDToTypeID("Usng"), charIDToTypeID("UsrM"), charIDToTypeID("RvlA"));
    executeAction(charIDToTypeID("Mk  "), makeMaskDesc, DialogModes.NO);

    // Select the mask channel and make it visible so paste writes into the mask.
    var selMaskDesc = new ActionDescriptor();
    var selMaskRef = new ActionReference();
    selMaskRef.putEnumerated(charIDToTypeID("Chnl"), charIDToTypeID("Chnl"), charIDToTypeID("Msk "));
    selMaskDesc.putReference(charIDToTypeID("null"), selMaskRef);
    selMaskDesc.putBoolean(charIDToTypeID("MkVs"), true);
    executeAction(charIDToTypeID("slct"), selMaskDesc, DialogModes.NO);

    doc.selection.selectAll();
    doc.paste(false);
    doc.selection.deselect();

    // Return to composite channel and hide mask-only view.
    var compositeChannel = (doc.mode === DocumentMode.GRAYSCALE) ? charIDToTypeID("Gry ") : charIDToTypeID("RGB ");
    var selCompositeDesc = new ActionDescriptor();
    var selCompositeRef = new ActionReference();
    selCompositeRef.putEnumerated(charIDToTypeID("Chnl"), charIDToTypeID("Chnl"), compositeChannel);
    selCompositeDesc.putReference(charIDToTypeID("null"), selCompositeRef);
    selCompositeDesc.putBoolean(charIDToTypeID("MkVs"), false);
    executeAction(charIDToTypeID("slct"), selCompositeDesc, DialogModes.NO);
"#
        )
    } else {
        String::new()
    };

    let action_block = if !config.ps_action_group.is_empty() && !config.ps_action_name.is_empty() {
        let grp = escape_jsx_string(&config.ps_action_group);
        let act = escape_jsx_string(&config.ps_action_name);
        format!(
            r#"
    app.doAction("{act}", "{grp}");
"#
        )
    } else {
        String::new()
    };

    format!(
        r#"#target photoshop
var prevDisplayDialogs = app.displayDialogs;
var prevRulerUnits = app.preferences.rulerUnits;
var prevActiveDoc = (app.documents.length > 0) ? app.activeDocument : null;

var doc = null;
var maskDoc = null;
try {{
    app.displayDialogs = DialogModes.NO;
    app.preferences.rulerUnits = Units.PIXELS;

    var bgFile = new File("{bg_js}");
    var topFile = new File("{top_js}");
    var saveFile = new File("{save_js}");

    if (!bgFile.exists) {{
        throw new Error("Background file does not exist: " + bgFile.fsName);
    }}
    if (!topFile.exists) {{
        throw new Error("Top layer file does not exist: " + topFile.fsName);
    }}

    doc = app.open(bgFile);
    doc.activeLayer.name = "背景图层";

    var desc = new ActionDescriptor();
    desc.putPath(charIDToTypeID("null"), topFile);
    executeAction(charIDToTypeID("Plc "), desc, DialogModes.NO);
    var topLayer = doc.activeLayer;
    topLayer.name = "上层图层";
    {mask_block}
    {action_block}
    var psdOpts = new PhotoshopSaveOptions();
    psdOpts.layers = true;
    psdOpts.embedColorProfile = true;
    doc.saveAs(saveFile, psdOpts, true, Extension.LOWERCASE);

    if (!saveFile.exists || saveFile.length <= 0) {{
        throw new Error("Saved PSD file is missing or empty: " + saveFile.fsName);
    }}
}} finally {{
    if (maskDoc !== null) {{
        try {{ maskDoc.close(SaveOptions.DONOTSAVECHANGES); }} catch (e) {{}}
    }}
    if (doc !== null) {{
        try {{ doc.close(SaveOptions.DONOTSAVECHANGES); }} catch (e) {{}}
    }}
    if (prevActiveDoc !== null) {{
        try {{ app.activeDocument = prevActiveDoc; }} catch (e) {{}}
    }}
    try {{ app.preferences.rulerUnits = prevRulerUnits; }} catch (e) {{}}
    try {{ app.displayDialogs = prevDisplayDialogs; }} catch (e) {{}}
}}
"#
    )
}

/// Exports a layered PSD via local Adobe Photoshop COM/ExtendScript on Windows.
pub fn export_via_photoshop(
    bg_path: &Path,
    top_path: &Path,
    mask_path: Option<&Path>,
    save_psd_path: &Path,
    config: &RemakeConfig,
) -> Result<(), CoreError> {
    if !cfg!(target_os = "windows") {
        return Err(CoreError::InvalidInput(
            "Photoshop COM bridge is only supported on Windows".to_string(),
        ));
    }

    if let Some(parent) = save_psd_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let jsx_path = std::env::temp_dir().join(format!("manga_remake_ps_{nanos}.jsx"));
    let script = build_jsx_script(bg_path, top_path, mask_path, save_psd_path, config);
    fs::write(&jsx_path, script.as_bytes())?;

    let jsx_escaped = jsx_path.to_string_lossy().replace('\'', "''");
    let ps_cmd = format!(
        "$ErrorActionPreference = 'Stop'; $ps = New-Object -ComObject Photoshop.Application; $ps.DoJavaScriptFile('{jsx_escaped}')"
    );

    let output = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps_cmd])
        .output();

    let _ = fs::remove_file(&jsx_path);

    let out = output.map_err(|e| CoreError::Ort(format!("Failed to invoke PowerShell: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        return Err(CoreError::Ort(format!(
            "Photoshop COM export failed: {detail}"
        )));
    }

    let meta = fs::metadata(save_psd_path).map_err(|e| {
        CoreError::Ort(format!(
            "Photoshop COM export did not produce output PSD at {}: {e}",
            save_psd_path.display()
        ))
    })?;
    if meta.len() == 0 {
        return Err(CoreError::Ort(format!(
            "Photoshop COM export produced empty PSD at {}",
            save_psd_path.display()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_jsx_creates_and_pastes_layer_mask_without_selection_load_file() {
        let cfg = RemakeConfig::default();
        let script = build_jsx_script(
            Path::new(r"C:\work\bg.png"),
            Path::new(r"C:\work\top.png"),
            Some(Path::new(r"C:\work\mask.png")),
            Path::new(r"C:\work\out.psd"),
            &cfg,
        );

        assert!(!script.contains("selection.load("));
        assert!(script.contains("if (!maskFile.exists)"));
        assert!(script.contains("DocumentMode.GRAYSCALE"));
        assert!(script.contains("ChangeMode.GRAYSCALE"));
        assert!(script.contains("charIDToTypeID(\"Mk  \")"));
        assert!(script.contains("charIDToTypeID(\"RvlA\")"));
        assert!(script.contains("charIDToTypeID(\"slct\")"));
        assert!(script.contains("charIDToTypeID(\"Msk \")"));
        assert!(script.contains("charIDToTypeID(\"MkVs\")"));
        assert!(script.contains("doc.paste(false)"));
        assert!(script.contains("charIDToTypeID(\"Gry \")"));
        assert!(script.contains("charIDToTypeID(\"RGB \")"));
    }

    #[test]
    fn build_jsx_without_mask_omits_mask_block() {
        let cfg = RemakeConfig::default();
        let script = build_jsx_script(
            Path::new("bg.png"),
            Path::new("top.png"),
            None,
            Path::new("out.psd"),
            &cfg,
        );

        assert!(!script.contains("var maskFile"));
        assert!(!script.contains("charIDToTypeID(\"RvlA\")"));
        assert!(!script.contains("selection.load("));
    }

    #[test]
    fn build_jsx_preserves_user_documents_and_preferences() {
        let cfg = RemakeConfig::default();
        let script = build_jsx_script(
            Path::new("bg.png"),
            Path::new("top.png"),
            Some(Path::new("mask.png")),
            Path::new("out.psd"),
            &cfg,
        );

        assert!(script.contains("var prevDisplayDialogs = app.displayDialogs;"));
        assert!(script.contains("var prevRulerUnits = app.preferences.rulerUnits;"));
        assert!(script.contains(
            "var prevActiveDoc = (app.documents.length > 0) ? app.activeDocument : null;"
        ));
        assert!(script.contains("app.activeDocument = prevActiveDoc;"));
        assert!(script.contains("app.preferences.rulerUnits = prevRulerUnits;"));
        assert!(script.contains("app.displayDialogs = prevDisplayDialogs;"));
        assert!(script.contains("maskDoc.close(SaveOptions.DONOTSAVECHANGES);"));
        assert!(script.contains("doc.close(SaveOptions.DONOTSAVECHANGES);"));
    }

    #[test]
    fn build_jsx_validates_files_and_does_not_swallow_action_error() {
        let mut cfg = RemakeConfig::default();
        cfg.ps_action_group = r#"Group\"A"#.to_string();
        cfg.ps_action_name = "Act\"1\n2".to_string();
        let script = build_jsx_script(
            Path::new("bg.png"),
            Path::new("top.png"),
            Some(Path::new("mask.png")),
            Path::new("out.psd"),
            &cfg,
        );

        assert!(script.contains("if (!bgFile.exists)"));
        assert!(script.contains("if (!topFile.exists)"));
        assert!(script.contains("if (!saveFile.exists || saveFile.length <= 0)"));
        assert!(script.contains(r#"app.doAction("Act\"1\n2", "Group\\\"A");"#));
        assert!(!script.contains("try {\n    app.doAction"));
    }

    #[test]
    fn build_jsx_escapes_windows_paths_and_quotes() {
        let cfg = RemakeConfig::default();
        let script = build_jsx_script(
            Path::new(r#"C:\dir "1"\bg.png"#),
            Path::new(r#"C:\dir\top.png"#),
            Some(Path::new(r#"C:\dir\mask.png"#)),
            Path::new(r#"C:\dir\out.psd"#),
            &cfg,
        );

        assert!(script.contains(r#"new File("C:/dir \"1\"/bg.png")"#));
        assert!(script.contains(r#"new File("C:/dir/top.png")"#));
        assert!(script.contains(r#"new File("C:/dir/mask.png")"#));
        assert!(script.contains(r#"new File("C:/dir/out.psd")"#));
    }
}
