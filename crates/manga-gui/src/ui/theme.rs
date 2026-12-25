use crate::state::ThemeMode;

#[derive(Clone)]
pub struct ThemePalette {
    pub bg_chrome: u32,
    pub bg_app: u32,
    pub bg_panel: u32,
    pub bg_card: u32,
    pub bg_hover: u32,
    pub bg_input: u32,
    pub border: u32,
    pub border_row: u32,
    pub text_main: u32,
    pub text_muted: u32,
    pub text_subtle: u32,
    pub accent: u32,
    pub accent_text: u32,
    pub accent_text_fg: u32,
    pub danger: u32,
    pub danger_text: u32,
    pub heat_high_bg: u32,
    pub heat_high_text: u32,
    pub heat_mid_bg: u32,
    pub heat_mid_text: u32,
    pub heat_low_bg: u32,
    pub heat_low_text: u32,
}

pub fn palette_for(mode: ThemeMode) -> ThemePalette {
    match mode {
        ThemeMode::Dark => ThemePalette {
            bg_chrome: 0x0f0f10,
            bg_app: 0x0f0f10,
            bg_panel: 0x171719,
            bg_card: 0x171719,
            bg_hover: 0x222225,
            bg_input: 0x222225,
            border: 0x242428,
            border_row: 0x242428,
            text_main: 0xfafafa,
            text_muted: 0xa1a1aa,
            text_subtle: 0x71717a,
            accent: 0x3b82f6,
            accent_text: 0xffffff,
            accent_text_fg: 0x60a5fa,
            danger: 0xdc2626,
            danger_text: 0xffffff,
            heat_high_bg: 0x162922,
            heat_high_text: 0x6ee7b7,
            heat_mid_bg: 0x2b2316,
            heat_mid_text: 0xfcd34d,
            heat_low_bg: 0x2c1a1d,
            heat_low_text: 0xfda4af,
        },
        ThemeMode::Light => ThemePalette {
            bg_chrome: 0xf5f5f7,
            bg_app: 0xf5f5f7,
            bg_panel: 0xffffff,
            bg_card: 0xffffff,
            bg_hover: 0xefeff1,
            bg_input: 0xefeff1,
            border: 0xe5e7eb,
            border_row: 0xe5e7eb,
            text_main: 0x111827,
            text_muted: 0x4b5563,
            text_subtle: 0x8e95a2,
            accent: 0x3b82f6,
            accent_text: 0xffffff,
            accent_text_fg: 0x2563eb,
            danger: 0xdc2626,
            danger_text: 0xffffff,
            heat_high_bg: 0xdcfce7,
            heat_high_text: 0x15803d,
            heat_mid_bg: 0xfef3c7,
            heat_mid_text: 0xb45309,
            heat_low_bg: 0xfee2e2,
            heat_low_text: 0xb91c1c,
        },
    }
}


/// Platform-appropriate UI font (CJK-capable).
pub const UI_FONT: &str = if cfg!(target_os = "windows") {
    "Microsoft YaHei UI"
} else if cfg!(target_os = "macos") {
    "PingFang SC"
} else {
    "Noto Sans CJK SC"
};

/// Platform-appropriate monospace font for numbers and shortcuts.
pub const MONO_FONT: &str = if cfg!(target_os = "windows") {
    "Consolas"
} else if cfg!(target_os = "macos") {
    "Menlo"
} else {
    "DejaVu Sans Mono"
};
