use std::time::{Duration, Instant};

pub const TOOLTIP_DELAY: Duration = Duration::from_millis(500);
pub const TOOLTIP_FADE_DURATION: Duration = Duration::from_millis(240);
pub const DROPDOWN_OPEN_DURATION: Duration = Duration::from_millis(160);

/// Smooth ease-out curve for dropdown pull-out and tooltip fade-in.
#[inline]
pub fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// Underdamped 1D spring for tactile, interruptible, bouncy ("Q弹") UI transitions.
#[derive(Debug, Clone, Copy)]
pub struct Spring1D {
    pub pos: f32,
    pub vel: f32,
    pub target: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Spring1D {
    pub fn bouncy_tab(initial: f32) -> Self {
        Self {
            pos: initial,
            vel: 0.0,
            target: initial,
            // Snappy near-critically damped spring (zeta ~= 0.95): fast ~190ms glide, zero wobble.
            stiffness: 900.0,
            damping: 57.0,
        }
    }

    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    pub fn is_settled(&self) -> bool {
        (self.target - self.pos).abs() < 0.004 && self.vel.abs() < 0.03
    }

    /// Advances the spring using 4 substeps for unconditional numerical stability.
    /// Returns `true` if still moving.
    pub fn step(&mut self, dt: f32) -> bool {
        if self.is_settled() {
            self.pos = self.target;
            self.vel = 0.0;
            return false;
        }
        let clamped_dt = dt.clamp(0.001, 0.05);
        let sub_dt = clamped_dt / 4.0;
        for _ in 0..4 {
            let accel = self.stiffness * (self.target - self.pos) - self.damping * self.vel;
            self.vel += accel * sub_dt;
            self.pos += self.vel * sub_dt;
        }
        if self.is_settled() {
            self.pos = self.target;
            self.vel = 0.0;
            false
        } else {
            true
        }
    }
}

/// Centralized animation state driven by a self-stopping 60 FPS loop (0% CPU when idle).
pub struct UiAnimations {
    pub sidebar_tab: Spring1D,
    pub settings_tab: Spring1D,
    pub dropdown_id: Option<&'static str>,
    pub dropdown_opened_at: Option<Instant>,
    pub tooltip_id: Option<&'static str>,
    pub tooltip_hover_started_at: Option<Instant>,
    last_step: Option<Instant>,
}

impl UiAnimations {
    pub fn new(sidebar_idx: usize, settings_idx: usize) -> Self {
        Self {
            sidebar_tab: Spring1D::bouncy_tab(sidebar_idx as f32),
            settings_tab: Spring1D::bouncy_tab(settings_idx as f32),
            dropdown_id: None,
            dropdown_opened_at: None,
            tooltip_id: None,
            tooltip_hover_started_at: None,
            last_step: None,
        }
    }

    pub fn set_sidebar_target(&mut self, idx: usize) {
        self.sidebar_tab.set_target(idx as f32);
    }

    pub fn set_settings_target(&mut self, idx: usize) {
        self.settings_tab.set_target(idx as f32);
    }

    pub fn notify_dropdown_state(&mut self, open_id: Option<&'static str>) {
        if self.dropdown_id != open_id {
            self.dropdown_id = open_id;
            self.dropdown_opened_at = open_id.map(|_| Instant::now());
            if open_id.is_some() {
                self.tooltip_id = None;
                self.tooltip_hover_started_at = None;
            }
        }
    }

    pub fn start_tooltip_hover(&mut self, id: &'static str) {
        if self.tooltip_id != Some(id) {
            self.tooltip_id = Some(id);
            self.tooltip_hover_started_at = Some(Instant::now());
        }
    }

    pub fn stop_tooltip_hover(&mut self, id: &'static str) {
        if self.tooltip_id == Some(id) {
            self.tooltip_id = None;
            self.tooltip_hover_started_at = None;
        }
    }

    pub fn clear_tooltip(&mut self) {
        self.tooltip_id = None;
        self.tooltip_hover_started_at = None;
    }

    /// Raw progress `0.0..=1.0` for the currently open dropdown pull-out animation.
    pub fn dropdown_progress(&self, id: &'static str) -> f32 {
        if self.dropdown_id != Some(id) {
            return 0.0;
        }
        let Some(started) = self.dropdown_opened_at else {
            return 1.0;
        };
        (started.elapsed().as_secs_f32() / DROPDOWN_OPEN_DURATION.as_secs_f32()).clamp(0.0, 1.0)
    }

    /// Returns `Some((opacity, slide_y_px))` after the 0.5s hover delay has elapsed.
    pub fn tooltip_visual(&self, id: &'static str) -> Option<(f32, f32)> {
        if self.tooltip_id != Some(id) {
            return None;
        }
        let started = self.tooltip_hover_started_at?;
        let elapsed = started.elapsed();
        if elapsed < TOOLTIP_DELAY {
            return None;
        }
        let fade_t = ((elapsed - TOOLTIP_DELAY).as_secs_f32()
            / TOOLTIP_FADE_DURATION.as_secs_f32())
        .clamp(0.0, 1.0);
        let eased = ease_out_cubic(fade_t);
        let slide_y = 6.0 * (1.0 - eased);
        Some((eased, slide_y))
    }

    /// Advances active animations. Returns `true` if another frame tick is needed.
    pub fn step(&mut self) -> bool {
        let now = Instant::now();
        let dt = self
            .last_step
            .map(|prev| now.duration_since(prev).as_secs_f32())
            .unwrap_or(1.0 / 60.0);
        self.last_step = Some(now);

        let mut active = false;
        active |= self.sidebar_tab.step(dt);
        active |= self.settings_tab.step(dt);

        if let Some(opened) = self.dropdown_opened_at {
            if opened.elapsed() < DROPDOWN_OPEN_DURATION {
                active = true;
            }
        }
        if let Some(started) = self.tooltip_hover_started_at {
            if started.elapsed() < TOOLTIP_DELAY + TOOLTIP_FADE_DURATION {
                active = true;
            }
        }
        if !active {
            self.last_step = None;
        }
        active
    }

    /// Returns `true` when an element is actively moving/fading and needs a VSync frame.
    pub fn needs_vsync_frame(&self) -> bool {
        !self.sidebar_tab.is_settled()
            || !self.settings_tab.is_settled()
            || self
                .dropdown_opened_at
                .is_some_and(|t| t.elapsed() < DROPDOWN_OPEN_DURATION)
            || self.tooltip_hover_started_at.is_some_and(|t| {
                let elapsed = t.elapsed();
                elapsed >= TOOLTIP_DELAY && elapsed < TOOLTIP_DELAY + TOOLTIP_FADE_DURATION
            })
    }

    /// Returns the remaining silent wait duration before a hovered tooltip begins fading in.
    pub fn tooltip_wait_remaining(&self) -> Option<Duration> {
        let started = self.tooltip_hover_started_at?;
        let elapsed = started.elapsed();
        if elapsed < TOOLTIP_DELAY {
            Some(TOOLTIP_DELAY - elapsed)
        } else {
            None
        }
    }
}
