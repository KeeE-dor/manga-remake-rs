use crate::ort_session::CoreError;
use image::{DynamicImage, GenericImageView, RgbImage};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const DEFAULT_EXCLUDED_DIR_NAMES: &[&str] = &[
    "remake",
    "remake_projects",
    "remake_output",
    "remake_psd",
    "remake_layers",
    "auto_PSD",
    "temp_mask",
    "temp_align",
    ".snapshots",
    ".mcp-trash",
    "__MACOSX",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CropRegion {
    Full,
    RightHalf,
    LeftHalf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[derive(Default)]
pub enum ReadingDirection {
    #[default]
    RightToLeft,
    LeftToRight,
}


#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanOptions {
    pub source_root_id: String,
    pub recursive: bool,
    pub reading_direction: ReadingDirection,
    pub split_spreads: bool,
    pub preserve_single_cover: bool,
    pub excluded_dir_names: Vec<String>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            source_root_id: "default".to_string(),
            recursive: false,
            reading_direction: ReadingDirection::RightToLeft,
            split_spreads: true,
            preserve_single_cover: false,
            excluded_dir_names: DEFAULT_EXCLUDED_DIR_NAMES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageRef {
    pub path: PathBuf,
    pub region: CropRegion,
    pub display_name: String,
    pub source_root_id: String,
    pub relative_path: PathBuf,
    pub content_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanResult {
    pub pages: Vec<PageRef>,
    pub diagnostics: Vec<String>,
}

fn is_supported_image_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "bmp"
    )
}

fn strip_windows_verbatim(p: &Path) -> PathBuf {
    if let Some(s) = p.to_str() {
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    p.to_path_buf()
}

fn sanitize_relative_path(rel: &Path, fallback_path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in rel.components() {
        if let Component::Normal(part) = comp {
            out.push(part);
        }
    }
    if out.as_os_str().is_empty() {
        fallback_path
            .file_name()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("page"))
    } else {
        out
    }
}

fn safe_relative_path(root: &Path, path: &Path) -> PathBuf {
    if let Ok(rel) = path.strip_prefix(root) {
        return sanitize_relative_path(rel, path);
    }
    let root_plain = strip_windows_verbatim(root);
    let path_plain = strip_windows_verbatim(path);
    if let Ok(rel) = path_plain.strip_prefix(&root_plain) {
        return sanitize_relative_path(rel, path);
    }
    if let (Ok(canon_root), Ok(canon_path)) = (fs::canonicalize(root), fs::canonicalize(path)) {
        if let Ok(rel) = canon_path.strip_prefix(&canon_root) {
            return sanitize_relative_path(rel, path);
        }
    }
    path.file_name()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("page"))
}

fn is_excluded_dir(path: &Path, excluded_lower: &[String]) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    excluded_lower.iter().any(|e| e == &lower)
}

/// Natural order comparison: digit runs are compared numerically so `2.png` / `第2页.png`
/// sorts before `10.png` / `第10页.png`.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let mut ai = a.chars().peekable();
    let mut bi = b.chars().peekable();

    loop {
        match (ai.peek().copied(), bi.peek().copied()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(ac), Some(bc)) if ac.is_ascii_digit() && bc.is_ascii_digit() => {
                let mut a_digits = String::new();
                while let Some(c) = ai.peek().copied() {
                    if c.is_ascii_digit() {
                        a_digits.push(c);
                        ai.next();
                    } else {
                        break;
                    }
                }
                let mut b_digits = String::new();
                while let Some(c) = bi.peek().copied() {
                    if c.is_ascii_digit() {
                        b_digits.push(c);
                        bi.next();
                    } else {
                        break;
                    }
                }
                let a_trimmed = a_digits.trim_start_matches('0');
                let b_trimmed = b_digits.trim_start_matches('0');
                let cmp = a_trimmed
                    .len()
                    .cmp(&b_trimmed.len())
                    .then_with(|| a_trimmed.cmp(b_trimmed))
                    .then_with(|| a_digits.len().cmp(&b_digits.len()));
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            (Some(ac), Some(bc)) => {
                ai.next();
                bi.next();
                let cmp = ac
                    .to_ascii_lowercase()
                    .cmp(&bc.to_ascii_lowercase())
                    .then_with(|| ac.cmp(&bc));
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
        }
    }
}

fn natural_path_cmp(a: &Path, b: &Path) -> Ordering {
    let mut ac = a.components();
    let mut bc = b.components();
    loop {
        match (ac.next(), bc.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(Component::Normal(ax)), Some(Component::Normal(bx))) => {
                let cmp = natural_cmp(&ax.to_string_lossy(), &bx.to_string_lossy());
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            (Some(ax), Some(bx)) => {
                let cmp = ax.cmp(&bx);
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
        }
    }
}

/// Computes a lightweight read-only FNV-1a 64-bit content fingerprint without mutating the file.
pub fn compute_file_fingerprint(path: &Path) -> Result<String, CoreError> {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    let mut file = File::open(path)?;
    let mut hash = FNV_OFFSET_BASIS;
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for &byte in &buf[..n] {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    Ok(format!("fnv1a64:{hash:016x}"))
}

fn collect_files(
    root: &Path,
    dir: &Path,
    recursive: bool,
    excluded_lower: &[String],
    visited_dirs: &mut HashSet<PathBuf>,
    out: &mut Vec<(PathBuf, PathBuf)>,
    diagnostics: &mut Vec<String>,
) -> Result<(), CoreError> {
    let entries = fs::read_dir(dir)?;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        if path.is_dir() {
            if name.starts_with('.') || is_excluded_dir(&path, excluded_lower) {
                diagnostics.push(format!("已跳过排除目录: {}", path.display()));
                continue;
            }
            if recursive {
                let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                if !visited_dirs.insert(canonical) {
                    diagnostics.push(format!("检测到目录环路并已跳过: {}", path.display()));
                    continue;
                }
                collect_files(
                    root,
                    &path,
                    recursive,
                    excluded_lower,
                    visited_dirs,
                    out,
                    diagnostics,
                )?;
            }
        } else if path.is_file() && !name.starts_with('.') && is_supported_image_ext(&path) {
            let rel = safe_relative_path(root, &path);
            out.push((rel, path));
        }
    }
    Ok(())
}

pub fn scan_pages_with_options(dir: &Path, opts: &ScanOptions) -> Result<ScanResult, CoreError> {
    if !dir.exists() || !dir.is_dir() {
        return Err(CoreError::InvalidInput(format!(
            "Directory does not exist: {}",
            dir.display()
        )));
    }

    let excluded_lower: Vec<String> = opts
        .excluded_dir_names
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let mut visited_dirs = HashSet::new();
    let canonical_root = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    visited_dirs.insert(canonical_root);

    let mut files = Vec::new();
    let mut diagnostics = Vec::new();
    collect_files(
        dir,
        dir,
        opts.recursive,
        &excluded_lower,
        &mut visited_dirs,
        &mut files,
        &mut diagnostics,
    )?;
    files.sort_by(|a, b| natural_path_cmp(&a.0, &b.0));

    let total_files = files.len();
    let mut pages = Vec::new();
    for (idx, (relative_path, path)) in files.into_iter().enumerate() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("page")
            .to_string();
        let fingerprint = compute_file_fingerprint(&path)?;

        let keep_as_cover = opts.preserve_single_cover && idx == 0 && total_files > 1;
        if opts.split_spreads && !keep_as_cover {
            let (width, height) = image::ImageReader::open(&path)?
                .with_guessed_format()?
                .into_dimensions()?;
            if width > height {
                let (first_region, second_region) = match opts.reading_direction {
                    ReadingDirection::RightToLeft => (CropRegion::RightHalf, CropRegion::LeftHalf),
                    ReadingDirection::LeftToRight => (CropRegion::LeftHalf, CropRegion::RightHalf),
                };
                pages.push(PageRef {
                    path: path.clone(),
                    region: first_region,
                    display_name: format!("{stem}_1"),
                    source_root_id: opts.source_root_id.clone(),
                    relative_path: relative_path.clone(),
                    content_fingerprint: Some(fingerprint.clone()),
                });
                pages.push(PageRef {
                    path,
                    region: second_region,
                    display_name: format!("{stem}_2"),
                    source_root_id: opts.source_root_id.clone(),
                    relative_path,
                    content_fingerprint: Some(fingerprint),
                });
                continue;
            }
        } else if opts.split_spreads && keep_as_cover {
            diagnostics.push(format!("已保留单页封面: {}", relative_path.display()));
        }

        pages.push(PageRef {
            path,
            region: CropRegion::Full,
            display_name: stem,
            source_root_id: opts.source_root_id.clone(),
            relative_path,
            content_fingerprint: Some(fingerprint),
        });
    }

    Ok(ScanResult { pages, diagnostics })
}

pub fn scan_pages(
    dir: &Path,
    recursive: bool,
    split_spreads: bool,
) -> Result<Vec<PageRef>, CoreError> {
    let opts = ScanOptions {
        recursive,
        split_spreads,
        ..ScanOptions::default()
    };
    Ok(scan_pages_with_options(dir, &opts)?.pages)
}

pub fn load_page_rgb(page: &PageRef) -> Result<RgbImage, CoreError> {
    let img: DynamicImage = image::ImageReader::open(&page.path)?
        .with_guessed_format()?
        .decode()?;
    let (w, h) = img.dimensions();
    let mid = w / 2;
    let cropped = match page.region {
        CropRegion::Full => img,
        CropRegion::LeftHalf => img.crop_imm(0, 0, mid, h),
        CropRegion::RightHalf => img.crop_imm(mid, 0, w - mid, h),
    };
    Ok(cropped.to_rgb8())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("manga_split_test_{name}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_scan_pages_splits_spread_right_to_left_without_mutating_dir() {
        let dir = temp_dir("中文目录");
        let spread_path = dir.join("第01话_跨页.png");
        let mut img = RgbImage::new(200, 100);
        for (x, _y, p) in img.enumerate_pixels_mut() {
            if x >= 100 {
                *p = image::Rgb([220, 40, 40]);
            } else {
                *p = image::Rgb([40, 40, 220]);
            }
        }
        img.save(&spread_path).expect("save spread");

        let pages = scan_pages(&dir, false, true).expect("scan pages");
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].region, CropRegion::RightHalf);
        assert_eq!(pages[0].display_name, "第01话_跨页_1");
        assert_eq!(pages[1].region, CropRegion::LeftHalf);
        assert_eq!(pages[1].display_name, "第01话_跨页_2");

        let right_rgb = load_page_rgb(&pages[0]).expect("load right");
        let left_rgb = load_page_rgb(&pages[1]).expect("load left");
        assert_eq!(right_rgb.dimensions(), (100, 100));
        assert_eq!(left_rgb.dimensions(), (100, 100));
        assert_eq!(right_rgb.get_pixel(10, 10), &image::Rgb([220, 40, 40]));
        assert_eq!(left_rgb.get_pixel(10, 10), &image::Rgb([40, 40, 220]));

        let entries: Vec<_> = fs::read_dir(&dir).expect("read dir").collect();
        assert_eq!(entries.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_odd_width_201x100_split_and_stitch_pixel_exact() {
        let dir = temp_dir("odd_201");
        let spread_path = dir.join("odd_spread.png");
        let mut original = RgbImage::new(201, 100);
        for (x, y, p) in original.enumerate_pixels_mut() {
            *p = image::Rgb([
                (x % 256) as u8,
                (y % 256) as u8,
                ((x.wrapping_mul(3) + y) % 256) as u8,
            ]);
        }
        original.save(&spread_path).expect("save odd spread");

        let pages = scan_pages(&dir, false, true).expect("scan odd spread");
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].region, CropRegion::RightHalf);
        assert_eq!(pages[1].region, CropRegion::LeftHalf);

        let right = load_page_rgb(&pages[0]).expect("right half");
        let left = load_page_rgb(&pages[1]).expect("left half");
        assert_eq!(right.dimensions(), (101, 100));
        assert_eq!(left.dimensions(), (100, 100));

        let mut stitched = RgbImage::new(201, 100);
        for y in 0..100 {
            for x in 0..100 {
                stitched.put_pixel(x, y, *left.get_pixel(x, y));
            }
            for x in 0..101 {
                stitched.put_pixel(100 + x, y, *right.get_pixel(x, y));
            }
        }
        assert_eq!(stitched.as_raw(), original.as_raw());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_natural_sort_chinese_and_english_and_stable_fingerprints() {
        let dir = temp_dir("natural_sort");
        let img = RgbImage::from_pixel(10, 12, image::Rgb([50, 100, 150]));
        for name in ["10.png", "2.png", "第10页.png", "第2页.png"] {
            img.save(dir.join(name)).expect("save img");
        }

        let opts = ScanOptions {
            source_root_id: "raw_root".to_string(),
            recursive: false,
            reading_direction: ReadingDirection::RightToLeft,
            split_spreads: false,
            preserve_single_cover: false,
            ..ScanOptions::default()
        };

        let first = scan_pages_with_options(&dir, &opts).expect("first scan");
        let second = scan_pages_with_options(&dir, &opts).expect("second scan");
        assert_eq!(first.pages.len(), 4);
        assert_eq!(second.pages.len(), 4);

        let names: Vec<_> = first
            .pages
            .iter()
            .map(|p| p.relative_path.to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["2.png", "10.png", "第2页.png", "第10页.png"]);
        for (p1, p2) in first.pages.iter().zip(second.pages.iter()) {
            assert_eq!(p1.source_root_id, "raw_root");
            assert_eq!(p1.content_fingerprint, p2.content_fingerprint);
            assert!(p1.content_fingerprint.as_deref().unwrap_or("").starts_with("fnv1a64:"));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_scan_pages_skips_macos_hidden_files_and_macosx_dir() {
        let dir = temp_dir("macos_hidden");
        let img = RgbImage::from_pixel(10, 12, image::Rgb([100, 120, 140]));
        img.save(dir.join("001.png")).expect("save 001.png");
        fs::write(dir.join("._001.png"), b"appledouble").expect("write ._001.png");
        fs::write(dir.join(".DS_Store"), b"dsstore").expect("write .DS_Store");
        let macosx = dir.join("__MACOSX");
        fs::create_dir_all(&macosx).expect("create __MACOSX");
        img.save(macosx.join("001.png")).expect("save __MACOSX/001.png");

        let pages = scan_pages(&dir, true, false).expect("scan pages");
        let names: Vec<_> = pages
            .iter()
            .map(|p| p.relative_path.to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["001.png"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_safe_relative_path_never_absolute_and_rejects_avif() {
        assert!(!is_supported_image_ext(Path::new("001.avif")));
        assert!(is_supported_image_ext(Path::new("001.webp")));

        let rel_verbatim = safe_relative_path(
            Path::new(r"\\?\D:\manga\raw"),
            Path::new(r"D:\manga\raw\ch01\001.png"),
        );
        assert_eq!(rel_verbatim, PathBuf::from("ch01").join("001.png"));
        assert!(rel_verbatim.is_relative());

        let rel_fallback = safe_relative_path(
            Path::new(r"D:\other_root"),
            Path::new(r"D:\unrelated\002.png"),
        );
        assert_eq!(rel_fallback, PathBuf::from("002.png"));
        assert!(rel_fallback.is_relative());
    }
}
