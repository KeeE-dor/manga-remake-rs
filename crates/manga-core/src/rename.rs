use crate::domain::types::ConflictPolicy;
use crate::ort_session::CoreError;
use crate::split::{load_page_rgb, CropRegion, PageRef};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenameReport {
    pub output_dir: PathBuf,
    pub copied_count: usize,
    pub unmatched_skipped: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameItem {
    pub raw: PageRef,
    pub matched: Option<PageRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenamePreflightConflict {
    pub target_path: PathBuf,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameAction {
    pub source: PageRef,
    pub target_path: PathBuf,
    pub is_unmatched_preserved: bool,
    pub copy_direct: bool,
}

fn target_stem_for_page(raw: &PageRef) -> String {
    if !raw.display_name.is_empty() {
        return raw.display_name.clone();
    }
    let stem = raw
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("page");
    match raw.region {
        CropRegion::Full => stem.to_string(),
        CropRegion::RightHalf => format!("{stem}_1"),
        CropRegion::LeftHalf => format!("{stem}_2"),
    }
}

fn relative_parent_dir(raw: &PageRef) -> PathBuf {
    let mut out = PathBuf::new();
    if let Some(parent) = raw.relative_path.parent() {
        for comp in parent.components() {
            if let Component::Normal(part) = comp {
                out.push(part);
            }
        }
    }
    out
}

fn is_same_file_path(src: &Path, dst: &Path) -> bool {
    if src == dst {
        return true;
    }
    match (fs::canonicalize(src), fs::canonicalize(dst)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn relative_parent_under_root(raw_path: &Path, raw_dir: &Path) -> PathBuf {
    let rel = raw_path
        .strip_prefix(raw_dir)
        .ok()
        .map(Path::to_path_buf)
        .or_else(|| {
            let c_raw = fs::canonicalize(raw_path).ok()?;
            let c_dir = fs::canonicalize(raw_dir).ok()?;
            c_raw.strip_prefix(&c_dir).ok().map(Path::to_path_buf)
        });
    let mut out = PathBuf::new();
    if let Some(parent) = rel.as_deref().and_then(Path::parent) {
        for comp in parent.components() {
            if let Component::Normal(part) = comp {
                out.push(part);
            }
        }
    }
    out
}

fn lowercase_path_key(path: &Path) -> String {
    crate::matcher::normalize_filename_key(&path.to_string_lossy())
}

fn lowercase_stem_key(path: &Path) -> String {
    let parent = path
        .parent()
        .map(|p| crate::matcher::normalize_filename_key(&p.to_string_lossy()))
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .map(|s| crate::matcher::normalize_filename_key(&s.to_string_lossy()))
        .unwrap_or_default();
    format!("{parent}\0{stem}")
}

fn allocate_new_version_path(
    parent: &Path,
    stem: &str,
    ext: &str,
    used_paths: &HashSet<String>,
    used_stems: &HashSet<String>,
) -> PathBuf {
    let mut version = 2usize;
    loop {
        let candidate = parent.join(format!("{stem}_v{version}.{ext}"));
        let pk = lowercase_path_key(&candidate);
        let sk = lowercase_stem_key(&candidate);
        if !used_paths.contains(&pk) && !used_stems.contains(&sk) && !candidate.exists() {
            return candidate;
        }
        version += 1;
    }
}

pub fn preflight_rename_plan(
    items: &[RenameItem],
    output_root: &Path,
    keep_unmatched: bool,
    conflict_policy: ConflictPolicy,
) -> Result<Vec<RenameAction>, Vec<RenamePreflightConflict>> {
    let mut actions = Vec::new();
    let mut conflicts = Vec::new();
    let mut used_paths: HashSet<String> = HashSet::new();
    let mut used_stems: HashSet<String> = HashSet::new();

    for item in items {
        let (source, is_unmatched_preserved) = match &item.matched {
            Some(matched) => (matched.clone(), false),
            None if keep_unmatched => (item.raw.clone(), true),
            None => continue,
        };

        let target_ext = source
            .path
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("png")
            .to_string();
        let copy_direct = matches!(source.region, CropRegion::Full);
        let parent = output_root.join(relative_parent_dir(&item.raw));
        let stem = target_stem_for_page(&item.raw);
        let initial_target = parent.join(format!("{stem}.{target_ext}"));

        let path_key = lowercase_path_key(&initial_target);
        let stem_key = lowercase_stem_key(&initial_target);

        let exact_dup = used_paths.contains(&path_key);
        let stem_dup = !exact_dup && used_stems.contains(&stem_key);
        let exists_on_disk = initial_target.exists();

        let has_blocking_conflict = match conflict_policy {
            ConflictPolicy::FailOnConflict => exact_dup || stem_dup || exists_on_disk,
            ConflictPolicy::SaveNewVersion => exact_dup || stem_dup || exists_on_disk,
            ConflictPolicy::Overwrite => exact_dup || stem_dup,
        };

        let final_target = if has_blocking_conflict {
            if matches!(conflict_policy, ConflictPolicy::SaveNewVersion) {
                allocate_new_version_path(&parent, &stem, &target_ext, &used_paths, &used_stems)
            } else {
                let reason = if exact_dup {
                    "目标路径存在重名/大小写冲突".to_string()
                } else if stem_dup {
                    "同目录存在相同基名不同扩展名冲突".to_string()
                } else {
                    "目标文件已存在".to_string()
                };
                conflicts.push(RenamePreflightConflict {
                    target_path: initial_target,
                    reason,
                });
                continue;
            }
        } else {
            initial_target
        };

        used_paths.insert(lowercase_path_key(&final_target));
        used_stems.insert(lowercase_stem_key(&final_target));
        actions.push(RenameAction {
            source,
            target_path: final_target,
            is_unmatched_preserved,
            copy_direct,
        });
    }

    if !conflicts.is_empty() {
        return Err(conflicts);
    }
    Ok(actions)
}

pub fn execute_rename_pages(
    items: &[RenameItem],
    output_root: &Path,
    keep_unmatched: bool,
    conflict_policy: ConflictPolicy,
) -> Result<RenameReport, CoreError> {
    let actions = preflight_rename_plan(items, output_root, keep_unmatched, conflict_policy)
        .map_err(|conflicts| {
            let details = conflicts
                .iter()
                .map(|c| format!("{}: {}", c.target_path.display(), c.reason))
                .collect::<Vec<_>>()
                .join("; ");
            CoreError::InvalidInput(format!("重命名预检发现 {} 处冲突: {details}", conflicts.len()))
        })?;

    let unmatched_skipped = items
        .iter()
        .filter(|i| i.matched.is_none() && !keep_unmatched)
        .count();

    fs::create_dir_all(output_root)?;
    let mut copied_count = 0usize;
    for action in &actions {
        if !action.source.path.exists() {
            return Err(CoreError::InvalidInput(format!(
                "source file missing: {}",
                action.source.path.display()
            )));
        }
        if let Some(parent) = action.target_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if action.copy_direct {
            if !is_same_file_path(&action.source.path, &action.target_path) {
                fs::copy(&action.source.path, &action.target_path)?;
            }
        } else {
            let rgb = load_page_rgb(&action.source)?;
            rgb.save(&action.target_path)?;
        }
        copied_count += 1;
    }

    Ok(RenameReport {
        output_dir: output_root.to_path_buf(),
        copied_count,
        unmatched_skipped,
    })
}

pub fn batch_rename(
    pairs: &[(PathBuf, PathBuf)],
    raw_dir: &Path,
    keep_unmatched: bool,
) -> Result<RenameReport, CoreError> {
    if !raw_dir.exists() || !raw_dir.is_dir() {
        return Err(CoreError::InvalidInput(format!(
            "raw_dir does not exist: {}",
            raw_dir.display()
        )));
    }

    let base_name = raw_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("renamed");
    let output_dir = raw_dir.join(base_name);
    fs::create_dir_all(&output_dir)?;

    let mut copied_count = 0usize;
    let mut unmatched_skipped = 0usize;

    for (raw_path, target_path) in pairs {
        if !raw_path.exists() {
            if keep_unmatched {
                unmatched_skipped += 1;
                continue;
            }
            return Err(CoreError::InvalidInput(format!(
                "raw file missing: {}",
                raw_path.display()
            )));
        }
        if !target_path.exists() {
            if keep_unmatched {
                unmatched_skipped += 1;
                continue;
            }
            return Err(CoreError::InvalidInput(format!(
                "target file missing: {}",
                target_path.display()
            )));
        }

        let raw_stem = raw_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("page");
        let target_ext = target_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("png");
        let rel_parent = relative_parent_under_root(raw_path, raw_dir);
        let dest_dir = if rel_parent.as_os_str().is_empty() {
            output_dir.clone()
        } else {
            let sub = output_dir.join(&rel_parent);
            fs::create_dir_all(&sub)?;
            sub
        };
        let dest_path = dest_dir.join(format!("{raw_stem}.{target_ext}"));

        if !is_same_file_path(target_path, &dest_path) {
            fs::copy(target_path, &dest_path)?;
        }
        copied_count += 1;
    }

    Ok(RenameReport {
        output_dir,
        copied_count,
        unmatched_skipped,
    })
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
        let dir = std::env::temp_dir().join(format!("manga_rename_test_{name}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_batch_rename_chinese_paths() {
        let root = temp_dir("中文根");
        let raw_dir = root.join("第01话_底图");
        let out_src_dir = root.join("翻译成品");
        fs::create_dir_all(&raw_dir).expect("create raw_dir");
        fs::create_dir_all(&out_src_dir).expect("create out_src_dir");

        let raw_1 = raw_dir.join("001_原图.png");
        let src_1 = out_src_dir.join("aligned_a.webp");
        fs::write(&raw_1, b"raw").expect("write raw");
        fs::write(&src_1, b"webp-bytes").expect("write src");

        let pairs = vec![(raw_1, src_1)];
        let report = batch_rename(&pairs, &raw_dir, false).expect("batch_rename");
        assert_eq!(report.copied_count, 1);
        assert_eq!(report.unmatched_skipped, 0);
        let expected_dest = raw_dir.join("第01话_底图").join("001_原图.webp");
        assert!(expected_dest.exists());
        assert_eq!(fs::read(&expected_dest).expect("read dest"), b"webp-bytes");

        let _ = fs::remove_dir_all(&root);
    }

    fn make_page(
        root: &Path,
        rel: &str,
        region: CropRegion,
        display_name: &str,
    ) -> PageRef {
        PageRef {
            path: root.join(rel),
            region,
            display_name: display_name.to_string(),
            source_root_id: "test".to_string(),
            relative_path: PathBuf::from(rel),
            content_fingerprint: None,
        }
    }

    #[test]
    fn test_execute_rename_pages_preserves_chapters_and_handles_keep_unmatched() {
        let root = temp_dir("chapters_unmatched");
        let raw_dir = root.join("raw");
        let cand_dir = root.join("cand");
        fs::create_dir_all(raw_dir.join("ch01")).unwrap();
        fs::create_dir_all(raw_dir.join("ch02")).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();

        let img_a = image::RgbImage::from_pixel(20, 30, image::Rgb([10, 20, 30]));
        let img_b = image::RgbImage::from_pixel(20, 30, image::Rgb([200, 100, 50]));
        img_a.save(raw_dir.join("ch01/001.png")).unwrap();
        img_a.save(raw_dir.join("ch02/001.png")).unwrap();
        img_a.save(raw_dir.join("ch02/002.png")).unwrap();
        img_b.save(cand_dir.join("c1.png")).unwrap();
        img_b.save(cand_dir.join("c2.png")).unwrap();

        let items = vec![
            RenameItem {
                raw: make_page(&raw_dir, "ch01/001.png", CropRegion::Full, "001"),
                matched: Some(make_page(&cand_dir, "c1.png", CropRegion::Full, "c1")),
            },
            RenameItem {
                raw: make_page(&raw_dir, "ch02/001.png", CropRegion::Full, "001"),
                matched: Some(make_page(&cand_dir, "c2.png", CropRegion::Full, "c2")),
            },
            RenameItem {
                raw: make_page(&raw_dir, "ch02/002.png", CropRegion::Full, "002"),
                matched: None,
            },
        ];

        let out_keep = root.join("out_keep");
        let r_keep = execute_rename_pages(&items, &out_keep, true, ConflictPolicy::FailOnConflict)
            .expect("rename keep unmatched");
        assert_eq!(r_keep.copied_count, 3);
        assert_eq!(r_keep.unmatched_skipped, 0);
        assert!(out_keep.join("ch01/001.png").exists());
        assert!(out_keep.join("ch02/001.png").exists());
        assert!(out_keep.join("ch02/002.png").exists());

        let out_skip = root.join("out_skip");
        let r_skip = execute_rename_pages(&items, &out_skip, false, ConflictPolicy::FailOnConflict)
            .expect("rename skip unmatched");
        assert_eq!(r_skip.copied_count, 2);
        assert_eq!(r_skip.unmatched_skipped, 1);
        assert!(out_skip.join("ch01/001.png").exists());
        assert!(out_skip.join("ch02/001.png").exists());
        assert!(!out_skip.join("ch02/002.png").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_execute_rename_pages_crops_virtual_spread_half() {
        let root = temp_dir("virtual_crop");
        let raw_dir = root.join("raw");
        let cand_dir = root.join("cand");
        fs::create_dir_all(&raw_dir).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();

        let mut spread = image::RgbImage::new(201, 50);
        for (x, _y, p) in spread.enumerate_pixels_mut() {
            *p = if x >= 100 {
                image::Rgb([220, 10, 10])
            } else {
                image::Rgb([10, 10, 220])
            };
        }
        spread.save(cand_dir.join("spread.png")).unwrap();
        spread.save(raw_dir.join("001.png")).unwrap();

        let items = vec![RenameItem {
            raw: make_page(&raw_dir, "001.png", CropRegion::Full, "001"),
            matched: Some(make_page(&cand_dir, "spread.png", CropRegion::RightHalf, "spread_1")),
        }];

        let out_dir = root.join("out");
        let report = execute_rename_pages(&items, &out_dir, false, ConflictPolicy::FailOnConflict)
            .expect("crop rename");
        assert_eq!(report.copied_count, 1);
        let saved = image::open(out_dir.join("001.png")).expect("open saved").to_rgb8();
        assert_eq!(saved.dimensions(), (101, 50));
        assert_eq!(saved.get_pixel(0, 0), &image::Rgb([220, 10, 10]));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_preflight_detects_case_ext_and_existing_file_conflicts() {
        let root = temp_dir("preflight_conflicts");
        let out_dir = root.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("existing.png"), b"old").unwrap();

        let items = vec![
            RenameItem {
                raw: make_page(&root, "Page.png", CropRegion::Full, "Page"),
                matched: Some(make_page(&root, "a.png", CropRegion::Full, "a")),
            },
            RenameItem {
                raw: make_page(&root, "page.png", CropRegion::Full, "page"),
                matched: Some(make_page(&root, "b.png", CropRegion::Full, "b")),
            },
            RenameItem {
                raw: make_page(&root, "same.png", CropRegion::Full, "same"),
                matched: Some(make_page(&root, "c.png", CropRegion::Full, "c")),
            },
            RenameItem {
                raw: make_page(&root, "same.jpg", CropRegion::Full, "same"),
                matched: Some(make_page(&root, "d.jpg", CropRegion::Full, "d")),
            },
            RenameItem {
                raw: make_page(&root, "existing.png", CropRegion::Full, "existing"),
                matched: Some(make_page(&root, "e.png", CropRegion::Full, "e")),
            },
        ];

        let err = preflight_rename_plan(&items, &out_dir, false, ConflictPolicy::FailOnConflict)
            .expect_err("must detect all 3 conflicts");
        assert_eq!(err.len(), 3);

        let versioned = preflight_rename_plan(&items, &out_dir, false, ConflictPolicy::SaveNewVersion)
            .expect("save new version resolves all conflicts");
        assert_eq!(versioned.len(), 5);
        assert_ne!(versioned[0].target_path, versioned[1].target_path);
        assert_ne!(versioned[2].target_path, versioned[3].target_path);
        assert_ne!(versioned[4].target_path, out_dir.join("existing.png"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_rename_sanitizes_relative_parent_and_guards_same_path_overwrite() {
        let root = temp_dir("sanitize_and_same_path");
        let raw_dir = root.join("raw");
        fs::create_dir_all(&raw_dir).unwrap();
        let file_path = raw_dir.join("001.png");
        fs::write(&file_path, b"ORIGINAL_BYTES").unwrap();

        let evil_item = RenameItem {
            raw: make_page(&raw_dir, "../../escape/001.png", CropRegion::Full, "001"),
            matched: Some(make_page(&raw_dir, "001.png", CropRegion::Full, "001")),
        };
        let actions = preflight_rename_plan(&[evil_item], &raw_dir, false, ConflictPolicy::Overwrite)
            .expect("preflight");
        assert!(actions[0].target_path.starts_with(&raw_dir));
        assert!(!actions[0]
            .target_path
            .components()
            .any(|c| matches!(c, Component::ParentDir)));

        // Overwriting src onto itself must never truncate src to 0 bytes
        let same_item = RenameItem {
            raw: make_page(&raw_dir, "001.png", CropRegion::Full, "001"),
            matched: Some(make_page(&raw_dir, "001.png", CropRegion::Full, "001")),
        };
        execute_rename_pages(&[same_item], &raw_dir, false, ConflictPolicy::Overwrite)
            .expect("same-path overwrite should not fail or truncate");
        assert_eq!(fs::read(&file_path).unwrap(), b"ORIGINAL_BYTES");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_batch_rename_preserves_chapter_subdirs() {
        let root = temp_dir("batch_subdirs");
        let raw_dir = root.join("raw");
        let cand_dir = root.join("cand");
        fs::create_dir_all(raw_dir.join("ch01")).unwrap();
        fs::create_dir_all(raw_dir.join("ch02")).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();

        let raw1 = raw_dir.join("ch01").join("001.png");
        let raw2 = raw_dir.join("ch02").join("001.png");
        let cand1 = cand_dir.join("a.png");
        let cand2 = cand_dir.join("b.png");
        fs::write(&raw1, b"r1").unwrap();
        fs::write(&raw2, b"r2").unwrap();
        fs::write(&cand1, b"chap1-bytes").unwrap();
        fs::write(&cand2, b"chap2-bytes").unwrap();

        let report = batch_rename(&[(raw1, cand1), (raw2, cand2)], &raw_dir, false)
            .expect("batch_rename subdirs");
        assert_eq!(report.copied_count, 2);
        assert_eq!(
            fs::read(report.output_dir.join("ch01").join("001.png")).unwrap(),
            b"chap1-bytes"
        );
        assert_eq!(
            fs::read(report.output_dir.join("ch02").join("001.png")).unwrap(),
            b"chap2-bytes"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
