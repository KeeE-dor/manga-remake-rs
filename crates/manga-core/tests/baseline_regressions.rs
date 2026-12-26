mod common;

use common::{
    create_missing_page_dirs, make_color_image, make_grayscale_image, make_screentone_image,
    make_spread_image, parse_psd_structure, TempDir,
};
use image::{GrayImage, Luma, Rgb, RgbImage};
use manga_core::align::align_image;
use manga_core::application::RenderEngine;
use manga_core::config::{AlignMode, RemakeConfig};
use manga_core::domain::{ConfigV2, PagePlan, PageRecord};
use manga_core::ports::RunContext;
use manga_core::psd_writer::{inspect_psd_bytes, write_layered_psd};
use manga_core::split::{load_page_rgb, scan_pages, CropRegion};
use std::fs;
use std::path::PathBuf;

#[test]
fn factory_self_check_synthetic_images_and_cleanup() {
    let gray = make_grayscale_image(40, 30);
    assert_eq!(gray.dimensions(), (40, 30));
    assert_eq!(gray.get_pixel(0, 0), &Luma([24]));

    let color = make_color_image(40, 30);
    assert_eq!(color.dimensions(), (40, 30));
    assert_ne!(color.get_pixel(5, 5), color.get_pixel(30, 20));

    let tone = make_screentone_image(32, 32);
    assert_eq!(tone.dimensions(), (32, 32));
    assert_eq!(tone.get_pixel(0, 0), &Rgb([12, 12, 12]));

    let even_spread = make_spread_image(200, 100);
    assert_eq!(even_spread.dimensions(), (200, 100));
    assert_eq!(even_spread.get_pixel(10, 10)[2], 220);
    assert_eq!(even_spread.get_pixel(150, 10)[0], 220);

    let odd_spread = make_spread_image(201, 100);
    assert_eq!(odd_spread.dimensions(), (201, 100));
    assert_eq!(odd_spread.get_pixel(100, 10), &Rgb([20, 235, 30]));

    let dir_path: PathBuf;
    {
        let tmp = TempDir::new("manga_t00_factory");
        dir_path = tmp.path().to_path_buf();
        let (raw_dir, cand_dir) = create_missing_page_dirs(tmp.path());
        let raw_pages = scan_pages(&raw_dir, false, false).expect("scan raw");
        let cand_pages = scan_pages(&cand_dir, false, false).expect("scan cand");
        assert_eq!(raw_pages.len(), 4);
        assert_eq!(cand_pages.len(), 3);
    }
    assert!(!dir_path.exists(), "TempDir should clean up on drop");
}

#[test]
fn factory_self_check_psd_parser_accepts_minimal_flat_psd() {
    let mut bytes = Vec::new();
    // Header
    bytes.extend_from_slice(b"8BPS");
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&[0u8; 6]);
    bytes.extend_from_slice(&3u16.to_be_bytes()); // channels
    bytes.extend_from_slice(&8u32.to_be_bytes()); // height
    bytes.extend_from_slice(&8u32.to_be_bytes()); // width
    bytes.extend_from_slice(&8u16.to_be_bytes()); // depth
    bytes.extend_from_slice(&3u16.to_be_bytes()); // RGB
    // Empty Color Mode, Image Resources, Layer & Mask sections
    bytes.extend_from_slice(&0u32.to_be_bytes());
    bytes.extend_from_slice(&0u32.to_be_bytes());
    bytes.extend_from_slice(&0u32.to_be_bytes());

    let parsed = parse_psd_structure(&bytes).expect("parse minimal PSD");
    assert_eq!(parsed.version, 1);
    assert_eq!(parsed.channels, 3);
    assert_eq!((parsed.width, parsed.height), (8, 8));
    assert_eq!(parsed.depth, 8);
    assert_eq!(parsed.color_mode, 3);
    assert_eq!(parsed.layer_count, 0);
    assert!(parsed.layers.is_empty());
}

#[test]
fn repro_t09_psd_layer_info_structure_valid() {
    let tmp = TempDir::new("manga_t09_psd_repro");
    let psd_path = tmp.path().join("sample_32x32.psd");
    let bg = RgbImage::from_pixel(32, 32, Rgb([180, 180, 180]));
    let top = RgbImage::from_pixel(32, 32, Rgb([245, 245, 245]));
    let mut mask = GrayImage::new(32, 32);
    for y in 8..24 {
        for x in 8..24 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }

    write_layered_psd(&psd_path, &bg, &top, Some(&mask)).expect("write layered psd");
    let bytes = fs::read(&psd_path).expect("read psd bytes");
    let parsed = parse_psd_structure(&bytes).expect("independent PSD parse should succeed");

    assert_eq!(parsed.layer_count, 3);
    assert_eq!(parsed.layers.len(), 3);

    // Layer 0: Background (visible, RGB only, no mask data)
    assert_eq!(parsed.layers[0].name, "Background");
    assert!(parsed.layers[0].visible);
    assert_eq!(parsed.layers[0].channel_ids, vec![0, 1, 2]);
    assert!(!parsed.layers[0].has_mask_data);

    // Layer 1: Top (visible, RGB + -2 mask channel, 20-byte mask data)
    assert_eq!(parsed.layers[1].name, "Top");
    assert!(parsed.layers[1].visible);
    assert_eq!(parsed.layers[1].channel_ids, vec![0, 1, 2, -2]);
    assert!(parsed.layers[1].has_mask_data);

    // Layer 2: MaskRef (hidden, RGB only, no mask data)
    assert_eq!(parsed.layers[2].name, "MaskRef");
    assert!(!parsed.layers[2].visible);
    assert_eq!(parsed.layers[2].channel_ids, vec![0, 1, 2]);
    assert!(!parsed.layers[2].has_mask_data);

    // Also verify Unicode layer names via full inspector
    let full = inspect_psd_bytes(&bytes).expect("inspect_psd_bytes should succeed");
    assert_eq!(full.layers[0].unicode_name.as_deref(), Some("背景图层"));
    assert_eq!(full.layers[1].unicode_name.as_deref(), Some("上层图层"));
    assert_eq!(full.layers[2].unicode_name.as_deref(), Some("mask"));
}

#[test]
fn t09_psd_no_mask_two_layers_and_preview_eq_top() {
    let tmp = TempDir::new("manga_t09_no_mask");
    let psd_path = tmp.path().join("no_mask.psd");
    let bg = RgbImage::from_pixel(24, 16, Rgb([30, 60, 90]));
    let top = RgbImage::from_pixel(24, 16, Rgb([210, 120, 45]));

    write_layered_psd(&psd_path, &bg, &top, None).expect("write psd without mask");
    let bytes = fs::read(&psd_path).expect("read psd");
    let info = inspect_psd_bytes(&bytes).expect("inspect psd");

    assert_eq!(info.layer_count, 2);
    assert_eq!(info.layers.len(), 2);
    assert_eq!(info.layers[0].channel_ids, vec![0, 1, 2]);
    assert_eq!(info.layers[0].rgb_image, bg);
    assert_eq!(info.layers[1].channel_ids, vec![0, 1, 2]);
    assert!(!info.layers[1].has_mask_data);
    assert!(info.layers[1].mask_image.is_none());
    assert_eq!(info.layers[1].rgb_image, top);
    assert_eq!(info.preview_image, top);
}

#[test]
fn t09_psd_blank_black_mask_three_layers_and_preview_eq_base() {
    let tmp = TempDir::new("manga_t09_blank_mask");
    let psd_path = tmp.path().join("blank_mask.psd");
    let bg = RgbImage::from_pixel(20, 20, Rgb([40, 80, 120]));
    let top = RgbImage::from_pixel(20, 20, Rgb([250, 230, 210]));
    let mask = GrayImage::from_pixel(20, 20, Luma([0]));

    write_layered_psd(&psd_path, &bg, &top, Some(&mask)).expect("write psd with blank mask");
    let bytes = fs::read(&psd_path).expect("read psd");
    let info = inspect_psd_bytes(&bytes).expect("inspect psd");

    assert_eq!(info.layer_count, 3);
    assert_eq!(info.layers[1].channel_ids, vec![0, 1, 2, -2]);
    assert!(info.layers[1].has_mask_data);
    assert_eq!(info.layers[1].mask_data_len, 20);
    // Raw unblended top RGB preserved even when mask is all black
    assert_eq!(info.layers[1].rgb_image, top);
    assert_eq!(info.layers[1].mask_image.as_ref(), Some(&mask));
    // Preview equals base when mask is all black
    assert_eq!(info.preview_image, bg);
}

#[test]
fn t09_psd_half_alpha_128_preserves_raw_top_and_preview_accuracy() {
    let tmp = TempDir::new("manga_t09_half_alpha");
    let psd_path = tmp.path().join("half_alpha.psd");
    let bg = RgbImage::from_pixel(16, 16, Rgb([0, 0, 0]));
    let top = RgbImage::from_pixel(16, 16, Rgb([255, 255, 255]));
    let mask = GrayImage::from_pixel(16, 16, Luma([128]));

    write_layered_psd(&psd_path, &bg, &top, Some(&mask)).expect("write psd with 128 mask");
    let bytes = fs::read(&psd_path).expect("read psd");
    let info = inspect_psd_bytes(&bytes).expect("inspect psd");

    assert_eq!(info.layer_count, 3);
    // Disabling mask reveals full unblended white top (255)
    assert!(info.layers[1].rgb_image.as_raw().iter().all(|&v| v == 255));
    // -2 mask plane is all 128
    assert!(info.layers[1]
        .mask_image
        .as_ref()
        .expect("mask plane")
        .as_raw()
        .iter()
        .all(|&v| v == 128));
    // Composite preview is ~128 with error <= 1
    for &v in info.preview_image.as_raw() {
        let diff = (i16::from(v) - 128).abs();
        assert!(diff <= 1, "expected preview pixel ~128, got {v}");
    }
}

#[test]
fn t09_psd_odd_width_33x27_alignment_and_no_truncation() {
    let tmp = TempDir::new("manga_t09_odd_dims");
    let psd_path = tmp.path().join("odd_33x27.psd");
    let bg = make_color_image(33, 27);
    let top = make_screentone_image(33, 27);
    let mask = make_grayscale_image(33, 27);

    write_layered_psd(&psd_path, &bg, &top, Some(&mask)).expect("write odd-sized psd");
    let bytes = fs::read(&psd_path).expect("read psd");
    let info = inspect_psd_bytes(&bytes).expect("inspect odd-sized psd");

    assert_eq!((info.width, info.height), (33, 27));
    assert_eq!(info.layer_info_len % 2, 0, "layer_info must be even-padded");
    assert_eq!(
        info.layer_and_mask_len,
        4 + info.layer_info_len + 4 + info.global_mask_len
    );
    assert_eq!(info.layers.len(), 3);
    assert_eq!(info.layers[0].rgb_image, bg);
    assert_eq!(info.layers[1].rgb_image, top);
    assert_eq!(info.layers[1].mask_image.as_ref(), Some(&mask));
}

#[test]
fn t09_psd_color_channels_no_crosstalk_and_hidden_mask_layer() {
    let tmp = TempDir::new("manga_t09_color_channels");
    let psd_path = tmp.path().join("color_channels.psd");
    let bg = make_color_image(24, 18);
    let mut top = RgbImage::new(24, 18);
    let mut mask = GrayImage::new(24, 18);
    for y in 0..18u32 {
        for x in 0..24u32 {
            // Distinct non-equal RGB channels to detect any plane swap/crosstalk
            top.put_pixel(
                x,
                y,
                Rgb([
                    ((x * 10) % 256) as u8,
                    ((y * 13 + 50) % 256) as u8,
                    (((x + y) * 7 + 120) % 256) as u8,
                ]),
            );
            mask.put_pixel(x, y, Luma([((x * 11 + y * 5) % 256) as u8]));
        }
    }

    write_layered_psd(&psd_path, &bg, &top, Some(&mask)).expect("write color psd");
    let bytes = fs::read(&psd_path).expect("read psd");
    let info = inspect_psd_bytes(&bytes).expect("inspect color psd");

    assert_eq!(info.layers.len(), 3);
    assert_eq!(info.layers[0].rgb_image, bg);
    assert_eq!(info.layers[1].rgb_image, top);
    assert_eq!(info.layers[1].mask_image.as_ref(), Some(&mask));

    // Layer 2 must be hidden and contain mask grayscale replicated across R, G, B (never top!)
    let mask_ref = &info.layers[2];
    assert!(!mask_ref.visible);
    assert_eq!(mask_ref.flags & 0x02, 0x02);
    assert_ne!(mask_ref.rgb_image, top);
    for (p, m) in mask_ref.rgb_image.pixels().zip(mask.pixels()) {
        assert_eq!(*p, Rgb([m[0], m[0], m[0]]));
    }
}

#[test]
fn repro_t03_odd_width_spread_preserves_all_columns() {
    let tmp = TempDir::new("manga_t03_odd_spread");
    let spread_path = tmp.path().join("spread_201x100.png");
    let original = make_spread_image(201, 100);
    original.save(&spread_path).expect("save odd spread");

    let pages = scan_pages(tmp.path(), false, true).expect("scan odd spread");
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].region, CropRegion::RightHalf);
    assert_eq!(pages[1].region, CropRegion::LeftHalf);

    let right = load_page_rgb(&pages[0]).expect("load right half");
    let left = load_page_rgb(&pages[1]).expect("load left half");

    assert_eq!(
        left.width() + right.width(),
        201,
        "left ({}) + right ({}) must preserve all 201 columns",
        left.width(),
        right.width()
    );

    let mut stitched = RgbImage::new(left.width() + right.width(), left.height());
    for y in 0..left.height() {
        for x in 0..left.width() {
            stitched.put_pixel(x, y, *left.get_pixel(x, y));
        }
        for x in 0..right.width() {
            stitched.put_pixel(left.width() + x, y, *right.get_pixel(x, y));
        }
    }
    assert_eq!(stitched.as_raw(), original.as_raw());
}

#[test]
fn repro_t01_missing_predictor_must_not_output_full_top() {
    let mut raw = RgbImage::from_pixel(32, 32, Rgb([240, 240, 240]));
    let mut top = raw.clone();
    // Simulate a normal aligned page with a small text difference (MAE << 32)
    // so alignment succeeds and segment stage must fail due to missing ctd.onnx.
    for y in 12..18 {
        for x in 12..20 {
            raw.put_pixel(x, y, Rgb([30, 30, 30]));
            top.put_pixel(x, y, Rgb([200, 40, 40]));
        }
    }
    let cfg = RemakeConfig {
        align_mode: AlignMode::DirectResize,
        ..Default::default()
    };
    let cfg_v2 = ConfigV2::from_legacy(&cfg);
    let plan = PagePlan {
        raw: PageRecord {
            path: PathBuf::new(),
            region: CropRegion::Full,
            display_name: "single".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("single"),
            content_fingerprint: None,
        },
        matched: None,
        decision: None,
        no_mask: false,
    };
    let mut engine = RenderEngine::with_direct_resize();
    let ctx = RunContext::new();

    let res = engine.render_page(&raw, &top, &plan, &cfg_v2, &ctx);
    assert!(
        res.is_err(),
        "auto mode (no_mask=false) without ctd.onnx must return Err instead of silently outputting full top image"
    );
}

#[test]
fn repro_t01_align_homography_without_session_must_not_silently_resize() {
    let raw = make_color_image(64, 64);
    let top = make_color_image(48, 48);

    let res = align_image(&raw, &top, None, AlignMode::Homography);
    assert!(
        res.is_err(),
        "requesting AlignMode::Homography without an XFeat session must not silently succeed with DirectResize"
    );
}

#[test]
fn repro_t03_recursive_scan_excludes_output_dir() {
    let tmp = TempDir::new("manga_t03_recursive_scan");
    let raw_img = make_color_image(32, 32);
    raw_img
        .save(tmp.path().join("001.png"))
        .expect("save input page");

    let out_dir = tmp.path().join("remake_output");
    fs::create_dir_all(&out_dir).expect("create remake_output");
    raw_img
        .save(out_dir.join("001.png"))
        .expect("save previous output page");

    let unified_out_dir = tmp.path().join("remake").join("remake_output");
    fs::create_dir_all(&unified_out_dir).expect("create remake/remake_output");
    raw_img
        .save(unified_out_dir.join("001.png"))
        .expect("save unified output page");

    let pages = scan_pages(tmp.path(), true, false).expect("recursive scan");
    assert_eq!(
        pages.len(),
        1,
        "recursive scan must exclude remake and remake_output artifacts, found {} pages: {:?}",
        pages.len(),
        pages
    );
}
