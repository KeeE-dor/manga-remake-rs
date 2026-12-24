use image::{GrayImage, Luma, Rgb, RgbImage};
use manga_core::adapters::onnx::{dino_descriptor, verify_weight, ActualDevice, SessionManager};
use manga_core::matcher::ResNet50FeatureExtractor;
use manga_core::ports::{FeatureExtractor, RunContext};
use manga_core::split::{CropRegion, PageRef};
use std::path::Path;

#[test]
fn corrupted_model_is_rejected() {
    let dir = std::env::temp_dir().join(format!("model-rejection-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let p = dir.join("ctd.onnx");
    std::fs::write(&p, b"partial").unwrap();
    assert!(verify_weight(&p).is_err());
    std::fs::remove_file(p).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
#[ignore = "requires optional model weights"]
fn live_dino_and_upscale() {
    let root = Path::new("../../models");
    let gpu = std::env::var_os("TEST_DIRECTML").is_some();
    let model = root.join("dinov2_vits14.onnx");
    verify_weight(&model).unwrap();
    let sm = SessionManager::new();
    let d = sm
        .get_or_load(&dino_descriptor(), &model, gpu, true)
        .unwrap();
    let device = d.lock().unwrap().actual_device;
    eprintln!("DINO requested_gpu={gpu}, actual={device:?}");
    if !gpu {
        assert_eq!(device, ActualDevice::Cpu);
    }
    let mut extractor = ResNet50FeatureExtractor::new(d);
    let dir = std::env::temp_dir().join(format!("manga-audit-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let mut pages = Vec::new();
    for i in 0..2 {
        let path = dir.join(format!("{i}.png"));
        RgbImage::from_fn(123, 160, |x, y| {
            Rgb([if (x * (1 + i) + y * (2 - i)) % 32 < 8 {
                0
            } else {
                255
            }; 3])
        })
        .save(&path)
        .unwrap();
        pages.push(PageRef {
            path,
            relative_path: "a".into(),
            display_name: format!("{i}"),
            source_root_id: "test".into(),
            region: CropRegion::Full,
            content_fingerprint: None,
        });
    }
    let pair = extractor.extract(&pages, &RunContext::new()).unwrap();
    let solo = extractor.extract(&pages[1..], &RunContext::new()).unwrap();
    for page in pages {
        std::fs::remove_file(page.path).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
    assert_eq!(pair.len(), 2);
    assert!(pair.iter().all(|p| p.vector.len() == 384));
    let cos = |a: &Vec<f32>, b: &Vec<f32>| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let same = cos(&pair[1].vector, &solo[0].vector);
    let different = cos(&pair[0].vector, &solo[0].vector);
    eprintln!("DINO similarity same={same} different={different}");
    assert!(same > 0.99 && same > different);
    let sr = root.join("mangajanai_x2.onnx");
    verify_weight(&sr).unwrap();
    let mut session = manga_core::ort_session::build_session(&sr, gpu).unwrap();
    let base = RgbImage::from_fn(95, 111, |x, y| Rgb([((3 * x + 5 * y) % 250) as u8; 3]));
    let mask = GrayImage::from_fn(95, 111, |x, y| {
        Luma([if x < 45 && y < 67 { 255 } else { 0 }])
    });
    let result = manga_core::upscale::upscale_bubble_rois(&base, &mask, &mut session, 8).unwrap();
    assert_eq!(result.dimensions(), base.dimensions());
    assert!(base
        .enumerate_pixels()
        .all(|(x, y, p)| mask[(x, y)][0] > 0 || *p == result[(x, y)]));
    assert!(result != base);
}
