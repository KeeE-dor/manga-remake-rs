use image::{GrayImage, Rgb, RgbImage};

/// Exact integer SoftAlpha compositing per Section 3.2:
/// `round((base * (255 - mask) + top * mask) / 255)` computed independently per channel.
///
/// - When `mask` is `None`, `top` is composited as fully opaque (`m = 255`) wherever it lies in bounds.
/// - When `mask` is `Some(m)`, pixels outside either `top` or `m` keep `base`.
pub fn blend_soft_alpha_opt(base: &RgbImage, top: &RgbImage, mask: Option<&GrayImage>) -> RgbImage {
    let (w, h) = base.dimensions();
    let mut out = base.clone();
    for y in 0..h {
        for x in 0..w {
            if x >= top.width() || y >= top.height() {
                continue;
            }
            let m = match mask {
                Some(m) if x < m.width() && y < m.height() => u32::from(m.get_pixel(x, y)[0]),
                Some(_) => continue,
                None => 255,
            };
            if m == 0 {
                continue;
            }
            let t = top.get_pixel(x, y);
            if m == 255 {
                out.put_pixel(x, y, *t);
                continue;
            }
            let b = base.get_pixel(x, y);
            let inv = 255 - m;
            let mix = |bv: u8, tv: u8| -> u8 {
                ((u32::from(bv) * inv + u32::from(tv) * m + 127) / 255) as u8
            };
            out.put_pixel(
                x,
                y,
                Rgb([mix(b[0], t[0]), mix(b[1], t[1]), mix(b[2], t[2])]),
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn test_blend_soft_alpha_opt_some_none_and_oob() {
        let base = RgbImage::from_pixel(4, 4, Rgb([0, 100, 200]));
        let top = RgbImage::from_pixel(2, 3, Rgb([255, 200, 0]));
        let mut mask = GrayImage::from_pixel(3, 2, Luma([128]));
        mask.put_pixel(0, 0, Luma([0]));
        mask.put_pixel(1, 0, Luma([255]));
        mask.put_pixel(0, 1, Luma([128]));

        // With mask: in-bounds mixes, mask==0 keeps base, mask==255 copies top, OOB keeps base.
        let blended = blend_soft_alpha_opt(&base, &top, Some(&mask));
        assert_eq!(*blended.get_pixel(0, 0), Rgb([0, 100, 200]));
        assert_eq!(*blended.get_pixel(1, 0), Rgb([255, 200, 0]));
        assert_eq!(*blended.get_pixel(0, 1), Rgb([128, 150, 100]));
        assert_eq!(*blended.get_pixel(0, 2), Rgb([0, 100, 200]));
        assert_eq!(*blended.get_pixel(2, 0), Rgb([0, 100, 200]));

        // Without mask: top is opaque where in bounds, base elsewhere.
        let opaque = blend_soft_alpha_opt(&base, &top, None);
        assert_eq!(*opaque.get_pixel(0, 0), Rgb([255, 200, 0]));
        assert_eq!(*opaque.get_pixel(1, 2), Rgb([255, 200, 0]));
        assert_eq!(*opaque.get_pixel(2, 0), Rgb([0, 100, 200]));
        assert_eq!(*opaque.get_pixel(0, 3), Rgb([0, 100, 200]));
    }
}
