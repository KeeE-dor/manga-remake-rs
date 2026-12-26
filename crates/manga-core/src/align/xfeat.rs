use super::*;
use nalgebra::Vector3;
use ndarray::Array4;
use ort::value::Tensor;

pub(super) type XFeatFeatures = (Vec<[f64; 2]>, Vec<Vec<f32>>);

pub(super) fn extract_xfeat(
    img: &RgbImage,
    session: &mut Session,
) -> Result<XFeatFeatures, CoreError> {
    let (orig_w, orig_h) = img.dimensions();
    // Scale down to keep longest side <= 1024 and divisible by 32 for XFeat compatibility.
    let max_side = 1024.0f32;
    let scale = (max_side / orig_w.max(orig_h) as f32).min(1.0);
    let in_w = (((orig_w as f32 * scale) / 32.0).round() as u32 * 32).max(32);
    let in_h = (((orig_h as f32 * scale) / 32.0).round() as u32 * 32).max(32);

    let src = Image::from_vec_u8(orig_w, orig_h, img.as_raw().clone(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("xfeat resize src error: {e}")))?;
    let mut dst = Image::new(in_w, in_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src, &mut dst, None)
        .map_err(|e| CoreError::InvalidInput(format!("xfeat resize error: {e}")))?;

    let buf = dst.buffer();
    let plane = (in_w * in_h) as usize;
    let mut tensor_data = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        tensor_data[i] = buf[i * 3] as f32 / 255.0;
        tensor_data[plane + i] = buf[i * 3 + 1] as f32 / 255.0;
        tensor_data[2 * plane + i] = buf[i * 3 + 2] as f32 / 255.0;
    }

    let input_arr = Array4::from_shape_vec((1, 3, in_h as usize, in_w as usize), tensor_data)
        .map_err(|e| CoreError::Ort(format!("Failed to build XFeat input: {e}")))?;
    let input_tensor = Tensor::from_array(input_arr)
        .map_err(|e| CoreError::Ort(format!("Failed to create XFeat tensor: {e}")))?;

    let outputs = session
        .run(ort::inputs![input_tensor])
        .map_err(|e| CoreError::Ort(format!("XFeat inference failed: {e}")))?;

    // Kornia XFeat backbone exports dense descriptors plus full-resolution
    // keypoint heatmap and reliability. Suppress adjacent peaks before sampling.
    let get = |name:&str| outputs.get(name).ok_or_else(||CoreError::Ort(format!("XFeat missing {name}")))?
        .try_extract_tensor::<f32>().map_err(|e|CoreError::Ort(e.to_string()));
    let (ds,d)=get("descriptors")?;
    let (hs,heat)=get("heatmap")?;
    let (rs,rel)=get("reliability")?;
    let (w,h)=(in_w as usize,in_h as usize);
    let (dw,dh)=(w/8,h/8);
    let rel_is_full = rs.as_ref() == [1, 1, h as i64, w as i64];
    let rel_is_coarse = rs.as_ref() == [1, 1, dh as i64, dw as i64];
    if ds.as_ref() != [1, 64, dh as i64, dw as i64]
        || hs.as_ref() != [1, 1, h as i64, w as i64]
        || (!rel_is_full && !rel_is_coarse)
    {
        return Err(CoreError::Ort(format!(
            "Invalid XFeat output dimensions: descriptors={ds:?}, heatmap={hs:?}, reliability={rs:?}"
        )));
    }
    let _ = ();
    let mut peaks=Vec::new();
    for y in 4..h-4 {for x in 4..w-4 {
        let i=y*w+x;
        let rel_val = if rel_is_full {
            rel[i]
        } else {
            rel[(y / 8).min(dh - 1) * dw + (x / 8).min(dw - 1)]
        };
        let score = heat[i] * rel_val;
        if heat[i]>0.05 && score.is_finite() && score>0.0001 &&
          (y-2..=y+2).all(|v|(x-2..=x+2).all(|u|heat[v*w+u]<=heat[i])){
            peaks.push((score,x,y));
        }
    }}
    peaks.sort_unstable_by(|a,b|b.0.total_cmp(&a.0));
    let mut kps=Vec::new();
    let mut descs=Vec::new();
    for (_,x,y) in peaks.into_iter().take(1024){
        let fx=(x as f32+0.5)/8.-0.5;
        let fy=(y as f32+0.5)/8.-0.5;
        let fx = fx.clamp(0.0, (dw.saturating_sub(1)) as f32 - 1e-4);
        let fy = fy.clamp(0.0, (dh.saturating_sub(1)) as f32 - 1e-4);
        let (ix, iy) = ((fx as usize).min(dw.saturating_sub(2)), (fy as usize).min(dh.saturating_sub(2)));
        let (a, b) = (fx - ix as f32, fy - iy as f32);
        let mut desc=Vec::with_capacity(64);
        for c in 0..64{
            let i=(c*dh+iy)*dw+ix;
            desc.push((1.-b)*((1.-a)*d[i]+a*d[i+1])+b*((1.-a)*d[i+dw]+a*d[i+dw+1]));
        }
        let norm=desc.iter().map(|v|v*v).sum::<f32>().sqrt();
        if norm>1e-6 && norm.is_finite(){
            for v in &mut desc{*v/=norm}
            kps.push([x as f64*orig_w as f64/w as f64,y as f64*orig_h as f64/h as f64]);
            descs.push(desc);
        }
    }
    Ok((kps, descs))
}

fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn best_and_second(query: &[f32], candidates: &[Vec<f32>]) -> Option<(usize, f32, f32)> {
    if candidates.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_d = f32::INFINITY;
    let mut second_d = f32::INFINITY;
    for (idx, c) in candidates.iter().enumerate() {
        let d = l2_distance_sq(query, c);
        if d < best_d {
            second_d = best_d;
            best_d = d;
            best_idx = idx;
        } else if d < second_d {
            second_d = d;
        }
    }
    Some((best_idx, best_d.sqrt(), second_d.sqrt()))
}

/// Mutual nearest neighbor matching with Lowe's ratio test.
/// Explicit direction: candidate page `top` -> reference page `base`.
pub fn match_descriptors_mnn(
    desc_top: &[Vec<f32>],
    desc_base: &[Vec<f32>],
    ratio_threshold: f32,
) -> Vec<(usize, usize)> {
    if desc_top.is_empty() || desc_base.is_empty() {
        return Vec::new();
    }
    let mut matches = Vec::new();
    for (i, d_top) in desc_top.iter().enumerate() {
        let Some((j, best_d, second_d)) = best_and_second(d_top, desc_base) else {
            continue;
        };
        if second_d.is_finite() && best_d > ratio_threshold * second_d {
            continue;
        }
        if let Some((back_i, _, _)) = best_and_second(&desc_base[j], desc_top) {
            if back_i == i {
                matches.push((i, j));
            }
        }
    }
    matches
}

/// Backward-compatible alias for `match_descriptors_mnn` (`src=top`, `dst=base`).
pub fn mutual_nearest_neighbor(
    desc_src: &[Vec<f32>],
    desc_dst: &[Vec<f32>],
    ratio_threshold: f32,
) -> Vec<(usize, usize)> {
    match_descriptors_mnn(desc_src, desc_dst, ratio_threshold)
}

fn hartley_normalize(pts: &[[f64; 2]]) -> Option<(Vec<[f64; 2]>, Matrix3<f64>)> {
    if pts.is_empty() {
        return None;
    }
    let n = pts.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n;
    cy /= n;

    let mut mean_dist = 0.0;
    for p in pts {
        mean_dist += ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt();
    }
    mean_dist /= n;
    if mean_dist < 1e-12 {
        return None;
    }

    let scale = std::f64::consts::SQRT_2 / mean_dist;
    let t = Matrix3::new(
        scale, 0.0, -scale * cx,
        0.0, scale, -scale * cy,
        0.0, 0.0, 1.0,
    );
    let norm_pts = pts
        .iter()
        .map(|p| [(p[0] - cx) * scale, (p[1] - cy) * scale])
        .collect();
    Some((norm_pts, t))
}

/// Normalized DLT (Hartley normalization + SVD) to estimate 3x3 Homography H mapping src -> dst.
pub fn compute_homography_dlt(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Matrix3<f64>> {
    let n = src.len();
    if n < 4 || n != dst.len() {
        return None;
    }

    let (src_n, t_src) = hartley_normalize(src)?;
    let (dst_n, t_dst) = hartley_normalize(dst)?;
    let t_dst_inv = t_dst.try_inverse()?;

    let mut ata = nalgebra::SMatrix::<f64, 9, 9>::zeros();
    for i in 0..n {
        let [x, y] = src_n[i];
        let [u, v] = dst_n[i];

        let r0 = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        let r1 = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];

        for c in 0..9 {
            for k in 0..9 {
                ata[(c, k)] += r0[c] * r0[k] + r1[c] * r1[k];
            }
        }
    }

    let eigen = ata.symmetric_eigen();
    let mut min_idx = 0usize;
    let mut min_val = eigen.eigenvalues[0];
    for i in 1..9 {
        if eigen.eigenvalues[i] < min_val {
            min_val = eigen.eigenvalues[i];
            min_idx = i;
        }
    }
    let vec = eigen.eigenvectors.column(min_idx);
    let h_norm = Matrix3::new(
        vec[0], vec[1], vec[2],
        vec[3], vec[4], vec[5],
        vec[6], vec[7], vec[8],
    );

    let mut h = t_dst_inv * h_norm * t_src;
    if h[(2, 2)].abs() > 1e-12 {
        h /= h[(2, 2)];
    } else if h.norm() < 1e-12 {
        return None;
    }
    Some(h)
}

pub fn apply_homography(h: &Matrix3<f64>, p: [f64; 2]) -> Option<[f64; 2]> {
    let v = h * Vector3::new(p[0], p[1], 1.0);
    if v[2].abs() < 1e-12 {
        return None;
    }
    Some([v[0] / v[2], v[1] / v[2]])
}

pub fn ransac_homography(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    iterations: usize,
    reproj_thresh: f64,
) -> Option<(Matrix3<f64>, Vec<usize>)> {
    let n = src.len();
    if n < 4 || n != dst.len() {
        return None;
    }

    let thresh_sq = reproj_thresh * reproj_thresh;
    let mut rng = XorShift64(0x5EED_CAFE_BABE_1234);
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_h: Option<Matrix3<f64>> = None;

    for _ in 0..iterations {
        let mut sample_idx = [0usize; 4];
        let mut count = 0;
        while count < 4 {
            let idx = rng.next_usize(n);
            if !sample_idx[..count].contains(&idx) {
                sample_idx[count] = idx;
                count += 1;
            }
        }

        let s4 = [
            src[sample_idx[0]],
            src[sample_idx[1]],
            src[sample_idx[2]],
            src[sample_idx[3]],
        ];
        let d4 = [
            dst[sample_idx[0]],
            dst[sample_idx[1]],
            dst[sample_idx[2]],
            dst[sample_idx[3]],
        ];

        let Some(h) = compute_homography_dlt(&s4, &d4) else {
            continue;
        };

        let mut inliers = Vec::new();
        for i in 0..n {
            if let Some(proj) = apply_homography(&h, src[i]) {
                let dx = proj[0] - dst[i][0];
                let dy = proj[1] - dst[i][1];
                if dx * dx + dy * dy <= thresh_sq {
                    inliers.push(i);
                }
            }
        }

        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_h = Some(h);
        }
    }

    if best_inliers.len() >= 4 {
        let in_src: Vec<[f64; 2]> = best_inliers.iter().map(|&i| src[i]).collect();
        let in_dst: Vec<[f64; 2]> = best_inliers.iter().map(|&i| dst[i]).collect();
        let refit_h = compute_homography_dlt(&in_src, &in_dst).or(best_h)?;
        Some((refit_h, best_inliers))
    } else {
        None
    }
}

pub(super) fn sample_bilinear_rgb(img: &RgbImage, x: f64, y: f64) -> Rgb<u8> {
    let (w, h) = img.dimensions();
    if w == 0
        || h == 0
        || !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x > (w - 1) as f64
        || y > (h - 1) as f64
    {
        return Rgb([255, 255, 255]);
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let v00 = p00[c] as f64;
        let v10 = p10[c] as f64;
        let v01 = p01[c] as f64;
        let v11 = p11[c] as f64;
        let top = v00 * (1.0 - fx) + v10 * fx;
        let bot = v01 * (1.0 - fx) + v11 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(out)
}

/// Parallel inverse bilinear warp using homography H (mapping src -> dst).
pub fn warp_perspective(src: &RgbImage, h: &Matrix3<f64>, out_w: u32, out_h: u32) -> Option<RgbImage> {
    if out_w == 0 || out_h == 0 {
        return Some(RgbImage::new(out_w, out_h));
    }
    let h_inv = h.try_inverse()?;
    let row_len = (out_w * 3) as usize;
    let mut out_buf = vec![255u8; row_len * out_h as usize];

    out_buf
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f64;
            for x in 0..out_w {
                let xf = x as f64;
                if let Some([sx, sy]) = apply_homography(&h_inv, [xf, yf]) {
                    let px = sample_bilinear_rgb(src, sx, sy).0;
                    let idx = (x * 3) as usize;
                    row[idx] = px[0];
                    row[idx + 1] = px[1];
                    row[idx + 2] = px[2];
                }
            }
        });

    RgbImage::from_raw(out_w, out_h, out_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_bilinear_and_warp_perspective_handle_zero_dims_and_nan() {
        let empty = RgbImage::new(0, 0);
        assert_eq!(sample_bilinear_rgb(&empty, 0.0, 0.0), Rgb([255, 255, 255]));

        let img = RgbImage::from_pixel(4, 4, Rgb([10, 20, 30]));
        assert_eq!(
            sample_bilinear_rgb(&img, f64::NAN, 1.0),
            Rgb([255, 255, 255])
        );
        assert_eq!(
            sample_bilinear_rgb(&img, 1.0, f64::INFINITY),
            Rgb([255, 255, 255])
        );

        let eye = Matrix3::identity();
        assert_eq!(
            warp_perspective(&img, &eye, 0, 4).expect("zero w").dimensions(),
            (0, 4)
        );
        assert_eq!(
            warp_perspective(&img, &eye, 4, 0).expect("zero h").dimensions(),
            (4, 0)
        );
    }
}
