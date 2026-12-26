use super::*;

#[derive(Debug, Clone)]
pub struct TpsModel {
    ctrl_pts: Vec<[f64; 2]>,
    weights_x: DVector<f64>,
    weights_y: DVector<f64>,
}

fn tps_rbf(r_sq: f64) -> f64 {
    if r_sq <= 1e-12 {
        0.0
    } else {
        r_sq * (r_sq + 1e-12).ln()
    }
}

impl TpsModel {
    /// Fits a regularized Thin-Plate Spline mapping `dst -> src` (for inverse warping).
    pub fn fit(dst_pts: &[[f64; 2]], src_pts: &[[f64; 2]], lambda: f64) -> Option<Self> {
        let n = dst_pts.len();
        if n < 3 || n != src_pts.len() {
            return None;
        }
        let dim = n + 3;
        let mut l = DMatrix::zeros(dim, dim);

        for i in 0..n {
            for j in 0..n {
                let dx = dst_pts[i][0] - dst_pts[j][0];
                let dy = dst_pts[i][1] - dst_pts[j][1];
                l[(i, j)] = tps_rbf(dx * dx + dy * dy);
            }
            l[(i, i)] += lambda;

            l[(i, n)] = 1.0;
            l[(i, n + 1)] = dst_pts[i][0];
            l[(i, n + 2)] = dst_pts[i][1];

            l[(n, i)] = 1.0;
            l[(n + 1, i)] = dst_pts[i][0];
            l[(n + 2, i)] = dst_pts[i][1];
        }

        let mut bx = DVector::zeros(dim);
        let mut by = DVector::zeros(dim);
        for i in 0..n {
            bx[i] = src_pts[i][0];
            by[i] = src_pts[i][1];
        }

        let lu = l.lu();
        let weights_x = lu.solve(&bx)?;
        let weights_y = lu.solve(&by)?;

        Some(Self {
            ctrl_pts: dst_pts.to_vec(),
            weights_x,
            weights_y,
        })
    }

    pub fn eval(&self, p: [f64; 2]) -> [f64; 2] {
        let n = self.ctrl_pts.len();
        let mut x = self.weights_x[n] + self.weights_x[n + 1] * p[0] + self.weights_x[n + 2] * p[1];
        let mut y = self.weights_y[n] + self.weights_y[n + 1] * p[0] + self.weights_y[n + 2] * p[1];
        for i in 0..n {
            let dx = p[0] - self.ctrl_pts[i][0];
            let dy = p[1] - self.ctrl_pts[i][1];
            let u = tps_rbf(dx * dx + dy * dy);
            x += self.weights_x[i] * u;
            y += self.weights_y[i] * u;
        }
        [x, y]
    }
}

/// Sparse-grid accelerated TPS inverse warp with parallel bilinear interpolation.
pub fn warp_tps(src: &RgbImage, tps: &TpsModel, out_w: u32, out_h: u32, step: u32) -> RgbImage {
    if out_w == 0 || out_h == 0 {
        return RgbImage::new(out_w, out_h);
    }
    let step = step.max(1);
    let gw = out_w.div_ceil(step) + 1;
    let gh = out_h.div_ceil(step) + 1;

    let grid: Vec<[f64; 2]> = (0..gh)
        .into_par_iter()
        .flat_map_iter(|gy| {
            let y = (gy * step).min(out_h.saturating_sub(1)) as f64;
            (0..gw).map(move |gx| {
                let x = (gx * step).min(out_w.saturating_sub(1)) as f64;
                tps.eval([x, y])
            })
        })
        .collect();

    let row_len = (out_w * 3) as usize;
    let mut out_buf = vec![255u8; row_len * out_h as usize];

    out_buf
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let y_u = y as u32;
            let gy = (y_u / step).min(gh.saturating_sub(2));
            let y0 = gy * step;
            let y1 = ((gy + 1) * step).min(out_h - 1);
            let fy = if y1 > y0 {
                (y_u - y0) as f64 / (y1 - y0) as f64
            } else {
                0.0
            };

            for x in 0..out_w {
                let gx = (x / step).min(gw.saturating_sub(2));
                let x0 = gx * step;
                let x1 = ((gx + 1) * step).min(out_w - 1);
                let fx = if x1 > x0 {
                    (x - x0) as f64 / (x1 - x0) as f64
                } else {
                    0.0
                };

                let p00 = grid[(gy * gw + gx) as usize];
                let p10 = grid[(gy * gw + gx + 1) as usize];
                let p01 = grid[((gy + 1) * gw + gx) as usize];
                let p11 = grid[((gy + 1) * gw + gx + 1) as usize];

                let sx = (p00[0] * (1.0 - fx) + p10[0] * fx) * (1.0 - fy)
                    + (p01[0] * (1.0 - fx) + p11[0] * fx) * fy;
                let sy = (p00[1] * (1.0 - fx) + p10[1] * fx) * (1.0 - fy)
                    + (p01[1] * (1.0 - fx) + p11[1] * fx) * fy;

                let px = sample_bilinear_rgb(src, sx, sy).0;
                let idx = (x * 3) as usize;
                row[idx] = px[0];
                row[idx + 1] = px[1];
                row[idx + 2] = px[2];
            }
        });

    RgbImage::from_raw(out_w, out_h, out_buf).unwrap_or_else(|| RgbImage::new(out_w, out_h))
}

pub(super) fn subsample_uniform<T: Clone>(items: &[T], max_count: usize) -> Vec<T> {
    if items.len() <= max_count {
        return items.to_vec();
    }
    let step = items.len() as f64 / max_count as f64;
    (0..max_count)
        .map(|i| items[((i as f64 * step).floor() as usize).min(items.len() - 1)].clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warp_tps_handles_zero_dims_and_border_strip_interpolation() {
        let dst = [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0], [20.0, 20.0]];
        let src_pts = [[2.0, 3.0], [22.0, 3.0], [2.0, 23.0], [22.0, 23.0]];
        let tps = TpsModel::fit(&dst, &src_pts, 1e-6).expect("fit tps");

        let src = RgbImage::from_fn(32, 32, |x, y| {
            Rgb([(x * 7) as u8, (y * 7) as u8, ((x + y) * 3) as u8])
        });

        assert_eq!(warp_tps(&src, &tps, 0, 10, 16).dimensions(), (0, 10));
        assert_eq!(warp_tps(&src, &tps, 10, 0, 16).dimensions(), (10, 0));

        // 20x20 with step 16 leaves a 3-pixel border cell [16..=19].
        let warped = warp_tps(&src, &tps, 20, 20, 16);
        assert_eq!(warped.dimensions(), (20, 20));
        for y in 0..20 {
            for x in 0..20 {
                let expected = *src.get_pixel(x + 2, y + 3);
                let actual = *warped.get_pixel(x, y);
                for c in 0..3 {
                    assert!(
                        actual[c].abs_diff(expected[c]) <= 1,
                        "mismatch at ({x},{y}) ch={c}: got {} expected {}",
                        actual[c],
                        expected[c]
                    );
                }
            }
        }
    }
}

