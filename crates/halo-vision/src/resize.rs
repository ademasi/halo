//! RGB8 resizing for net inputs. `image`'s generic filters cost 70–200 ms per
//! frame on a Raspberry Pi CM5 (Cortex-A76); this integer version does the
//! same job in a few ms: an integer box reduction first (anti-aliasing for
//! big downscales), then bilinear sampling with pixel centers aligned.

use image::RgbImage;

/// Resize to exactly `w`×`h` (both > 0).
pub(crate) fn resize(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (sw, sh) = img.dimensions();
    if (sw, sh) == (w, h) {
        return img.clone();
    }
    let k = (sw / w).min(sh / h);
    if k >= 2 {
        bilinear(&box_shrink(img, k), w, h)
    } else {
        bilinear(img, w, h)
    }
}

/// Average every `k`×`k` block (a partial last row/column is dropped).
fn box_shrink(img: &RgbImage, k: u32) -> RgbImage {
    let (w, h) = (img.width() / k, img.height() / k);
    let (k, stride) = (k as usize, img.width() as usize * 3);
    let src = img.as_raw();
    let n = (k * k) as u32;
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    let mut acc = vec![0u32; w as usize * 3];
    for y in 0..h as usize {
        acc.fill(0);
        for row in src[y * k * stride..].chunks_exact(stride).take(k) {
            let (pixels, _) = row.as_chunks::<3>();
            for (a, block) in acc.as_chunks_mut::<3>().0.iter_mut().zip(pixels.chunks_exact(k)) {
                for px in block {
                    a[0] += u32::from(px[0]);
                    a[1] += u32::from(px[1]);
                    a[2] += u32::from(px[2]);
                }
            }
        }
        out.extend(acc.iter().map(|&s| ((s + n / 2) / n) as u8));
    }
    RgbImage::from_raw(w, h, out).expect("sized above")
}

/// For each destination index: the two source indices and the weight of the
/// second, in 1/256.
fn taps(src: u32, dst: u32) -> Vec<(usize, usize, u32)> {
    let scale = src as f32 / dst as f32;
    (0..dst)
        .map(|i| {
            let s = ((i as f32 + 0.5) * scale - 0.5).clamp(0.0, (src - 1) as f32);
            let i0 = s as u32;
            let i1 = (i0 + 1).min(src - 1);
            (i0 as usize, i1 as usize, ((s - i0 as f32) * 256.0).round() as u32)
        })
        .collect()
}

fn bilinear(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (sw, sh) = img.dimensions();
    let (xs, ys) = (taps(sw, w), taps(sh, h));
    let (src, stride) = (img.as_raw(), sw as usize * 3);
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    for &(y0, y1, fy) in &ys {
        let (r0, r1) = (&src[y0 * stride..][..stride], &src[y1 * stride..][..stride]);
        for &(x0, x1, fx) in &xs {
            for c in 0..3 {
                let p = |r: &[u8], x: usize| u32::from(r[x * 3 + c]);
                let top = p(r0, x0) * (256 - fx) + p(r0, x1) * fx;
                let bot = p(r1, x0) * (256 - fx) + p(r1, x1) * fx;
                out.push(((top * (256 - fy) + bot * fy + (1 << 15)) >> 16) as u8);
            }
        }
    }
    RgbImage::from_raw(w, h, out).expect("sized above")
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    #[test]
    fn flat_stays_flat_any_direction() {
        let img = RgbImage::from_pixel(37, 23, Rgb([10, 200, 77]));
        for (w, h) in [(640, 640), (5, 3), (37, 23), (12, 50)] {
            let out = resize(&img, w, h);
            assert_eq!(out.dimensions(), (w, h));
            assert!(out.pixels().all(|p| *p == Rgb([10, 200, 77])));
        }
    }

    #[test]
    fn downscale_averages_blocks() {
        // 2×2 checkerboard of 0/200 → 1×1 of 100.
        let img = RgbImage::from_fn(4, 4, |x, y| Rgb([if (x + y) % 2 == 0 { 0 } else { 200 }; 3]));
        assert_eq!(resize(&img, 2, 2).get_pixel(1, 1), &Rgb([100; 3]));
        assert_eq!(resize(&img, 1, 1).get_pixel(0, 0), &Rgb([100; 3]));
    }

    #[test]
    fn upscale_interpolates_between_centers() {
        let img = RgbImage::from_fn(2, 1, |x, _| Rgb([if x == 0 { 0 } else { 255 }; 3]));
        let out = resize(&img, 4, 1);
        let row: Vec<u8> = out.pixels().map(|p| p[0]).collect();
        assert_eq!(row, vec![0, 64, 191, 255]);
    }
}
