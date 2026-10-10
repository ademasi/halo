use halo_hailo::Tensor;
use halo_proto::Face;
use image::{Rgb, RgbImage};

use crate::detect::nms;

/// A face in net-input pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawFace {
    pub score: f32,
    pub bbox: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
}

/// Decode SCRFD heads. Tensors are told apart by their last dimension
/// (2 = scores, 8 = box distances, 20 = landmark offsets, NHWC, 2 anchors per
/// cell) and their grid size gives the stride (`input_h / grid_h`). Scores are
/// taken as probabilities; distances and offsets are in stride units from the
/// anchor at `(col * stride, row * stride)`. Applies NMS at `iou`.
pub fn decode_scrfd(outputs: &[Tensor], input_w: u32, input_h: u32, threshold: f32, iou: f32) -> Vec<RawFace> {
    let grid = |t: &Tensor| -> Option<(u32, u32, u32)> {
        let n = t.shape.len();
        (n >= 3).then(|| (t.shape[n - 3], t.shape[n - 2], t.shape[n - 1]))
    };
    let find = |gh: u32, gw: u32, c: u32| outputs.iter().find(|t| grid(t) == Some((gh, gw, c)));

    let mut faces = Vec::new();
    for scores in outputs.iter().filter(|t| grid(t).is_some_and(|g| g.2 == 2)) {
        let (gh, gw, anchors) = grid(scores).expect("filtered");
        let (Some(boxes), Some(kps)) = (find(gh, gw, 8), find(gh, gw, 20)) else {
            continue;
        };
        if gh == 0 || gw == 0 {
            continue;
        }
        let stride = (input_h / gh) as f32;
        debug_assert_eq!(input_w / gw, input_h / gh);
        for (i, &score) in scores.data.iter().enumerate() {
            if score < threshold {
                continue;
            }
            let cell = i / anchors as usize;
            let (cx, cy) = ((cell as u32 % gw) as f32 * stride, (cell as u32 / gw) as f32 * stride);
            let (Some(d), Some(k)) = (boxes.data.get(i * 4..i * 4 + 4), kps.data.get(i * 10..i * 10 + 10)) else {
                continue;
            };
            let bbox = [
                cx - d[0] * stride,
                cy - d[1] * stride,
                cx + d[2] * stride,
                cy + d[3] * stride,
            ];
            let landmarks = std::array::from_fn(|j| [cx + k[2 * j] * stride, cy + k[2 * j + 1] * stride]);
            faces.push(RawFace { score, bbox, landmarks });
        }
    }
    let boxes: Vec<[f32; 4]> = faces.iter().map(|f| f.bbox).collect();
    let scores: Vec<f32> = faces.iter().map(|f| f.score).collect();
    nms(&boxes, &scores, iou).into_iter().map(|i| faces[i]).collect()
}

/// Side of the aligned face crop that [`align_face`] makes and ArcFace takes.
pub const FACE_CROP: u32 = 112;

/// The face with the largest box, if any.
pub fn largest_face(faces: &[Face]) -> Option<&Face> {
    let area = |f: &Face| (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]);
    faces.iter().max_by(|a, b| area(a).total_cmp(&area(b)))
}

/// ArcFace's canonical landmark positions in a 112×112 crop.
pub const ARCFACE_REFERENCE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Warp the face with these landmarks (original pixels) to a 112×112 crop
/// aligned on [`ARCFACE_REFERENCE`] (least-squares similarity transform,
/// bilinear sampling, black outside the image).
pub fn align_face(img: &RgbImage, landmarks: &[[f32; 2]; 5]) -> RgbImage {
    let mean = |p: &[[f32; 2]; 5]| {
        let (sx, sy) = p.iter().fold((0.0, 0.0), |(x, y), q| (x + q[0], y + q[1]));
        (sx / 5.0, sy / 5.0)
    };
    let (smx, smy) = mean(landmarks);
    let (dmx, dmy) = mean(&ARCFACE_REFERENCE);
    // dst = [a -b; b a] * src + t
    let (mut num_a, mut num_b, mut den) = (0.0, 0.0, 0.0);
    for (s, d) in landmarks.iter().zip(ARCFACE_REFERENCE.iter()) {
        let (sx, sy, dx, dy) = (s[0] - smx, s[1] - smy, d[0] - dmx, d[1] - dmy);
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
        den += sx * sx + sy * sy;
    }
    let mut out = RgbImage::new(FACE_CROP, FACE_CROP);
    if den <= f32::EPSILON {
        return out;
    }
    let (a, b) = (num_a / den, num_b / den);
    let (tx, ty) = (dmx - (a * smx - b * smy), dmy - (b * smx + a * smy));
    let det = a * a + b * b;
    for (u, v, px) in out.enumerate_pixels_mut() {
        let (du, dv) = (u as f32 - tx, v as f32 - ty);
        let (x, y) = ((a * du + b * dv) / det, (-b * du + a * dv) / det);
        *px = bilinear(img, x, y);
    }
    out
}

fn bilinear(img: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let (w, h) = img.dimensions();
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return Rgb([0, 0, 0]);
    }
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx, yy| img.get_pixel(xx, yy).0.map(f32::from);
    let (p00, p10, p01, p11) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
    Rgb(std::array::from_fn(|c| {
        let top = p00[c] * (1.0 - fx) + p10[c] * fx;
        let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
        (top * (1.0 - fy) + bot * fy).round() as u8
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_identity_keeps_reference() {
        let mut img = RgbImage::from_pixel(112, 112, Rgb([0, 0, 0]));
        img.put_pixel(56, 72, Rgb([255, 255, 255]));
        let out = align_face(&img, &ARCFACE_REFERENCE);
        assert_eq!(out.dimensions(), (112, 112));
        assert_eq!(out.get_pixel(56, 72), &Rgb([255, 255, 255]));
    }

    #[test]
    fn align_undoes_scale_and_shift() {
        // Image twice as large, landmarks shifted by (10, 20).
        let lm = ARCFACE_REFERENCE.map(|[x, y]| [x * 2.0 + 10.0, y * 2.0 + 20.0]);
        let mut img = RgbImage::new(300, 300);
        let nose = lm[2];
        let (nx, ny) = (nose[0].round() as u32, nose[1].round() as u32);
        for (x, y) in (nx - 2..=nx + 2).flat_map(|x| (ny - 2..=ny + 2).map(move |y| (x, y))) {
            img.put_pixel(x, y, Rgb([200, 0, 0]));
        }
        let out = align_face(&img, &lm);
        let p = out.get_pixel(
            ARCFACE_REFERENCE[2][0].round() as u32,
            ARCFACE_REFERENCE[2][1].round() as u32,
        );
        assert_eq!(p, &Rgb([200, 0, 0]));
        assert_eq!(out.get_pixel(5, 5), &Rgb([0, 0, 0]));
    }

    #[test]
    fn picks_the_largest_face() {
        let face = |bbox| Face {
            score: 0.9,
            bbox,
            landmarks: [[0.0; 2]; 5],
        };
        let faces = [
            face([0.0, 0.0, 10.0, 10.0]),
            face([5.0, 5.0, 30.0, 20.0]),
            face([0.0, 0.0, 12.0, 12.0]),
        ];
        assert_eq!(largest_face(&faces), Some(&faces[1]));
        assert_eq!(largest_face(&[]), None);
    }

    #[test]
    fn decode_ignores_low_scores() {
        let t = |c: u32, data: Vec<f32>| Tensor {
            name: String::new(),
            shape: vec![2, 2, c],
            data,
        };
        let mut score = vec![0.0; 8];
        score[3] = 0.8; // cell 1 (row 0, col 1), anchor 1
        let mut bbox = vec![0.0; 32];
        bbox[12..16].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        let outs = [t(2, score), t(8, bbox), t(20, vec![0.0; 80])];
        let faces = decode_scrfd(&outs, 64, 64, 0.5, 0.4);
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].bbox, [0.0, -32.0, 64.0, 32.0]);
        assert_eq!(faces[0].landmarks[0], [32.0, 0.0]);
    }
}
