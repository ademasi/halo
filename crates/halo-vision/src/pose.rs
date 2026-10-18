use halo_hailo::Tensor;
use halo_proto::POSE_KEYPOINTS;

use crate::detect::nms;

/// Keypoints per person.
pub const KEYPOINTS: usize = POSE_KEYPOINTS.len();
/// DFL bins per box side (Ultralytics' `reg_max`; the model zoo's
/// `regression_length: 15` is the index of the last bin).
pub const DFL_BINS: usize = 16;
const BOX_CHANNELS: u32 = 4 * DFL_BINS as u32;
const KEYPOINT_CHANNELS: u32 = 3 * KEYPOINTS as u32;

/// A person in net-input pixels; `keypoints` are `[x, y, visibility]` in
/// [`POSE_KEYPOINTS`] order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawPose {
    pub score: f32,
    pub bbox: [f32; 4],
    pub keypoints: [[f32; 3]; KEYPOINTS],
}

/// Decode the heads of a YOLOv8 pose HEF, which has no on-chip NMS. Each
/// stride has three NHWC outputs, told apart by their channel count: 64 =
/// box (4 sides × 16 DFL logits, side-major: left, top, right, bottom), 1 =
/// person score, 51 = 17 keypoints × (x, y, visibility logit). The grid size
/// gives the stride (`input_h / grid_h`). Applies NMS at `iou`.
///
/// This mirrors Hailo's own decoding of these HEFs, `_yolov8_decoding` and
/// `yolov8_pose_estimation_postprocess` in the model zoo,
/// <https://github.com/hailo-ai/hailo_model_zoo/blob/v5.4.0/hailo_model_zoo/core/postprocessing/pose_estimation_postprocessing.py>,
/// which TAPPAS repeats in C++,
/// <https://github.com/hailo-ai/tappas/blob/v5.4.0/core/hailo/libs/postprocesses/pose_estimation/yolov8pose_postprocess.cpp>:
///
/// - the cell centre is `((col + 0.5) * stride, (row + 0.5) * stride)`;
/// - each side's distance is the expected bin of the softmax over its 16
///   logits, times the stride; the box is centre − (left, top), centre +
///   (right, bottom);
/// - the score heads end in a sigmoid on the chip
///   (`change_output_activation(conv71, sigmoid)` and its siblings in the
///   model zoo's `yolov8s_pose.alls` and `yolov8m_pose.alls`), so scores are
///   compared as they are;
/// - a keypoint is `centre + (2 * raw - 0.5) * stride` on each axis
///   (Ultralytics' `(2 * raw + col) * stride`), and its visibility is the
///   sigmoid of the third value, which the chip leaves linear.
///
/// Cells under `threshold` are skipped before their box is decoded. A head
/// without its two partners, or with too little data for a cell, adds no
/// people. `None` when no stride has all three heads: the outputs are not a
/// YOLOv8 pose net's.
pub fn decode_yolov8_pose(
    outputs: &[Tensor],
    input_w: u32,
    input_h: u32,
    threshold: f32,
    iou: f32,
) -> Option<Vec<RawPose>> {
    let grid = |t: &Tensor| -> Option<(u32, u32, u32)> {
        let n = t.shape.len();
        (n >= 3).then(|| (t.shape[n - 3], t.shape[n - 2], t.shape[n - 1]))
    };
    let find = |gh: u32, gw: u32, c: u32| outputs.iter().find(|t| grid(t) == Some((gh, gw, c)));

    let (nb, nk) = (BOX_CHANNELS as usize, KEYPOINT_CHANNELS as usize);
    let (mut heads, mut people) = (0, Vec::new());
    for scores in outputs.iter().filter(|t| grid(t).is_some_and(|g| g.2 == 1)) {
        let (gh, gw, _) = grid(scores).expect("filtered");
        let (Some(boxes), Some(kpts)) = (find(gh, gw, BOX_CHANNELS), find(gh, gw, KEYPOINT_CHANNELS)) else {
            continue;
        };
        if gh == 0 || gw == 0 || input_h / gh == 0 || input_h / gh != input_w / gw {
            continue;
        }
        heads += 1;
        let stride = (input_h / gh) as f32;
        let cells = (gh * gw) as usize;
        for (cell, &score) in scores.data.iter().enumerate().take(cells) {
            if score.is_nan() || score < threshold {
                continue;
            }
            let (Some(d), Some(k)) = (
                boxes.data.get(cell * nb..(cell + 1) * nb),
                kpts.data.get(cell * nk..(cell + 1) * nk),
            ) else {
                continue;
            };
            let cx = ((cell as u32 % gw) as f32 + 0.5) * stride;
            let cy = ((cell as u32 / gw) as f32 + 0.5) * stride;
            let [l, t, r, b] = std::array::from_fn(|side| dfl(&d[side * DFL_BINS..(side + 1) * DFL_BINS]) * stride);
            let keypoints = std::array::from_fn(|j| {
                let [x, y, v] = [k[3 * j], k[3 * j + 1], k[3 * j + 2]];
                [cx + (2.0 * x - 0.5) * stride, cy + (2.0 * y - 0.5) * stride, sigmoid(v)]
            });
            people.push(RawPose {
                score,
                bbox: [cx - l, cy - t, cx + r, cy + b],
                keypoints,
            });
        }
    }
    if heads == 0 {
        return None;
    }
    let boxes: Vec<[f32; 4]> = people.iter().map(|p| p.bbox).collect();
    let scores: Vec<f32> = people.iter().map(|p| p.score).collect();
    Some(nms(&boxes, &scores, iou).into_iter().map(|i| people[i]).collect())
}

/// Distribution focal loss decoding: the expected bin index under the
/// softmax of one side's logits.
fn dfl(logits: &[f32]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut sum, mut weighted) = (0.0, 0.0);
    for (i, &l) in logits.iter().enumerate() {
        let e = (l - max).exp();
        sum += e;
        weighted += e * i as f32;
    }
    weighted / sum
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: u32 = 640;

    /// One stride's three heads for a `w`×`h` input, all zero, in the order
    /// the HEFs list them (box, score, keypoints).
    fn heads_for(stride: u32, w: u32, h: u32) -> [Tensor; 3] {
        let (gh, gw) = (h / stride, w / stride);
        let t = |name: &str, c: u32| Tensor {
            name: format!("{name}_{stride}"),
            shape: vec![gh, gw, c],
            data: vec![0.0; (gh * gw * c) as usize],
        };
        [t("box", BOX_CHANNELS), t("score", 1), t("kpts", KEYPOINT_CHANNELS)]
    }

    /// Heads for strides 8, 16 and 32 of a 640×640 input.
    fn heads() -> [[Tensor; 3]; 3] {
        [8, 16, 32].map(|s| heads_for(s, INPUT, INPUT))
    }

    fn flat<const N: usize>(h: [[Tensor; 3]; N]) -> Vec<Tensor> {
        h.into_iter().flatten().collect()
    }

    /// Write a person into one stride's heads at cell (`row`, `col`): box
    /// distances in whole strides (one peaked DFL bin each), keypoints in
    /// net-input pixels with their visibility logits.
    fn person(heads: &mut [Tensor; 3], (row, col): (u32, u32), score: f32, dist: [usize; 4], kpts: &[[f32; 3]; 17]) {
        // Every test input is 640 wide.
        let gw = heads[1].shape[1];
        let s = (INPUT / gw) as f32;
        let cell = (row * gw + col) as usize;
        let (cx, cy) = ((col as f32 + 0.5) * s, (row as f32 + 0.5) * s);
        heads[1].data[cell] = score;
        for (side, bin) in dist.into_iter().enumerate() {
            heads[0].data[cell * 64 + side * DFL_BINS + bin] = 40.0;
        }
        for (j, [x, y, v]) in kpts.iter().enumerate() {
            let k = cell * 51 + j * 3;
            heads[2].data[k..k + 3].copy_from_slice(&[((x - cx) / s + 0.5) / 2.0, ((y - cy) / s + 0.5) / 2.0, *v]);
        }
    }

    /// Keypoints on a diagonal from (x, y), 4 px apart, visibility logit 2.
    fn diagonal(x: f32, y: f32) -> [[f32; 3]; 17] {
        std::array::from_fn(|j| [x + 4.0 * j as f32, y + 4.0 * j as f32, 2.0])
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    fn scores(people: &[RawPose]) -> Vec<f32> {
        people.iter().map(|p| p.score).collect()
    }

    #[test]
    fn box_and_keypoints_round_trip() {
        let mut h = heads();
        let kpts = diagonal(300.0, 100.0);
        // Stride 16, row 12, col 20: centre (328, 200).
        person(&mut h[1], (12, 20), 0.9, [3, 4, 5, 6], &kpts);
        let people = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.9]);
        let p = people[0];
        let want = [328.0 - 48.0, 200.0 - 64.0, 328.0 + 80.0, 200.0 + 96.0];
        assert!(p.bbox.iter().zip(want).all(|(a, b)| close(*a, b)), "{:?}", p.bbox);
        for (got, want) in p.keypoints.iter().zip(kpts) {
            assert!(close(got[0], want[0]) && close(got[1], want[1]), "{got:?} vs {want:?}");
            assert!(close(got[2], sigmoid(2.0)), "{got:?}");
        }
    }

    #[test]
    fn keypoint_offsets_are_twice_the_raw_value_in_strides() {
        // Raw (0.25, 0.25) is the cell centre; each 0.5 more is one stride.
        let mut h = heads();
        person(&mut h[2], (4, 6), 0.9, [1, 1, 1, 1], &[[0.0; 3]; 17]);
        let k = 4 * 20 + 6;
        h[2][2].data[k * 51..k * 51 + 6].copy_from_slice(&[0.25, 0.25, 0.0, 0.75, -0.25, 0.0]);
        let p = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap()[0];
        let (cx, cy) = (6.5 * 32.0, 4.5 * 32.0);
        assert!(
            close(p.keypoints[0][0], cx) && close(p.keypoints[0][1], cy),
            "{:?}",
            p.keypoints[0]
        );
        assert!(close(p.keypoints[1][0], cx + 32.0), "{:?}", p.keypoints[1]);
        assert!(close(p.keypoints[1][1], cy - 32.0), "{:?}", p.keypoints[1]);
    }

    #[test]
    fn dfl_is_the_expected_bin() {
        let mut logits = [f32::NEG_INFINITY; DFL_BINS];
        logits[3] = 0.0;
        assert_eq!(dfl(&logits), 3.0);
        // Two equal bins: halfway between them.
        logits[4] = 0.0;
        assert!(close(dfl(&logits), 3.5));
        // Flat logits: the mean of 0..=15.
        assert!(close(dfl(&[1.0; DFL_BINS]), 7.5));
        // Large logits do not overflow.
        let mut big = [0.0; DFL_BINS];
        big[15] = 1000.0;
        assert_eq!(dfl(&big), 15.0);
    }

    #[test]
    fn fractional_distances_come_from_neighbouring_bins() {
        let mut h = heads();
        person(&mut h[2], (10, 10), 0.9, [2, 2, 2, 2], &diagonal(0.0, 0.0));
        // Left side: equal logits on bins 2 and 3 → 2.5 strides.
        let cell = 10 * 20 + 10;
        h[2][0].data[cell * 64 + 3] = 40.0;
        let p = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap()[0];
        assert!(close(p.bbox[0], 336.0 - 80.0), "{:?}", p.bbox);
        assert!(close(p.bbox[2], 336.0 + 64.0), "{:?}", p.bbox);
    }

    #[test]
    fn visibility_is_a_sigmoid() {
        let mut h = heads();
        let mut kpts = diagonal(100.0, 100.0);
        kpts[0][2] = 0.0;
        kpts[1][2] = -6.0;
        kpts[2][2] = 6.0;
        person(&mut h[2], (5, 5), 0.8, [1, 1, 1, 1], &kpts);
        let p = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap()[0];
        assert!(close(p.keypoints[0][2], 0.5));
        assert!(
            p.keypoints[1][2] < 0.01 && p.keypoints[2][2] > 0.99,
            "{:?}",
            p.keypoints
        );
    }

    #[test]
    fn threshold_drops_people_and_nan_scores() {
        let mut h = heads_for(32, INPUT, INPUT);
        let kpts = diagonal(10.0, 10.0);
        person(&mut h, (2, 2), 0.3, [1, 1, 1, 1], &kpts);
        person(&mut h, (10, 10), 0.6, [1, 1, 1, 1], &kpts);
        person(&mut h, (15, 15), f32::NAN, [1, 1, 1, 1], &kpts);
        let outs = flat([h]);
        let at = |t: f32, iou: f32| scores(&decode_yolov8_pose(&outs, INPUT, INPUT, t, iou).unwrap());
        assert_eq!(at(0.5, 0.7), [0.6]);
        assert_eq!(at(0.25, 0.7), [0.6, 0.3]);
        assert!(at(0.7, 0.7).is_empty());
        // Threshold 0 and NMS off: every cell but the NaN one.
        assert_eq!(at(0.0, 1.0).len(), 20 * 20 - 1);
    }

    /// The same person seen at strides 16 and 32 (boxes [264,264,392,392]
    /// and [272,272,400,400], IoU 0.78), and someone else far away.
    fn seen_twice() -> Vec<Tensor> {
        let mut h = heads();
        let kpts = diagonal(300.0, 300.0);
        person(&mut h[1], (20, 20), 0.7, [4, 4, 4, 4], &kpts);
        person(&mut h[2], (10, 10), 0.9, [2, 2, 2, 2], &kpts);
        person(&mut h[0], (5, 5), 0.6, [4, 4, 4, 4], &kpts);
        flat(h)
    }

    #[test]
    fn nms_keeps_the_best_view_across_strides() {
        let people = decode_yolov8_pose(&seen_twice(), INPUT, INPUT, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.9, 0.6]);
        assert!(close(people[0].bbox[0], 272.0), "{:?}", people[0].bbox);
        assert!(close(people[1].bbox[0], 12.0), "{:?}", people[1].bbox);
        // A stricter IoU keeps both views; best first either way.
        let people = decode_yolov8_pose(&seen_twice(), INPUT, INPUT, 0.5, 0.8).unwrap();
        assert_eq!(scores(&people), [0.9, 0.7, 0.6]);
    }

    #[test]
    fn heads_are_matched_by_shape_not_order_or_name() {
        let mut h = heads();
        person(&mut h[2], (3, 4), 0.95, [1, 2, 3, 4], &diagonal(100.0, 100.0));
        let mut outs = flat(h);
        outs.reverse();
        for t in &mut outs {
            t.name = "x".into();
            // A leading batch dimension is fine.
            t.shape.insert(0, 1);
        }
        let people = decode_yolov8_pose(&outs, INPUT, INPUT, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.95]);
        assert!(close(people[0].bbox[0], 4.5 * 32.0 - 32.0), "{:?}", people[0].bbox);
    }

    #[test]
    fn non_square_inputs() {
        // 640 wide, 384 high: stride 32 is a 12×20 grid.
        let mut h = heads_for(32, 640, 384);
        person(&mut h, (11, 19), 0.9, [1, 1, 1, 1], &diagonal(600.0, 300.0));
        let people = decode_yolov8_pose(&flat([h]), 640, 384, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.9]);
        let [x1, y1, x2, y2] = people[0].bbox;
        assert!(close(x1, 592.0) && close(y1, 336.0) && close(x2, 656.0) && close(y2, 400.0));
        assert!(close(people[0].keypoints[0][0], 600.0) && close(people[0].keypoints[0][1], 300.0));
    }

    #[test]
    fn empty_heads_have_nobody() {
        let people = decode_yolov8_pose(&flat(heads()), INPUT, INPUT, 0.25, 0.7).unwrap();
        assert!(people.is_empty());
    }

    #[test]
    fn outputs_of_other_nets_are_not_pose_heads() {
        let t = |shape: &[u32]| Tensor {
            name: String::new(),
            shape: shape.to_vec(),
            data: vec![0.0; shape.iter().product::<u32>() as usize],
        };
        assert_eq!(decode_yolov8_pose(&[], INPUT, INPUT, 0.5, 0.7), None);
        // A detector's NMS output, an embedding, SCRFD's heads.
        let others = [
            t(&[80, 100, 5]),
            t(&[1, 512]),
            t(&[80, 80, 2]),
            t(&[80, 80, 8]),
            t(&[80, 80, 20]),
        ];
        assert_eq!(decode_yolov8_pose(&others, INPUT, INPUT, 0.5, 0.7), None);
        // A score head without its partners, or with a box head of the wrong
        // grid.
        assert_eq!(decode_yolov8_pose(&[t(&[20, 20, 1])], INPUT, INPUT, 0.5, 0.7), None);
        let wrong_grid = [t(&[20, 20, 1]), t(&[40, 40, 64]), t(&[20, 20, 51])];
        assert_eq!(decode_yolov8_pose(&wrong_grid, INPUT, INPUT, 0.5, 0.7), None);
        // Zero-sized grids, or one whose stride differs across the axes.
        let zero = [t(&[0, 0, 1]), t(&[0, 0, 64]), t(&[0, 0, 51])];
        assert_eq!(decode_yolov8_pose(&zero, INPUT, INPUT, 0.5, 0.7), None);
        let skewed = [t(&[20, 40, 1]), t(&[20, 40, 64]), t(&[20, 40, 51])];
        assert_eq!(decode_yolov8_pose(&skewed, INPUT, INPUT, 0.5, 0.7), None);
        let too_fine = [t(&[800, 800, 1]), t(&[800, 800, 64]), t(&[800, 800, 51])];
        assert_eq!(decode_yolov8_pose(&too_fine, INPUT, INPUT, 0.5, 0.7), None);
    }

    #[test]
    fn misshaped_and_truncated_heads_are_skipped() {
        let kpts = diagonal(50.0, 50.0);
        // Stride 32's keypoint head has 50 channels: that stride is out, the
        // person at stride 16 still comes through.
        let mut h = heads();
        person(&mut h[1], (3, 3), 0.8, [1, 1, 1, 1], &kpts);
        person(&mut h[2], (15, 15), 0.9, [1, 1, 1, 1], &kpts);
        h[2][2].shape = vec![20, 20, 50];
        let people = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.8]);

        // Box and keypoint data cut short: cells past the end are dropped,
        // earlier ones still decode.
        let mut h = heads();
        person(&mut h[2], (1, 1), 0.8, [1, 1, 1, 1], &kpts);
        person(&mut h[2], (19, 19), 0.9, [1, 1, 1, 1], &kpts);
        h[2][0].data.truncate(64 * 100);
        let people = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.8]);
        let mut h = heads();
        person(&mut h[2], (1, 1), 0.8, [1, 1, 1, 1], &kpts);
        person(&mut h[2], (19, 19), 0.9, [1, 1, 1, 1], &kpts);
        h[2][2].data.truncate(51 * 100 + 7);
        h[2][1].data.truncate(399);
        let people = decode_yolov8_pose(&flat(h), INPUT, INPUT, 0.5, 0.7).unwrap();
        assert_eq!(scores(&people), [0.8]);
    }
}
