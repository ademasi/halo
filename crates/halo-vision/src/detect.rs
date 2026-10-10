/// A detection in normalized net-input coordinates, `[x1, y1, x2, y2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawDetection {
    pub class_id: u32,
    pub score: f32,
    pub bbox: [f32; 4],
}

/// Parse a dequantized `HAILO_NMS_BY_CLASS` output: for each class in order, a
/// box count followed by that many `[y_min, x_min, y_max, x_max, score]`.
/// Boxes under `threshold` are dropped; a truncated buffer ends the parse.
/// Sorted by score, best first.
pub fn parse_nms_by_class(data: &[f32], num_classes: usize, threshold: f32) -> Vec<RawDetection> {
    let mut out = Vec::new();
    let mut i = 0;
    for class_id in 0..num_classes {
        let Some(&count) = data.get(i) else { break };
        i += 1;
        for _ in 0..count.max(0.0) as usize {
            let Some(b) = data.get(i..i + 5) else { break };
            i += 5;
            if b[4] >= threshold {
                out.push(RawDetection {
                    class_id: class_id as u32,
                    score: b[4],
                    bbox: [b[1], b[0], b[3], b[2]],
                });
            }
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

/// Intersection over union of two `[x1,y1,x2,y2]` boxes.
pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Greedy non-maximum suppression; returns kept indices, best score first.
pub fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len().min(scores.len())).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut keep: Vec<usize> = Vec::new();
    for i in order {
        if keep.iter().all(|&k| iou(&boxes[k], &boxes[i]) <= iou_threshold) {
            keep.push(i);
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_packed_classes() {
        // class 0: none; class 1: two boxes (one under threshold); class 2: one
        let data = [
            0.0, 2.0, 0.1, 0.2, 0.3, 0.4, 0.9, 0.0, 0.0, 1.0, 1.0, 0.1, 1.0, 0.5, 0.5, 0.6, 0.6, 0.7,
        ];
        let d = parse_nms_by_class(&data, 3, 0.25);
        assert_eq!(d.len(), 2);
        assert_eq!(
            d[0],
            RawDetection {
                class_id: 1,
                score: 0.9,
                bbox: [0.2, 0.1, 0.4, 0.3]
            }
        );
        assert_eq!(d[1].class_id, 2);
        assert!(parse_nms_by_class(&[3.0, 0.1], 5, 0.0).is_empty());
    }

    #[test]
    fn nms_suppresses_overlaps() {
        let boxes = [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]];
        assert_eq!(nms(&boxes, &[0.8, 0.9, 0.5], 0.5), vec![1, 2]);
        assert_eq!(iou(&boxes[0], &boxes[2]), 0.0);
    }
}
