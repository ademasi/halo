use std::sync::LazyLock;

/// COCO-80 class names in the order YOLO/Hailo NMS class ids use.
pub const COCO_LABELS: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

pub fn coco_label(id: usize) -> &'static str {
    COCO_LABELS.get(id).copied().unwrap_or("unknown")
}

/// ImageNet-1k class names by index (the torchvision/Keras order, one per line).
static IMAGENET_LABELS: LazyLock<Vec<&'static str>> =
    LazyLock::new(|| include_str!("imagenet_labels.txt").lines().collect());

/// ImageNet class name; out-of-range ids read "class <id>".
pub fn imagenet_label(id: usize) -> String {
    IMAGENET_LABELS
        .get(id)
        .map_or_else(|| format!("class {id}"), |s| (*s).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_tables() {
        assert_eq!(IMAGENET_LABELS.len(), 1000);
        assert_eq!(imagenet_label(0), "tench");
        assert_eq!(imagenet_label(162), "beagle");
        assert_eq!(imagenet_label(281), "tabby");
        assert_eq!(imagenet_label(999), "toilet tissue");
        assert_eq!(imagenet_label(1000), "class 1000");
        assert_eq!(
            (coco_label(0), coco_label(5), coco_label(79)),
            ("person", "bus", "toothbrush")
        );
        assert_eq!(coco_label(80), "unknown");
    }
}
