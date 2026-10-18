//! `halo detect --save` and `halo pose --save`: the results drawn onto the
//! image, a box and a `label score` tag per object (and for pose the
//! skeleton and its keypoints), with a stats strip added below it.

use std::path::{Path, PathBuf};

use anyhow::Context;
use font8x8::UnicodeFonts;
use halo_proto::{DetectResponse, POSE_SKELETON, PoseResponse};
use image::codecs::jpeg::JpegEncoder;
use image::{ImageFormat, Rgb, RgbImage};

/// Box and tag colors, picked by class id.
const PALETTE: [u32; 20] = [
    0xff3838, 0xff9d97, 0xff701f, 0xffb21d, 0xcfd231, 0x48f90a, 0x92cc17, 0x3ddb86, 0x1a9334, 0x00d4bb, 0x2c99a8,
    0x00c2ff, 0x344593, 0x6473ff, 0x0018ec, 0x8438ff, 0x520085, 0xcb38ff, 0xff95c8, 0xff37c7,
];
const JPEG_QUALITY: u8 = 90;
/// Keypoints under this score are not drawn, nor the limbs that end in them
/// (as Hailo's model zoo and Ultralytics draw them).
pub const KEYPOINT_MIN_SCORE: f32 = 0.5;

/// A response that can be drawn onto the image it came from.
pub trait Annotate {
    fn draw(&self, img: RgbImage) -> RgbImage;
}

impl Annotate for DetectResponse {
    fn draw(&self, img: RgbImage) -> RgbImage {
        render(img, self)
    }
}

impl Annotate for PoseResponse {
    fn draw(&self, img: RgbImage) -> RgbImage {
        render_pose(img, self)
    }
}

/// `<stem>.<task>.jpg` next to a JPEG, `<stem>.<task>.png` next to anything
/// else (`task`: `detect`, `pose`).
pub fn default_path(image: &Path, task: &str) -> PathBuf {
    let stem = image
        .file_stem()
        .map_or_else(|| "image".into(), |s| s.to_string_lossy().into_owned());
    let ext = image.extension().map(|e| e.to_string_lossy().to_lowercase());
    let out = if matches!(ext.as_deref(), Some("jpg" | "jpeg")) {
        "jpg"
    } else {
        "png"
    };
    image.with_file_name(format!("{stem}.{task}.{out}"))
}

/// Decodes `src`, draws `r` on it and writes `dst`; the format follows
/// `dst`'s extension.
pub fn save(src: &Path, r: &impl Annotate, dst: &Path) -> anyhow::Result<()> {
    let bytes = std::fs::read(src).with_context(|| format!("reading {}", src.display()))?;
    // The same decode as halod's, so the boxes land on the same pixels
    // (neither applies EXIF orientation).
    let img = image::load_from_memory(&bytes)
        .with_context(|| format!("decoding {}", src.display()))?
        .to_rgb8();
    let img = r.draw(img);
    let format = ImageFormat::from_path(dst).with_context(|| format!("{}: unknown image format", dst.display()))?;
    let written = if format == ImageFormat::Jpeg {
        std::fs::File::create(dst)
            .map_err(image::ImageError::from)
            .and_then(|f| {
                img.write_with_encoder(JpegEncoder::new_with_quality(std::io::BufWriter::new(f), JPEG_QUALITY))
            })
    } else {
        img.save_with_format(dst, format)
    };
    written.with_context(|| format!("writing {}", dst.display()))
}

/// The image with `r`'s boxes and tags drawn on, and a black strip below
/// it with the model, detection count, size and inference time. The strip
/// adds rows rather than covering any of the picture.
pub fn render(mut img: RgbImage, r: &DetectResponse) -> RgbImage {
    let Some(g) = Geometry::of(&img, r.width, r.height) else {
        return img;
    };
    let boxes: Vec<_> = r
        .detections
        .iter()
        .map(|d| {
            let tag = format!("{} {:.2}", d.label, d.score);
            (g.rect(d.bbox), color(d.class_id), tag)
        })
        .collect();
    for &((x1, y1, x2, y2), c, _) in &boxes {
        outline(&mut img, x1, y1, x2, y2, g.thick, c);
    }
    tags(&mut img, &g, &boxes);

    let n = r.detections.len();
    let s = if n == 1 { "" } else { "s" };
    let stats = format!(
        "{} · {n} detection{s} · {}×{} · {:.1} ms",
        r.model, r.width, r.height, r.ms
    );
    with_stats(img, &g, &stats)
}

/// The image with each person's box, `person score` tag, skeleton and
/// keypoints drawn on, a color per person, and the stats strip below.
/// Keypoints under [`KEYPOINT_MIN_SCORE`] are left out, with their limbs.
pub fn render_pose(mut img: RgbImage, r: &PoseResponse) -> RgbImage {
    let Some(g) = Geometry::of(&img, r.width, r.height) else {
        return img;
    };
    let people: Vec<_> = r
        .poses
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let tag = format!("person {:.2}", p.score);
            (g.rect(p.bbox), color(i as u32), tag)
        })
        .collect();
    for &((x1, y1, x2, y2), c, _) in &people {
        outline(&mut img, x1, y1, x2, y2, g.thick, c);
    }
    let radius = (g.thick + 2) as f32;
    for (p, &(_, c, _)) in r.poses.iter().zip(&people) {
        let seen = |k: usize| p.keypoints[k][2] >= KEYPOINT_MIN_SCORE;
        let at = |k: usize| (p.keypoints[k][0] * g.sx, p.keypoints[k][1] * g.sy);
        for &(a, b) in POSE_SKELETON.iter().filter(|&&(a, b)| seen(a) && seen(b)) {
            line(&mut img, at(a), at(b), g.thick + 1, c);
        }
        // Dots over the limbs: the person's color with a contrasting core.
        for k in (0..p.keypoints.len()).filter(|&k| seen(k)) {
            let (x, y) = at(k);
            disc(&mut img, x, y, radius, c);
            disc(&mut img, x, y, radius / 2.0, contrast(c));
        }
    }
    tags(&mut img, &g, &people);

    let n = r.poses.len();
    let who = if n == 1 { "person" } else { "people" };
    let stats = format!("{} · {n} {who} · {}×{} · {:.1} ms", r.model, r.width, r.height, r.ms);
    with_stats(img, &g, &stats)
}

/// How results in halod's pixels map onto this image, and how thick to draw.
struct Geometry {
    w: u32,
    h: u32,
    sx: f32,
    sy: f32,
    thick: u32,
    scale: u32,
    pad: u32,
}

impl Geometry {
    /// None for an empty image.
    fn of(img: &RgbImage, width: u32, height: u32) -> Option<Self> {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            return None;
        }
        // Results are in the pixels halod decoded; rescale should this
        // decode differ.
        let sx = if width > 0 { w as f32 / width as f32 } else { 1.0 };
        let sy = if height > 0 { h as f32 / height as f32 } else { 1.0 };
        let short = w.min(h);
        let scale = (short / 320).max(1);
        Some(Self {
            w,
            h,
            sx,
            sy,
            thick: (short / 300).max(2),
            scale,
            pad: scale.max(2),
        })
    }

    /// `[x1, y1, x2, y2]` in halod's pixels → a rectangle clamped to the image.
    fn rect(&self, [x1, y1, x2, y2]: [f32; 4]) -> (u32, u32, u32, u32) {
        let px = |v: f32, s: f32, max: u32| (v * s).round().clamp(0.0, (max - 1) as f32) as u32;
        (
            px(x1, self.sx, self.w),
            px(y1, self.sy, self.h),
            px(x2, self.sx, self.w),
            px(y2, self.sy, self.h),
        )
    }
}

/// A box (`x1, y1, x2, y2` in image pixels), its color and its tag.
type Tagged = ((u32, u32, u32, u32), Rgb<u8>, String);

/// A tag on each box, drawn after every box (and skeleton), so nothing
/// crosses a tag.
fn tags(img: &mut RgbImage, g: &Geometry, boxes: &[Tagged]) {
    let (scale, pad) = (g.scale, g.pad);
    for ((x1, y1, ..), c, tag) in boxes {
        let (tw, th) = (text_width(tag, scale) + 2 * pad, 8 * scale + 2 * pad);
        // Above the box when it fits, else just inside its top edge; moved
        // left rather than cut off at the right edge.
        let ty = if *y1 >= th { y1 - th } else { *y1 };
        let tx = (*x1).min(g.w.saturating_sub(tw));
        fill(img, tx, ty, tw, th, *c);
        text(img, tx + pad, ty + pad, tag, scale, contrast(*c));
    }
}

/// `img` with a black strip added below it, `stats` written on it in white.
fn with_stats(img: RgbImage, g: &Geometry, stats: &str) -> RgbImage {
    let (scale, pad) = (g.scale, g.pad);
    let mut out = RgbImage::from_pixel(g.w, g.h + 8 * scale + 2 * pad, Rgb([0, 0, 0]));
    image::imageops::replace(&mut out, &img, 0, 0);
    text(&mut out, pad, g.h + pad, stats, scale, Rgb([255, 255, 255]));
    out
}

fn color(class_id: u32) -> Rgb<u8> {
    let v = PALETTE[class_id as usize % PALETTE.len()];
    Rgb([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// Black on light colors, white on dark ones.
fn contrast(c: Rgb<u8>) -> Rgb<u8> {
    let [r, g, b] = c.0.map(u32::from);
    if 299 * r + 587 * g + 114 * b > 150_000 {
        Rgb([0, 0, 0])
    } else {
        Rgb([255, 255, 255])
    }
}

/// A rectangle, clipped to the image.
fn fill(img: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, c: Rgb<u8>) {
    let (iw, ih) = img.dimensions();
    for yy in y.min(ih)..y.saturating_add(h).min(ih) {
        for xx in x.min(iw)..x.saturating_add(w).min(iw) {
            img.put_pixel(xx, yy, c);
        }
    }
}

/// A `t`-pixel frame whose outer edge is the box.
fn outline(img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, t: u32, c: Rgb<u8>) {
    let (w, h) = (x2.saturating_sub(x1) + 1, y2.saturating_sub(y1) + 1);
    fill(img, x1, y1, w, t, c);
    fill(img, x1, (y2 + 1).saturating_sub(t), w, t, c);
    fill(img, x1, y1, t, h, c);
    fill(img, (x2 + 1).saturating_sub(t), y1, t, h, c);
}

/// A filled circle around (`cx`, `cy`), clipped to the image.
fn disc(img: &mut RgbImage, cx: f32, cy: f32, r: f32, c: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let span = |mid: f32, max: u32| {
        let lo = (mid - r).floor().max(0.0);
        let hi = (mid + r).ceil().min(max as f32 - 1.0);
        (lo <= hi).then_some(lo as u32..=hi as u32)
    };
    let (Some(xs), Some(ys)) = (span(cx, w), span(cy, h)) else {
        return;
    };
    for y in ys {
        for x in xs.clone() {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            if dx * dx + dy * dy <= r * r {
                img.put_pixel(x, y, c);
            }
        }
    }
}

/// A `t`-pixel-wide segment, clipped to the image.
fn line(img: &mut RgbImage, (x0, y0): (f32, f32), (x1, y1): (f32, f32), t: u32, c: Rgb<u8>) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as u32;
    for i in 0..=steps {
        let f = i as f32 / steps as f32;
        disc(img, x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, t as f32 / 2.0, c);
    }
}

fn text_width(s: &str, scale: u32) -> u32 {
    s.chars().count() as u32 * 8 * scale
}

/// 8×8 bitmap glyphs, each pixel a `scale`-sized square; characters the
/// font lacks print as `?`.
fn text(img: &mut RgbImage, x: u32, y: u32, s: &str, scale: u32, c: Rgb<u8>) {
    for (i, ch) in s.chars().enumerate() {
        let glyph = font8x8::BASIC_FONTS
            .get(ch)
            .or_else(|| font8x8::LATIN_FONTS.get(ch))
            .or_else(|| font8x8::BASIC_FONTS.get('?'))
            .unwrap_or_default();
        let gx = x + i as u32 * 8 * scale;
        for (row, bits) in glyph.into_iter().enumerate() {
            for col in 0..8 {
                if (bits >> col) & 1 == 1 {
                    fill(img, gx + col * scale, y + row as u32 * scale, scale, scale, c);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use halo_proto::{Detection, Pose};

    use super::*;

    fn response(bbox: [f32; 4]) -> DetectResponse {
        DetectResponse {
            model: "yolov8n".into(),
            width: 200,
            height: 160,
            ms: 4.2,
            detections: vec![Detection {
                label: "cat".into(),
                class_id: 0,
                score: 0.91,
                bbox,
            }],
        }
    }

    #[test]
    fn default_paths() {
        assert_eq!(
            default_path(Path::new("a/cat.JPG"), "detect"),
            Path::new("a/cat.detect.jpg")
        );
        assert_eq!(
            default_path(Path::new("cat.jpeg"), "detect"),
            Path::new("cat.detect.jpg")
        );
        assert_eq!(
            default_path(Path::new("cat.webp"), "detect"),
            Path::new("cat.detect.png")
        );
        assert_eq!(default_path(Path::new("cat"), "detect"), Path::new("cat.detect.png"));
        assert_eq!(
            default_path(Path::new("a/run.jpg"), "pose"),
            Path::new("a/run.pose.jpg")
        );
    }

    #[test]
    fn draws_box_tag_and_stats() {
        let white = Rgb([255, 255, 255]);
        let img = render(
            RgbImage::from_pixel(200, 160, white),
            &response([40.0, 60.0, 150.0, 140.0]),
        );
        let red = color(0);
        // Left edge and bottom edge of the box; its inside is untouched.
        assert_eq!(img.get_pixel(40, 100), &red);
        assert_eq!(img.get_pixel(41, 100), &red);
        assert_eq!(img.get_pixel(100, 140), &red);
        assert_eq!(img.get_pixel(100, 100), &white);
        // The tag sits above the box, its background in the box color.
        assert_eq!(img.get_pixel(40, 50), &red);
        // The stats strip is added below: 8 px glyphs plus 2 px of padding
        // around them, black with white text; the picture keeps its corner.
        assert_eq!(img.dimensions(), (200, 172));
        assert_eq!(img.get_pixel(0, 0), &white);
        assert_eq!(img.get_pixel(0, 165), &Rgb([0, 0, 0]));
        assert!((162..170).any(|y| (2..60).any(|x| img.get_pixel(x, y) == &white)));
    }

    #[test]
    fn tag_goes_inside_at_the_top_and_boxes_are_clipped() {
        let img = render(
            RgbImage::from_pixel(200, 160, Rgb([255, 255, 255])),
            &response([-20.0, 0.0, 500.0, 900.0]),
        );
        assert_eq!(img.get_pixel(0, 100), &color(0));
        assert_eq!(img.get_pixel(199, 159), &color(0));
    }

    #[test]
    fn tags_stay_inside_the_right_edge() {
        let img = render(
            RgbImage::from_pixel(200, 160, Rgb([255, 255, 255])),
            &response([180.0, 60.0, 199.0, 140.0]),
        );
        // "cat 0.91" is 64 px of glyphs plus 2 × 2 px of padding: it ends at
        // the right edge instead of past it.
        assert_eq!(img.get_pixel(199, 50), &color(0));
        assert_eq!(img.get_pixel(200 - 68, 50), &color(0));
        assert_eq!(img.get_pixel(200 - 69, 50), &Rgb([255, 255, 255]));
    }

    #[test]
    fn rescales_when_the_decode_differs() {
        let img = render(
            RgbImage::from_pixel(400, 320, Rgb([255, 255, 255])),
            &response([40.0, 60.0, 150.0, 140.0]),
        );
        assert_eq!(img.get_pixel(80, 200), &color(0));
    }

    #[test]
    fn saves_jpeg_and_png() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.png");
        RgbImage::from_pixel(200, 160, Rgb([10, 20, 30])).save(&src).unwrap();
        let r = response([40.0, 60.0, 150.0, 140.0]);
        for name in ["out.jpg", "out.png"] {
            let dst = dir.path().join(name);
            save(&src, &r, &dst).unwrap();
            let back = image::open(&dst).unwrap();
            assert_eq!((back.width(), back.height()), (200, 172));
        }
        assert!(save(&src, &r, &dir.path().join("out.xyz")).is_err());
    }

    /// One person standing in a 200×160 image: shoulders at y 50, hips at
    /// y 100, the left wrist (9) hidden.
    fn pose_response() -> PoseResponse {
        let mut keypoints = [[0.0, 0.0, 0.9]; 17];
        let at = [
            (100.0, 30.0),
            (104.0, 26.0),
            (96.0, 26.0),
            (108.0, 28.0),
            (92.0, 28.0),
            (120.0, 50.0),
            (80.0, 50.0),
            (130.0, 75.0),
            (70.0, 75.0),
            (135.0, 95.0),
            (65.0, 95.0),
            (112.0, 100.0),
            (88.0, 100.0),
            (114.0, 125.0),
            (86.0, 125.0),
            (115.0, 150.0),
            (85.0, 150.0),
        ];
        for (k, (x, y)) in keypoints.iter_mut().zip(at) {
            (k[0], k[1]) = (x, y);
        }
        keypoints[9][2] = 0.2;
        PoseResponse {
            model: "yolov8s_pose".into(),
            width: 200,
            height: 160,
            ms: 9.1,
            poses: vec![Pose {
                score: 0.88,
                bbox: [60.0, 20.0, 140.0, 155.0],
                keypoints,
            }],
        }
    }

    #[test]
    fn draws_skeleton_keypoints_box_and_stats() {
        let (gray, white) = (Rgb([128, 128, 128]), Rgb([255, 255, 255]));
        let img = render_pose(RgbImage::from_pixel(200, 160, gray), &pose_response());
        let (person, core) = (color(0), contrast(color(0)));
        assert_ne!(core, gray);
        assert_eq!(img.dimensions(), (200, 172));
        // The box's left edge, the shoulder line (5–6) halfway, the right
        // shoulder's dot and its core.
        assert_eq!(img.get_pixel(60, 120), &person);
        assert_eq!(img.get_pixel(100, 50), &person);
        assert_eq!(img.get_pixel(83, 50), &person);
        assert_eq!(img.get_pixel(80, 50), &core);
        // The right forearm (8–10) is drawn; the left one (7–9) ends in the
        // hidden wrist, so neither it nor the wrist's dot is.
        assert_eq!(img.get_pixel(67, 85), &person);
        assert_eq!(img.get_pixel(133, 85), &gray);
        assert_eq!(img.get_pixel(135, 95), &gray);
        // Off the skeleton, inside the box: untouched.
        assert_eq!(img.get_pixel(100, 140), &gray);
        // Stats strip below, white text on black.
        assert_eq!(img.get_pixel(0, 165), &Rgb([0, 0, 0]));
        assert!((162..170).any(|y| (2..60).any(|x| img.get_pixel(x, y) == &white)));
    }

    #[test]
    fn people_get_their_own_colors_and_keypoints_rescale() {
        let mut r = pose_response();
        let mut second = r.poses[0].clone();
        second.keypoints.iter_mut().for_each(|k| k[0] -= 50.0);
        r.poses.push(second);
        // The same response on a picture twice the size halod decoded.
        let img = render_pose(RgbImage::from_pixel(400, 320, Rgb([255, 255, 255])), &r);
        assert_eq!(img.get_pixel(200, 100), &color(0), "first shoulder line, scaled");
        assert_eq!(img.get_pixel(100, 100), &color(1), "second shoulder line");
        assert_ne!(color(0), color(1));
        // Nobody: the picture plus the strip.
        r.poses.clear();
        let empty = render_pose(RgbImage::from_pixel(200, 160, Rgb([255, 255, 255])), &r);
        assert_eq!(empty.dimensions(), (200, 172));
        assert_eq!(empty.get_pixel(100, 50), &Rgb([255, 255, 255]));
    }

    #[test]
    fn lines_and_discs_clip_to_the_image() {
        let mut img = RgbImage::new(10, 10);
        let red = Rgb([255, 0, 0]);
        line(&mut img, (-20.0, 5.0), (30.0, 5.0), 2, red);
        disc(&mut img, -50.0, -50.0, 3.0, red);
        disc(&mut img, 9.5, 0.0, 2.0, red);
        assert_eq!(img.get_pixel(0, 5), &red);
        assert_eq!(img.get_pixel(9, 5), &red);
        assert_eq!(img.get_pixel(9, 0), &red);
        assert_eq!(img.get_pixel(0, 0), &Rgb([0, 0, 0]));
    }

    #[test]
    fn saves_pose_images() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.png");
        RgbImage::from_pixel(200, 160, Rgb([10, 20, 30])).save(&src).unwrap();
        let dst = dir.path().join("in.pose.jpg");
        save(&src, &pose_response(), &dst).unwrap();
        assert_eq!(image::open(&dst).unwrap().height(), 172);
    }

    #[test]
    fn glyphs_cover_the_stats_line() {
        for ch in "yolov11s · 3 detections · 640×480 · 29.1 ms · 2 people".chars() {
            assert!(
                font8x8::BASIC_FONTS
                    .get(ch)
                    .or_else(|| font8x8::LATIN_FONTS.get(ch))
                    .is_some(),
                "{ch:?}"
            );
        }
    }
}
