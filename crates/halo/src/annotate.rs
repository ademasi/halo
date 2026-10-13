//! `halo detect --save`: the detections drawn onto the image, a box and a
//! `label score` tag per object, with a stats strip added below it.

use std::path::{Path, PathBuf};

use anyhow::Context;
use font8x8::UnicodeFonts;
use halo_proto::DetectResponse;
use image::codecs::jpeg::JpegEncoder;
use image::{ImageFormat, Rgb, RgbImage};

/// Box and tag colors, picked by class id.
const PALETTE: [u32; 20] = [
    0xff3838, 0xff9d97, 0xff701f, 0xffb21d, 0xcfd231, 0x48f90a, 0x92cc17, 0x3ddb86, 0x1a9334, 0x00d4bb, 0x2c99a8,
    0x00c2ff, 0x344593, 0x6473ff, 0x0018ec, 0x8438ff, 0x520085, 0xcb38ff, 0xff95c8, 0xff37c7,
];
const JPEG_QUALITY: u8 = 90;

/// `<stem>.detect.jpg` next to a JPEG, `<stem>.detect.png` next to anything
/// else.
pub fn default_path(image: &Path) -> PathBuf {
    let stem = image
        .file_stem()
        .map_or_else(|| "image".into(), |s| s.to_string_lossy().into_owned());
    let ext = image.extension().map(|e| e.to_string_lossy().to_lowercase());
    let out = if matches!(ext.as_deref(), Some("jpg" | "jpeg")) {
        "jpg"
    } else {
        "png"
    };
    image.with_file_name(format!("{stem}.detect.{out}"))
}

/// Decodes `src`, draws `r` on it and writes `dst`; the format follows
/// `dst`'s extension.
pub fn save(src: &Path, r: &DetectResponse, dst: &Path) -> anyhow::Result<()> {
    let bytes = std::fs::read(src).with_context(|| format!("reading {}", src.display()))?;
    // The same decode as halod's, so the boxes land on the same pixels
    // (neither applies EXIF orientation).
    let img = image::load_from_memory(&bytes)
        .with_context(|| format!("decoding {}", src.display()))?
        .to_rgb8();
    let img = render(img, r);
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
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return img;
    }
    // Boxes are in the pixels halod decoded; rescale should this decode
    // differ.
    let sx = if r.width > 0 { w as f32 / r.width as f32 } else { 1.0 };
    let sy = if r.height > 0 { h as f32 / r.height as f32 } else { 1.0 };
    let short = w.min(h);
    let thick = (short / 300).max(2);
    let scale = (short / 320).max(1);
    let pad = scale.max(2);

    let boxes: Vec<_> = r
        .detections
        .iter()
        .map(|d| {
            let px = |v: f32, s: f32, max: u32| (v * s).round().clamp(0.0, (max - 1) as f32) as u32;
            let [x1, y1, x2, y2] = d.bbox;
            let rect = (px(x1, sx, w), px(y1, sy, h), px(x2, sx, w), px(y2, sy, h));
            (rect, color(d.class_id), format!("{} {:.2}", d.label, d.score))
        })
        .collect();
    for &((x1, y1, x2, y2), c, _) in &boxes {
        outline(&mut img, x1, y1, x2, y2, thick, c);
    }
    // Tags after every box, so no box crosses a tag.
    for ((x1, y1, ..), c, tag) in &boxes {
        let (tw, th) = (text_width(tag, scale) + 2 * pad, 8 * scale + 2 * pad);
        // Above the box when it fits, else just inside its top edge.
        let ty = if *y1 >= th { y1 - th } else { *y1 };
        fill(&mut img, *x1, ty, tw, th, *c);
        text(&mut img, x1 + pad, ty + pad, tag, scale, contrast(*c));
    }

    let n = r.detections.len();
    let s = if n == 1 { "" } else { "s" };
    let stats = format!(
        "{} · {n} detection{s} · {}×{} · {:.1} ms",
        r.model, r.width, r.height, r.ms
    );
    let mut out = RgbImage::from_pixel(w, h + 8 * scale + 2 * pad, Rgb([0, 0, 0]));
    image::imageops::replace(&mut out, &img, 0, 0);
    text(&mut out, pad, h + pad, &stats, scale, Rgb([255, 255, 255]));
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
    use halo_proto::Detection;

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
        assert_eq!(default_path(Path::new("a/cat.JPG")), Path::new("a/cat.detect.jpg"));
        assert_eq!(default_path(Path::new("cat.jpeg")), Path::new("cat.detect.jpg"));
        assert_eq!(default_path(Path::new("cat.webp")), Path::new("cat.detect.png"));
        assert_eq!(default_path(Path::new("cat")), Path::new("cat.detect.png"));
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

    #[test]
    fn glyphs_cover_the_stats_line() {
        for ch in "yolov11s · 3 detections · 640×480 · 29.1 ms".chars() {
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
