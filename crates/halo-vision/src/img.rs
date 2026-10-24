use std::borrow::Cow;

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use halo_hailo::Frame;
use image::RgbImage;

use crate::VisionError;
use crate::resize::resize;

/// Decode JPEG, PNG or WebP bytes to RGB8.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, VisionError> {
    image::load_from_memory(bytes)
        .map(|i| i.to_rgb8())
        .map_err(|e| VisionError::Image(e.to_string()))
}

/// Raw base64 or a `data:<mime>;base64,<payload>` URI to bytes. Whitespace is
/// ignored; padding is optional.
pub fn decode_base64(s: &str) -> Result<Vec<u8>, VisionError> {
    let s = s.trim();
    let payload = match s.strip_prefix("data:") {
        Some(rest) => rest
            .split_once(',')
            .map(|(_, p)| p)
            .ok_or_else(|| VisionError::Base64("data URI without ','".into()))?,
        None => s,
    };
    // Most clients send one unbroken line; copy only to strip line breaks.
    let clean: Cow<str> = if payload.bytes().any(|b| b.is_ascii_whitespace() || !b.is_ascii()) {
        payload
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .into()
    } else {
        payload.into()
    };
    let clean = clean.as_bytes();
    STANDARD
        .decode(clean)
        .or_else(|_| STANDARD_NO_PAD.decode(clean))
        .map_err(|e| VisionError::Base64(e.to_string()))
}

pub fn decode_base64_image(s: &str) -> Result<RgbImage, VisionError> {
    decode_image(&decode_base64(s)?)
}

/// How a letterboxed image maps back to the original.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub src_w: u32,
    pub src_h: u32,
}

impl Letterbox {
    /// Net-input pixel → original pixel, clamped to the image.
    pub fn to_src(&self, x: f32, y: f32) -> (f32, f32) {
        (
            ((x - self.pad_x) / self.scale).clamp(0.0, self.src_w as f32),
            ((y - self.pad_y) / self.scale).clamp(0.0, self.src_h as f32),
        )
    }

    /// `[x1,y1,x2,y2]` in net-input pixels → original pixels.
    pub fn box_to_src(&self, b: [f32; 4]) -> [f32; 4] {
        let (x1, y1) = self.to_src(b[0], b[1]);
        let (x2, y2) = self.to_src(b[2], b[3]);
        [x1, y1, x2, y2]
    }
}

/// Resize keeping the aspect ratio and pad to `w`×`h` with gray (114), the
/// image centered.
pub fn letterbox(img: &RgbImage, w: u32, h: u32) -> (RgbImage, Letterbox) {
    let (sw, sh) = img.dimensions();
    let scale = (w as f32 / sw as f32).min(h as f32 / sh as f32);
    let nw = ((sw as f32 * scale).round() as u32).clamp(1, w);
    let nh = ((sh as f32 * scale).round() as u32).clamp(1, h);
    // A frame that already fits one side (640×360 into 640×640) is only
    // padded.
    let resized = if (nw, nh) == (sw, sh) {
        Cow::Borrowed(img)
    } else {
        Cow::Owned(resize(img, nw, nh))
    };
    let (pad_x, pad_y) = ((w - nw) / 2, (h - nh) / 2);
    let mut canvas = vec![114u8; (w * h * 3) as usize];
    let (row, stride, offset) = (nw as usize * 3, w as usize * 3, pad_x as usize * 3);
    for (dst, src) in canvas[pad_y as usize * stride..]
        .chunks_exact_mut(stride)
        .zip(resized.as_raw().chunks_exact(row))
    {
        dst[offset..offset + row].copy_from_slice(src);
    }
    let canvas = RgbImage::from_raw(w, h, canvas).expect("sized above");
    (
        canvas,
        Letterbox {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            src_w: sw,
            src_h: sh,
        },
    )
}

/// The centered region with the `w`:`h` aspect ratio covering `frac` of the
/// image along its limiting side. ImageNet evaluation (short side to 256,
/// central 224) is `frac = 0.875`.
pub fn center_crop(img: &RgbImage, w: u32, h: u32, frac: f32) -> RgbImage {
    let (sw, sh) = img.dimensions();
    let aspect = w as f32 / h as f32;
    let cw = ((sw as f32).min(sh as f32 * aspect) * frac)
        .round()
        .clamp(1.0, sw as f32) as u32;
    let ch = ((cw as f32 / aspect).round() as u32).clamp(1, sh);
    image::imageops::crop_imm(img, (sw - cw) / 2, (sh - ch) / 2, cw, ch).to_image()
}

/// Stretch to exactly `w`×`h` (classifiers, face crops).
pub fn resize_exact(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    resize(img, w, h)
}

/// A VLM frame as Hailo's own VLM example makes it: scaled to cover
/// `w`×`h`, then the center cut out, so nothing is stretched.
pub fn vlm_frame(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    resize(&center_crop(img, w, h, 1.0), w, h)
}

pub fn to_frame(img: RgbImage) -> Frame {
    let (width, height) = img.dimensions();
    Frame {
        width,
        height,
        rgb: img.into_raw(),
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    #[test]
    fn base64_and_data_uri() {
        let mut png = Vec::new();
        RgbImage::from_pixel(3, 2, Rgb([1, 2, 3]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let b64 = STANDARD.encode(&png);
        assert_eq!(decode_base64_image(&b64).unwrap().dimensions(), (3, 2));
        let uri = format!("data:image/png;base64,{b64}");
        assert_eq!(decode_base64_image(&uri).unwrap().get_pixel(0, 0), &Rgb([1, 2, 3]));
        assert!(decode_base64("data:image/png;base64").is_err());
        assert!(decode_image(b"not an image").is_err());
    }

    #[test]
    fn center_crop_keeps_the_middle() {
        let img = RgbImage::from_fn(200, 100, |x, _| Rgb([x as u8, 0, 0]));
        let c = center_crop(&img, 224, 224, 0.875);
        assert_eq!(c.dimensions(), (88, 88));
        assert_eq!(c.get_pixel(0, 0), &Rgb([56, 0, 0]));
        assert_eq!(center_crop(&img, 2, 1, 1.0).dimensions(), (200, 100));
    }

    #[test]
    fn vlm_frames_are_cropped_not_stretched() {
        // Left half red, right half blue: a centered 16:9 cut of a 4:3
        // image keeps both halves and the boundary in the middle.
        let img = RgbImage::from_fn(
            400,
            300,
            |x, _| if x < 200 { Rgb([255, 0, 0]) } else { Rgb([0, 0, 255]) },
        );
        let f = vlm_frame(&img, 512, 288);
        assert_eq!(f.dimensions(), (512, 288));
        assert_eq!(f.get_pixel(10, 144), &Rgb([255, 0, 0]));
        assert_eq!(f.get_pixel(500, 144), &Rgb([0, 0, 255]));
        let portrait = RgbImage::new(300, 400);
        assert_eq!(vlm_frame(&portrait, 512, 288).dimensions(), (512, 288));
    }

    #[test]
    fn letterbox_maps_back() {
        let img = RgbImage::new(200, 100);
        let (out, lb) = letterbox(&img, 64, 64);
        assert_eq!(out.dimensions(), (64, 64));
        assert_eq!((lb.pad_x, lb.pad_y), (0.0, 16.0));
        assert_eq!(lb.box_to_src([0.0, 16.0, 64.0, 48.0]), [0.0, 0.0, 200.0, 100.0]);
        assert_eq!(lb.to_src(-5.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn letterbox_of_a_fitting_frame_only_pads() {
        let img = RgbImage::from_fn(64, 36, |x, y| Rgb([x as u8, y as u8, 7]));
        let (out, lb) = letterbox(&img, 64, 64);
        assert_eq!((lb.scale, lb.pad_x, lb.pad_y), (1.0, 0.0, 14.0));
        assert_eq!(out.get_pixel(0, 13), &Rgb([114; 3]));
        assert_eq!(out.get_pixel(5, 14 + 3), &Rgb([5, 3, 7]));
        assert_eq!(out.get_pixel(63, 50), &Rgb([114; 3]));
    }

    #[test]
    fn base64_with_line_breaks() {
        let b64 = STANDARD.encode([1u8, 2, 3, 4, 5, 6, 7]);
        let wrapped = format!("{}\r\n{}\n", &b64[..4], &b64[4..]);
        assert_eq!(decode_base64(&wrapped).unwrap(), [1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(decode_base64(b64.trim_end_matches('=')).unwrap(), [1, 2, 3, 4, 5, 6, 7]);
    }
}
