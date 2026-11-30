//! Image types and conversions.
//!
//! Only decoding, encoding, resizing for the upload limit and conversions
//! between representations live in this file. No restoration algorithm is here.

use std::io::Cursor;

use image::{ImageFormat, ImageReader, Limits, Pixel, RgbImage};
use thiserror::Error;

/// Longest allowed side, in pixels, of the images that are processed.
/// Larger uploads are shrunk to fit before anything else happens.
pub const MAX_SIDE: u32 = 2048;

/// Longest allowed side of a decoded image. It stops a small, crafted file from
/// decoding into gigabytes of pixels.
const MAX_INPUT_SIDE: u32 = 16384;

/// Most memory the decoder may use for one image.
const MAX_DECODE_BYTES: u64 = 512 << 20;

/// Why an uploaded image could not be loaded.
#[derive(Debug, Error)]
pub enum LoadError {
    /// The first bytes of the file are not a PNG or JPEG signature.
    #[error("unsupported image format: only PNG and JPEG are accepted")]
    UnsupportedFormat,
    /// The signature is fine but the file contents are broken.
    #[error("could not decode the image: {0}")]
    Corrupt(#[source] image::ImageError),
    /// The image has more pixels than the decoder is allowed to handle.
    #[error("the image has too many pixels to decode (the limit is {MAX_INPUT_SIDE} per side)")]
    TooLarge,
}

/// Decodes an uploaded PNG or JPEG into an 8-bit RGB image. Images with a side
/// longer than [`MAX_SIDE`] are shrunk to fit.
pub fn decode_upload(bytes: &[u8]) -> Result<RgbImage, LoadError> {
    let format = sniff_format(bytes).ok_or(LoadError::UnsupportedFormat)?;
    // `DynamicImage` is the image crate's "any colour type" image.
    let decoded = decode_with_limits(bytes, format)?;
    Ok(shrink_to_fit(decoded.to_rgb8(), MAX_SIDE))
}

/// Encodes an image as PNG, the format every endpoint returns.
pub fn encode_png(image: &RgbImage) -> Result<Vec<u8>, image::ImageError> {
    let mut out = Cursor::new(Vec::new());
    image.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Looks at the first bytes of a file to tell PNG and JPEG apart. The file
/// extension is ignored: only the content counts.
fn sniff_format(bytes: &[u8]) -> Option<ImageFormat> {
    const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    const JPEG_SIGNATURE: &[u8] = b"\xff\xd8\xff";

    if bytes.starts_with(PNG_SIGNATURE) {
        Some(ImageFormat::Png)
    } else if bytes.starts_with(JPEG_SIGNATURE) {
        Some(ImageFormat::Jpeg)
    } else {
        None
    }
}

/// Decodes the file, refusing images that are absurdly large.
fn decode_with_limits(bytes: &[u8], format: ImageFormat) -> Result<image::DynamicImage, LoadError> {
    // The crate keeps `Limits` non-exhaustive, so it is created with its
    // defaults and the fields we care about are set afterwards.
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_INPUT_SIDE);
    limits.max_image_height = Some(MAX_INPUT_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(limits);
    reader.decode().map_err(|err| match err {
        image::ImageError::Limits(_) => LoadError::TooLarge,
        other => LoadError::Corrupt(other),
    })
}

/// Downscales a stage image for display: shrinks it until its longest side
/// is at most `max_side`, leaving images that already fit unchanged.
pub fn downscale(image: RgbImage, max_side: u32) -> RgbImage {
    shrink_to_fit(image, max_side)
}

/// Shrinks `image` until its longest side is at most `max_side`. An image that
/// already fits is returned unchanged.
fn shrink_to_fit(image: RgbImage, max_side: u32) -> RgbImage {
    let (width, height) = image.dimensions();
    let longest = width.max(height);
    if longest <= max_side {
        return image;
    }
    // Both sides are scaled by the same ratio, so the aspect ratio is kept.
    // The math is done on u64 so that width * max_side cannot overflow.
    let (width, height, longest, max_side) = (
        u64::from(width),
        u64::from(height),
        u64::from(longest),
        u64::from(max_side),
    );
    let new_width = (width * max_side / longest).max(1) as u32;
    let new_height = (height * max_side / longest).max(1) as u32;
    box_shrink(&image, new_width, new_height)
}

/// Downscales with box filtering: each output pixel is the mean of the block
/// of input pixels that it covers.
fn box_shrink(image: &RgbImage, new_width: u32, new_height: u32) -> RgbImage {
    let (width, height) = image.dimensions();
    let (width, height, new_width, new_height) = (
        u64::from(width),
        u64::from(height),
        u64::from(new_width),
        u64::from(new_height),
    );

    RgbImage::from_fn(new_width as u32, new_height as u32, |x, y| {
        // Block of input pixels covered by the output pixel (x, y).
        let (x, y) = (u64::from(x), u64::from(y));
        let x0 = x * width / new_width;
        let x1 = ((x + 1) * width / new_width).max(x0 + 1);
        let y0 = y * height / new_height;
        let y1 = ((y + 1) * height / new_height).max(y0 + 1);

        let mut sum = [0u64; 3];
        for input_y in y0..y1 {
            for input_x in x0..x1 {
                for (channel, &value) in image
                    .get_pixel(input_x as u32, input_y as u32)
                    .channels()
                    .iter()
                    .enumerate()
                {
                    sum[channel] += u64::from(value);
                }
            }
        }
        let count = (x1 - x0) * (y1 - y0);
        image::Rgb(sum.map(|total| (total / count) as u8))
    })
}

/// A floating-point image: one plane of `f32` values per channel, stored
/// row-major and concatenated. Values use the same 0.0-255.0 scale as 8-bit
/// pixels, so results can be compared against the input without rescaling.
///
/// All restoration algorithms work on this type; the 8-bit [`RgbImage`] is
/// only the container for decoding, encoding and display.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatImage {
    width: u32,
    height: u32,
    channel_count: usize,
    /// Channel planes concatenated: plane `c` starts at
    /// `c * (width * height)`, and within a plane row `y` starts at `y * width`.
    data: Vec<f32>,
}

impl FloatImage {
    /// A black (all zero) image of the given size and channel count.
    pub fn new(width: u32, height: u32, channel_count: usize) -> Self {
        let len = width as usize * height as usize * channel_count;
        Self {
            width,
            height,
            channel_count,
            data: vec![0.0; len],
        }
    }

    /// Builds a 1-channel float image from a gray vector.
    pub fn from_gray(values: Vec<f32>, width: u32, height: u32) -> Self {
        assert_eq!(
            values.len(),
            (width * height) as usize,
            "gray size mismatch"
        );
        let mut image = Self::new(width, height, 1);
        image.plane_mut(0).copy_from_slice(&values);
        image
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of channels: 1 for grayscale, 3 for RGB.
    pub fn channel_count(&self) -> usize {
        self.channel_count
    }

    /// Number of values in one channel plane.
    fn plane_len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The values of one channel plane, for per-channel processing.
    pub fn plane(&self, channel: usize) -> &[f32] {
        assert!(channel < self.channel_count, "channel out of range");
        let len = self.plane_len();
        &self.data[channel * len..][..len]
    }

    /// Mutable view of one channel plane.
    pub fn plane_mut(&mut self, channel: usize) -> &mut [f32] {
        assert!(channel < self.channel_count, "channel out of range");
        let len = self.plane_len();
        &mut self.data[channel * len..][..len]
    }

    /// The value of the pixel at (`x`, `y`) in `channel`.
    pub fn get(&self, x: u32, y: u32, channel: usize) -> f32 {
        self.plane(channel)[y as usize * self.width as usize + x as usize]
    }

    /// Overwrites the pixel at (`x`, `y`) in `channel`.
    pub fn set(&mut self, x: u32, y: u32, channel: usize, value: f32) {
        let plane_len = self.plane_len();
        self.data[channel * plane_len + y as usize * self.width as usize + x as usize] = value;
    }

    /// Converts an 8-bit RGB image into a 3-channel float image. The values
    /// only change representation, not scale.
    pub fn from_rgb8(image: &RgbImage) -> Self {
        let (width, height) = image.dimensions();
        let mut out = Self::new(width, height, 3);
        let plane_len = out.plane_len();
        for (index, pixel) in image.pixels().enumerate() {
            let channels = pixel.channels();
            out.data[index] = channels[0] as f32;
            out.data[plane_len + index] = channels[1] as f32;
            out.data[2 * plane_len + index] = channels[2] as f32;
        }
        out
    }

    /// Rounds and clamps every value back into the 0-255 range. A grayscale
    /// image is written to all three RGB channels.
    pub fn to_rgb8(&self) -> RgbImage {
        let round = |value: f32| value.round().clamp(0.0, 255.0) as u8;
        RgbImage::from_fn(self.width, self.height, |x, y| match self.channel_count {
            1 => {
                let value = round(self.get(x, y, 0));
                image::Rgb([value, value, value])
            }
            3 => image::Rgb([
                round(self.get(x, y, 0)),
                round(self.get(x, y, 1)),
                round(self.get(x, y, 2)),
            ]),
            other => panic!("cannot convert {other} channels to RGB"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4 x 2 image whose pixels count 0, 1, 2, ... from left to right.
    fn counting_image() -> RgbImage {
        RgbImage::from_fn(4, 2, |x, y| image::Rgb([(y * 4 + x) as u8; 3]))
    }

    #[test]
    fn sniff_format_recognises_png_and_jpeg_only() {
        assert_eq!(
            sniff_format(b"\x89PNG\r\n\x1a\nrest"),
            Some(ImageFormat::Png)
        );
        assert_eq!(
            sniff_format(b"\xff\xd8\xff\xe0rest"),
            Some(ImageFormat::Jpeg)
        );
        assert_eq!(sniff_format(b"GIF89a...."), None);
        assert_eq!(sniff_format(b""), None);
    }

    #[test]
    fn box_shrink_averages_each_block() {
        // 4 x 2 -> 2 x 1: each output pixel is the mean of a 2 x 2 block.
        let shrunk = box_shrink(&counting_image(), 2, 1);
        assert_eq!(shrunk.dimensions(), (2, 1));
        assert_eq!(shrunk.get_pixel(0, 0).channels(), &[2, 2, 2]); // mean of 0, 1, 4, 5
        assert_eq!(shrunk.get_pixel(1, 0).channels(), &[4, 4, 4]); // mean of 2, 3, 6, 7
    }

    #[test]
    fn box_shrink_rounds_towards_zero() {
        // mean of 1, 1, 1, 3 is 1.5, which becomes 1.
        let image = RgbImage::from_fn(2, 2, |x, y| {
            if x == 1 && y == 1 {
                image::Rgb([3, 3, 3])
            } else {
                image::Rgb([1, 1, 1])
            }
        });
        assert_eq!(
            box_shrink(&image, 1, 1).get_pixel(0, 0).channels(),
            &[1, 1, 1]
        );
    }

    #[test]
    fn shrink_to_fit_leaves_small_images_alone() {
        let image = RgbImage::from_fn(100, 50, |_, _| image::Rgb([7, 8, 9]));
        assert_eq!(shrink_to_fit(image, MAX_SIDE).dimensions(), (100, 50));
    }

    #[test]
    fn shrink_to_fit_keeps_the_aspect_ratio() {
        // 3000 x 100 -> the width becomes 2048, so the height becomes 100 * 2048 / 3000 = 68.
        let image = RgbImage::from_fn(3000, 100, |_, _| image::Rgb([200, 100, 50]));
        assert_eq!(shrink_to_fit(image, MAX_SIDE).dimensions(), (2048, 68));
    }

    #[test]
    fn encode_then_decode_round_trips() {
        let image = counting_image();
        let png = encode_png(&image).unwrap();
        let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png).unwrap();
        assert_eq!(decoded.to_rgb8(), image);
    }

    #[test]
    fn float_image_round_trips_through_8_bit() {
        let original = counting_image();
        let float = FloatImage::from_rgb8(&original);
        assert_eq!(float.width(), 4);
        assert_eq!(float.height(), 2);
        assert_eq!(float.channel_count(), 3);
        assert_eq!(float.to_rgb8(), original);
        assert_eq!(float.get(2, 1, 0), 6.0);
    }

    #[test]
    fn float_image_planes_are_independent() {
        let mut image = FloatImage::new(3, 2, 3);
        image.set(1, 1, 0, 10.0);
        image.set(1, 1, 2, 30.0);
        assert_eq!(image.get(1, 1, 0), 10.0);
        assert_eq!(image.get(1, 1, 1), 0.0);
        assert_eq!(image.get(1, 1, 2), 30.0);
        assert_eq!(image.plane(0).len(), 6);
    }

    #[test]
    fn to_rgb8_rounds_and_clamps() {
        let mut image = FloatImage::new(2, 1, 3);
        image.set(0, 0, 0, 100.4); // rounds down
        image.set(0, 0, 1, 100.6); // rounds up
        image.set(0, 0, 2, 300.0); // clamps to 255
        image.set(1, 0, 0, -5.0); // clamps to 0
        let pixels = image.to_rgb8();
        assert_eq!(pixels.get_pixel(0, 0).channels(), &[100, 101, 255]);
        assert_eq!(pixels.get_pixel(1, 0).channels(), &[0, 0, 0]);
    }

    #[test]
    fn grayscale_float_image_becomes_three_equal_channels() {
        let mut image = FloatImage::new(2, 2, 1);
        image.set(0, 0, 0, 40.0);
        image.set(1, 1, 0, 200.0);
        let pixels = image.to_rgb8();
        assert_eq!(pixels.get_pixel(0, 0).channels(), &[40, 40, 40]);
        assert_eq!(pixels.get_pixel(1, 1).channels(), &[200, 200, 200]);
        assert_eq!(pixels.get_pixel(1, 0).channels(), &[0, 0, 0]);
    }
}
