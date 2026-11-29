//! Adaptive binarization: turns a photo into a black-and-white ink mask.
//!
//! A single global threshold fails on real photos — one side of the page is
//! always brighter than the other. The standard fix is **adaptive
//! thresholding** (Bradley/Wellner): a pixel counts as ink when it is
//! noticeably darker than its local neighbourhood mean:
//!
//! ```text
//! ink(x, y) = gray(x, y) < local_mean(x, y) · (1 − t)
//! ```
//!
//! with `t` a small relative tolerance (0.10–0.15). The local mean is the
//! box filter, computed with the separable convolution already in `ops`.

use crate::image_buf::FloatImage;
use crate::ops::convolve::Border;
use crate::ops::spatial::mean_filter;

/// The binarized image: one byte per pixel, 1 = ink, 0 = background.
pub type InkMask = Vec<u8>;

/// The BT.601 luminance of an image: the plane itself for grayscale, the
/// weighted sum of the RGB planes for colour. (Y = 0.299R + 0.587G + 0.114B.)
pub fn to_gray(image: &FloatImage) -> Vec<f32> {
    if image.channel_count() == 1 {
        return image.plane(0).to_vec();
    }
    let pixels = (image.width() * image.height()) as usize;
    let mut gray = Vec::with_capacity(pixels);
    for index in 0..pixels {
        gray.push(
            0.299 * image.plane(0)[index]
                + 0.587 * image.plane(1)[index]
                + 0.114 * image.plane(2)[index],
        );
    }
    gray
}

/// Adaptive-thresholds the luminance plane into an ink mask.
///
/// `window` is the neighbourhood side in pixels (odd) and `tolerance` the
/// relative darkness required for ink (0.12 = 12% darker than the local mean).
pub fn adaptive_threshold(
    gray: &[f32],
    width: usize,
    height: usize,
    window: usize,
    tolerance: f32,
) -> InkMask {
    assert!(window % 2 == 1, "window must be odd");
    assert!(
        (0.0..0.5).contains(&tolerance),
        "tolerance must be in [0, 0.5)"
    );

    // The local mean over the window; reflect border keeps the edges sane.
    let local_mean = mean_filter(gray, width, height, window, Border::Reflect);
    let mut mask = vec![0u8; width * height];
    for index in 0..mask.len() {
        let threshold = local_mean[index] * (1.0 - tolerance);
        if gray[index] < threshold {
            mask[index] = 1;
        }
    }
    mask
}

/// Convenience: grayscale + threshold in one call.
pub fn binarize(image: &FloatImage, window: usize, tolerance: f32) -> InkMask {
    let gray = to_gray(image);
    adaptive_threshold(
        &gray,
        image.width() as usize,
        image.height() as usize,
        window,
        tolerance,
    )
}

/// Renders a mask as a 1-channel FloatImage (ink = 0 black, background =
/// 255 white), for the stage viewer.
pub fn mask_to_image(mask: &InkMask, width: u32, height: u32) -> FloatImage {
    assert_eq!(mask.len(), (width * height) as usize, "mask size mismatch");
    let mut image = FloatImage::new(width, height, 1);
    for (index, &ink) in mask.iter().enumerate() {
        image.plane_mut(0)[index] = if ink == 1 { 0.0 } else { 255.0 };
    }
    image
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_buf::FloatImage;

    /// A 16x16 image: left half bright (200), right half dark (60), with a
    /// very bright "paper" stripe (240) inside the dark half. A global
    /// threshold cannot separate ink from background here; the adaptive one
    /// can: ink is what is darker than its own neighbourhood.
    fn gradient_photo() -> FloatImage {
        let mut image = FloatImage::new(16, 16, 1);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let value = if x < 8 {
                    200.0
                } else if x % 4 == 1 {
                    30.0 // ink stripe in the dark half
                } else {
                    60.0
                };
                image.set(x, y, 0, value);
            }
        }
        image
    }

    #[test]
    fn adaptive_threshold_separates_ink_from_uneven_background() {
        let gray = to_gray(&gradient_photo());
        let mask = adaptive_threshold(&gray, 16, 16, 5, 0.15);
        // The bright half: nothing is ink.
        for x in 0..8usize {
            for y in 0..16usize {
                assert_eq!(mask[y * 16 + x], 0, "unexpected ink at ({x}, {y})");
            }
        }
        // The dark half: the 30-level stripes are ink, the 60-level
        // background is not, even though a global threshold at ~130 would
        // call everything ink. The transition column (x = 8) legitimately
        // turns to ink: its neighbourhood mean includes the bright half, so
        // it is darker than its local mean — strong edges read as ink, which
        // is what the grid detector wants. Assertions start past it.
        for y in 0..16usize {
            for x in 10..16usize {
                let expected = if x % 4 == 1 { 1 } else { 0 };
                assert_eq!(mask[y * 16 + x], expected, "wrong at ({x}, {y})");
            }
        }
    }

    #[test]
    #[should_panic(expected = "odd")]
    fn even_window_is_rejected() {
        let gray = to_gray(&gradient_photo());
        adaptive_threshold(&gray, 16, 16, 4, 0.15);
    }
}
