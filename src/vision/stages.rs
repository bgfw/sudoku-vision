//! Stage images for the UI's stage strip: one picture per pipeline stage, so
//! the processing can be inspected step by step and explained in a demo.
//!
//! All drawing here is hand-written (filled rectangles on the float image).

use crate::image_buf::FloatImage;
use crate::vision::binarize::InkMask;

/// Amber: what the detector found.
pub const AMBER: (f32, f32, f32) = (255.0, 180.0, 0.0);
/// Green: a reading the sudoku rules agree with.
pub const GREEN: (f32, f32, f32) = (40.0, 170.0, 70.0);
/// Dark grey: ink.
pub const INK: (f32, f32, f32) = (70.0, 70.0, 70.0);

/// Fills a rectangle on an RGB image, clipped to the image bounds.
pub fn fill_rect(
    image: &mut FloatImage,
    x0: i64,
    y0: i64,
    width: i64,
    height: i64,
    colour: (f32, f32, f32),
) {
    assert_eq!(image.channel_count(), 3, "stage images are RGB");
    let (image_width, image_height) = (image.width() as i64, image.height() as i64);
    for y in y0.max(0)..(y0 + height).min(image_height) {
        for x in x0.max(0)..(x0 + width).min(image_width) {
            image.set(x as u32, y as u32, 0, colour.0);
            image.set(x as u32, y as u32, 1, colour.1);
            image.set(x as u32, y as u32, 2, colour.2);
        }
    }
}

/// Draws a rectangular frame `thickness` pixels wide.
pub fn frame_rect(
    image: &mut FloatImage,
    x0: i64,
    y0: i64,
    width: i64,
    height: i64,
    thickness: i64,
    colour: (f32, f32, f32),
) {
    fill_rect(image, x0, y0, width, thickness, colour);
    fill_rect(image, x0, y0 + height - thickness, width, thickness, colour);
    fill_rect(image, x0, y0, thickness, height, colour);
    fill_rect(image, x0 + width - thickness, y0, thickness, height, colour);
}

/// Copies an image as RGB: a grayscale image is replicated into the three
/// channels, an RGB one is cloned unchanged.
pub fn as_rgb(image: &FloatImage) -> FloatImage {
    match image.channel_count() {
        1 => {
            let mut out = FloatImage::new(image.width(), image.height(), 3);
            out.plane_mut(1).copy_from_slice(image.plane(0));
            out.plane_mut(2).copy_from_slice(image.plane(0));
            out.plane_mut(0).copy_from_slice(image.plane(0));
            out
        }
        _ => image.clone(),
    }
}

/// The Binary stage: the ink mask as a picture (ink black, paper white).
pub fn binary_stage(mask: &InkMask, width: u32, height: u32) -> FloatImage {
    crate::vision::binarize::mask_to_image(mask, width, height)
}

/// The Lines stage: the warped grid in grey with the detected line rows and
/// columns painted amber, so one can see which grid lines were found.
pub fn lines_stage(warped: &FloatImage, rows: &[usize], columns: &[usize]) -> FloatImage {
    let mut image = as_rgb(warped);
    let size = warped.width() as i64;
    for &row in rows {
        fill_rect(&mut image, 0, row as i64 - 1, size, 3, AMBER);
    }
    for &column in columns {
        fill_rect(&mut image, column as i64 - 1, 0, 3, size, AMBER);
    }
    image
}

/// The Cells stage: the warped grid with every cell that was read as a digit
/// framed — green when the reading was confident, amber when it was not.
pub fn cells_stage(
    warped: &FloatImage,
    recognized: &[u8; 81],
    confidences: &[f32; 81],
) -> FloatImage {
    let mut image = as_rgb(warped);
    let cell = warped.width() / 9;
    for index in 0..81 {
        if recognized[index] == 0 {
            continue;
        }
        let colour = if confidences[index] >= 0.6 {
            GREEN
        } else {
            AMBER
        };
        let x0 = (index % 9) as i64 * cell as i64;
        let y0 = (index / 9) as i64 * cell as i64;
        frame_rect(&mut image, x0, y0, cell as i64, cell as i64, 3, colour);
    }
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_rect_is_clipped_to_the_image() {
        let mut image = FloatImage::new(4, 4, 3);
        fill_rect(&mut image, -3, 2, 4, 10, AMBER);
        // Only (0..1, 2..4) is inside the image.
        assert_eq!(image.get(0, 2, 0), 255.0);
        assert_eq!(image.get(0, 3, 1), 180.0);
        assert_eq!(image.get(1, 3, 0), 0.0);
        assert_eq!(image.get(0, 1, 0), 0.0);
    }

    #[test]
    fn frame_rect_draws_only_the_border() {
        let mut image = FloatImage::new(6, 6, 3);
        frame_rect(&mut image, 1, 1, 4, 4, 1, GREEN);
        assert_eq!(image.get(1, 1, 1), 170.0);
        assert_eq!(image.get(4, 4, 1), 170.0);
        assert_eq!(
            image.get(2, 2, 1),
            0.0,
            "the frame interior must stay clear"
        );
    }

    #[test]
    fn as_rgb_replicates_gray_and_clones_rgb() {
        let mut gray = FloatImage::new(2, 1, 1);
        gray.set(0, 0, 0, 90.0);
        let rgb = as_rgb(&gray);
        assert_eq!(rgb.channel_count(), 3);
        assert_eq!(
            (rgb.get(0, 0, 0), rgb.get(0, 0, 1), rgb.get(0, 0, 2)),
            (90.0, 90.0, 90.0)
        );
        assert_eq!(as_rgb(&rgb).plane(1), rgb.plane(1));
    }
}
