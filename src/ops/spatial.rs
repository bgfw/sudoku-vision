//! Spatial-domain filters, implemented from scratch on channel planes
//! (`&[f32]`, values 0.0-255.0). Only the filters the sudoku pipeline needs
//! live here: smoothing for preprocessing and the median for cleaning.

use crate::image_buf::FloatImage;
use crate::ops::convolve::{Border, convolve_separable};
use crate::ops::kernels::{box_kernel_1d, gaussian_kernel_1d};

/// Mean (box) filter: each pixel becomes the average of its `size x size`
/// neighbourhood.
pub fn mean_filter(
    plane: &[f32],
    width: usize,
    height: usize,
    size: usize,
    border: Border,
) -> Vec<f32> {
    assert!(
        size >= 3 && size % 2 == 1,
        "mean filter size must be odd and >= 3"
    );
    let kernel = box_kernel_1d(size);
    convolve_separable(plane, width, height, &kernel, &kernel, border)
}

/// Gaussian filter with the given `sigma` (in pixels).
pub fn gaussian_filter(
    plane: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
    border: Border,
) -> Vec<f32> {
    let kernel = gaussian_kernel_1d(sigma);
    convolve_separable(plane, width, height, &kernel, &kernel, border)
}

/// Median filter: each pixel becomes the middle value of its sorted
/// `size x size` neighbourhood. Order statistics ignore outliers, which
/// makes this the tool for salt-and-pepper noise.
pub fn median_filter(
    plane: &[f32],
    width: usize,
    height: usize,
    size: usize,
    border: Border,
) -> Vec<f32> {
    assert!(
        size >= 3 && size % 2 == 1,
        "median filter size must be odd and >= 3"
    );
    let half = (size / 2) as i64;
    let mut window = vec![0.0f32; size * size];

    let mut out = vec![0.0f32; plane.len()];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let mut count = 0;
            for dy in -half..=half {
                for dx in -half..=half {
                    if let (Some(sy), Some(sx)) =
                        (border.index(y + dy, height), border.index(x + dx, width))
                    {
                        window[count] = plane[sy * width + sx];
                        count += 1;
                    }
                }
            }
            // With `Zero` the skipped pixels are absent rather than 0, so the
            // median runs over the pixels that exist. `total_cmp` sorts f32
            // values without panicking on NaN.
            window[..count].sort_unstable_by(f32::total_cmp);
            out[y as usize * width + x as usize] = window[count / 2];
        }
    }
    out
}

// ---- Image-level wrappers ---------------------------------------------------

/// Applies a per-channel plane filter to every channel of an image. The
/// parameters are passed through in order, with the border mode last.
macro_rules! filter_image {
    ($name:ident, $plane_filter:path, $($param_name:ident : $param_ty:ty),*) => {
        #[doc = concat!("Applies [`", stringify!($plane_filter), "`] to every channel of an image.")]
        pub fn $name(
            image: &FloatImage,
            $($param_name: $param_ty,)*
            border: Border,
        ) -> FloatImage {
            let mut out = FloatImage::new(image.width(), image.height(), image.channel_count());
            for channel in 0..image.channel_count() {
                let filtered = $plane_filter(
                    image.plane(channel),
                    image.width() as usize,
                    image.height() as usize,
                    $($param_name,)*
                    border,
                );
                out.plane_mut(channel).copy_from_slice(&filtered);
            }
            out
        }
    };
}

filter_image!(mean_filter_image, mean_filter, size: usize);
filter_image!(gaussian_filter_image, gaussian_filter, sigma: f32);
filter_image!(median_filter_image, median_filter, size: usize);

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, tolerance: f32) {
        assert!(
            (a - b).abs() <= tolerance,
            "{a} differs from {b} by more than {tolerance}"
        );
    }

    #[test]
    fn mean_filter_averages_a_flat_step() {
        // A 1-row image [0, 0, 0, 9, 9, 9]: a 3-wide mean at index 2 reads
        // 0, 0, 9 -> 3, and at index 3 reads 0, 9, 9 -> 6.
        let out = mean_filter(&[0.0, 0.0, 0.0, 9.0, 9.0, 9.0], 6, 1, 3, Border::Replicate);
        assert_close(out[2], 3.0, 1e-5);
        assert_close(out[3], 6.0, 1e-5);
    }

    #[test]
    fn median_filter_takes_the_middle_value() {
        // [0, 0, 0, 90, 90, 90] with a 3-wide median: the step is kept sharp.
        let out = median_filter(
            &[0.0, 0.0, 0.0, 90.0, 90.0, 90.0],
            6,
            1,
            3,
            Border::Replicate,
        );
        assert_close(out[2], 0.0, 1e-5);
        assert_close(out[3], 90.0, 1e-5);
    }

    #[test]
    fn median_filter_removes_a_single_impulse_exactly() {
        let out = median_filter(&[0.0, 0.0, 255.0, 0.0, 0.0], 5, 1, 3, Border::Replicate);
        assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "odd")]
    fn even_median_size_is_rejected() {
        median_filter(&[0.0; 4], 2, 2, 4, Border::Zero);
    }
}
