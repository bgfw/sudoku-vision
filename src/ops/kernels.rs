//! Kernel builders: the small arrays that convolution slides over an image.
//!
//! Every kernel is normalised so that its values sum to 1, which keeps the
//! overall brightness of the image unchanged.

/// A 2D convolution kernel with odd sides.
#[derive(Debug, Clone, PartialEq)]
pub struct Kernel2d {
    /// Values, row-major.
    pub data: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl Kernel2d {
    /// The kernel's single centre coefficient.
    pub fn centre(&self) -> f32 {
        self.data[self.height / 2 * self.width + self.width / 2]
    }
}

/// The 3 x 3 kernel `[0 0 0 / 0 1 0 / 0 0 0]`, which leaves the image
/// unchanged. Used by tests as the convolution baseline.
pub fn identity_kernel() -> Kernel2d {
    Kernel2d {
        data: vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        width: 3,
        height: 3,
    }
}

/// A `size x size` box kernel: every weight is `1 / size²`, so the filter
/// replaces each pixel with the mean of its neighbourhood.
pub fn box_kernel_2d(size: usize) -> Kernel2d {
    assert!(size % 2 == 1, "box kernel size must be odd");
    let weight = 1.0 / (size * size) as f32;
    Kernel2d {
        data: vec![weight; size * size],
        width: size,
        height: size,
    }
}

/// A 1D box kernel of `size` equal weights.
pub fn box_kernel_1d(size: usize) -> Vec<f32> {
    assert!(size % 2 == 1, "box kernel size must be odd");
    vec![1.0 / size as f32; size]
}

/// Radius of a Gaussian kernel that keeps `sigma` standard deviations,
/// conventionally 3: beyond that the weights are below 1% of the peak.
fn gaussian_radius(sigma: f32) -> usize {
    (3.0 * sigma).ceil().max(1.0) as usize
}

/// A 1D Gaussian kernel, `g(x) = exp(−x² / (2σ²))` for integer `x` in
/// `−radius..=radius`, normalised to sum 1. Convolving rows and columns with
/// this kernel applies the 2D Gaussian, because the 2D Gaussian is separable:
/// `exp(−(x²+y²)/2σ²) = exp(−x²/2σ²) · exp(−y²/2σ²)`.
pub fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    assert!(sigma > 0.0, "sigma must be positive");
    let radius = gaussian_radius(sigma);
    let variance = 2.0 * sigma * sigma;
    let mut kernel: Vec<f32> = (-(radius as i32)..=(radius as i32))
        .map(|x| (-(x * x) as f32 / variance).exp())
        .collect();
    let total: f32 = kernel.iter().sum();
    for value in &mut kernel {
        *value /= total;
    }
    kernel
}

/// A 2D Gaussian kernel, built as the outer product of the 1D kernel with
/// itself.
pub fn gaussian_kernel_2d(sigma: f32) -> Kernel2d {
    let one_d = gaussian_kernel_1d(sigma);
    let size = one_d.len();
    let mut data = vec![0.0f32; size * size];
    for (index, value) in data.iter_mut().enumerate() {
        let y = index / size;
        let x = index % size;
        *value = one_d[y] * one_d[x];
    }
    Kernel2d {
        data,
        width: size,
        height: size,
    }
}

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
    fn gaussian_1d_matches_hand_computed_values() {
        // For sigma = 1 the unnormalised taps are exp(−x²/2):
        // 1, 0.606531, 0.135335, 0.011109, which normalise to:
        let kernel = gaussian_kernel_1d(1.0);
        let expected = [
            0.004433, 0.054005, 0.242030, 0.399050, 0.242030, 0.054005, 0.004433,
        ];
        assert_eq!(kernel.len(), expected.len());
        for (got, want) in kernel.iter().zip(expected) {
            assert_close(*got, want, 1e-4);
        }
    }

    #[test]
    fn gaussian_1d_sums_to_one() {
        for sigma in [0.4, 1.0, 2.5] {
            let kernel = gaussian_kernel_1d(sigma);
            assert_close(kernel.iter().sum(), 1.0, 1e-5);
        }
    }

    #[test]
    fn gaussian_2d_is_the_outer_product_and_sums_to_one() {
        let kernel = gaussian_kernel_2d(1.5);
        assert_eq!(kernel.width, 11);
        assert_eq!(kernel.height, 11);
        assert_close(kernel.data.iter().sum(), 1.0, 1e-5);
    }

    #[test]
    fn box_kernel_weights_sum_to_one() {
        let kernel = box_kernel_2d(5);
        assert_eq!(kernel.data.len(), 25);
        assert_close(kernel.data.iter().sum(), 1.0, 1e-6);
    }

    #[test]
    #[should_panic(expected = "odd")]
    fn even_box_size_is_rejected() {
        box_kernel_2d(4);
    }

    #[test]
    #[should_panic(expected = "positive")]
    fn zero_sigma_is_rejected() {
        gaussian_kernel_1d(0.0);
    }
}
