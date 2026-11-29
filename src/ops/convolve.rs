//! Generic 2D convolution.
//!
//! Discrete convolution of an image `f` with a kernel `g` is
//!
//! ```text
//! out(x, y) = Σ_i Σ_j f(i, j) · g(x − i, y − j)
//! ```
//!
//! Summing over the kernel instead (substituting `i = x + kx`), this is the
//! same as sliding the kernel **rotated by 180°** over the image:
//!
//! ```text
//! out(x, y) = Σ_ky Σ_kx f(y + ky − cy, x + kx − cx) · g(−ky, −kx)
//! ```
//!
//! where (`cx`, `cy`) is the kernel centre. The rotation matters only for
//! asymmetric kernels such as the motion-blur PSF; Gaussian and box kernels
//! are symmetric and the flip changes nothing.

use crate::image_buf::FloatImage;

/// How the convolution produces pixels outside the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Border {
    /// Outside pixels count as 0. Darkens the edges; the cheapest mode, and
    /// the right one for the frequency-domain work, where images are padded
    /// with zeros anyway.
    Zero,
    /// Outside pixels repeat the nearest edge pixel.
    Replicate,
    /// Outside pixels mirror the image, without repeating the edge pixel:
    /// `... 3 2 | 0 1 2 3 | 2 1 ...`.
    Reflect,
    /// Outside pixels wrap around to the other side, as if the image were
    /// tiled. This matches how the FFT "sees" the image, so the lab-mode
    /// blurs use it to make spatial and frequency-domain results comparable.
    Wrap,
}

impl Border {
    /// Maps a possibly out-of-range coordinate to a real index, or `None`
    /// for [`Border::Zero`]. Crate-visible because the order-statistic
    /// filters in `spatial.rs` collect neighbourhoods through it too.
    pub(crate) fn index(self, coordinate: i64, len: usize) -> Option<usize> {
        let len = len as i64;
        if coordinate >= 0 && coordinate < len {
            return Some(coordinate as usize);
        }
        match self {
            Border::Zero => None,
            Border::Replicate => Some(coordinate.clamp(0, len - 1) as usize),
            Border::Reflect => {
                if len == 1 {
                    return Some(0);
                }
                // The mirrored sequence `... 3 2 1 0 | 0 1 2 3 | 3 2 1 0 ...`
                // repeats with period 2·len − 2. Folding the coordinate into
                // that period and reflecting the second half gives the index.
                let period = 2 * len - 2;
                let folded = coordinate.rem_euclid(period);
                let folded = if folded >= len {
                    period - folded
                } else {
                    folded
                };
                Some(folded as usize)
            }
            Border::Wrap => Some(coordinate.rem_euclid(len) as usize),
        }
    }
}

/// Convolves one channel plane with a 2D kernel given row-major, with odd
/// sides. Returns a new plane of the same size.
pub fn convolve(
    plane: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    kernel_width: usize,
    kernel_height: usize,
    border: Border,
) -> Vec<f32> {
    assert!(
        kernel_width % 2 == 1 && kernel_height % 2 == 1,
        "kernel sides must be odd, got {kernel_width} x {kernel_height}"
    );
    assert_eq!(plane.len(), width * height, "plane size does not match");
    let centre_x = (kernel_width / 2) as i64;
    let centre_y = (kernel_height / 2) as i64;

    // Rotate the kernel by 180° (see the module comment).
    let mut flipped = vec![0.0f32; kernel.len()];
    for ky in 0..kernel_height {
        for kx in 0..kernel_width {
            flipped[ky * kernel_width + kx] =
                kernel[(kernel_height - 1 - ky) * kernel_width + (kernel_width - 1 - kx)];
        }
    }

    let mut out = vec![0.0f32; plane.len()];
    for y in 0..height as i64 {
        // Row indices only depend on the kernel row, so they are resolved once
        // per image row instead of once per tap.
        let row_indices: Vec<Option<usize>> = (0..kernel_height as i64)
            .map(|ky| border.index(y + ky - centre_y, height))
            .collect();

        for x in 0..width as i64 {
            let mut sum = 0.0f32;
            for ky in 0..kernel_height {
                let Some(source_y) = row_indices[ky] else {
                    continue;
                };
                for kx in 0..kernel_width {
                    let weight = flipped[ky * kernel_width + kx];
                    if weight == 0.0 {
                        continue;
                    }
                    let Some(source_x) = border.index(x + kx as i64 - centre_x, width) else {
                        continue;
                    };
                    sum += plane[source_y * width + source_x] * weight;
                }
            }
            out[y as usize * width + x as usize] = sum;
        }
    }
    out
}

/// Convolves one channel plane with a 2D kernel that is the outer product of
/// a 1D row kernel and a 1D column kernel (both odd-length), such as a
/// Gaussian or box kernel. Running two 1D passes costs `O(k)` per pixel
/// instead of `O(k²)`.
///
/// The result equals `convolve` with `outer(row_kernel, col_kernel)`.
pub fn convolve_separable(
    plane: &[f32],
    width: usize,
    height: usize,
    row_kernel: &[f32],
    col_kernel: &[f32],
    border: Border,
) -> Vec<f32> {
    assert!(
        row_kernel.len() % 2 == 1 && col_kernel.len() % 2 == 1,
        "separable kernels must have odd length"
    );
    let horizontal = convolve_1d_rows(plane, width, height, row_kernel, border);
    convolve_1d_columns(&horizontal, width, height, col_kernel, border)
}

/// One pass along each row: `out(y, x) = Σ_kx f(y, x + kx − cx) · g(−kx)`.
fn convolve_1d_rows(
    plane: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    border: Border,
) -> Vec<f32> {
    let centre = (kernel.len() / 2) as i64;
    let flipped: Vec<f32> = kernel.iter().rev().copied().collect();

    let mut out = vec![0.0f32; plane.len()];
    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        let out_row = &mut out[y * width..(y + 1) * width];
        for x in 0..width as i64 {
            let mut sum = 0.0f32;
            for (kx, &weight) in flipped.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                if let Some(source_x) = border.index(x + kx as i64 - centre, width) {
                    sum += row[source_x] * weight;
                }
            }
            out_row[x as usize] = sum;
        }
    }
    out
}

/// One pass along each column: `out(y, x) = Σ_ky f(y + ky − cy, x) · g(−ky)`.
fn convolve_1d_columns(
    plane: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    border: Border,
) -> Vec<f32> {
    let centre = (kernel.len() / 2) as i64;
    let flipped: Vec<f32> = kernel.iter().rev().copied().collect();

    let mut out = vec![0.0f32; plane.len()];
    for x in 0..width {
        for y in 0..height as i64 {
            let mut sum = 0.0f32;
            for (ky, &weight) in flipped.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                if let Some(source_y) = border.index(y + ky as i64 - centre, height) {
                    sum += plane[source_y * width + x] * weight;
                }
            }
            out[y as usize * width + x] = sum;
        }
    }
    out
}

/// Convolves every channel of an image with a 2D kernel.
pub fn convolve_image(
    image: &FloatImage,
    kernel: &[f32],
    kernel_width: usize,
    kernel_height: usize,
    border: Border,
) -> FloatImage {
    let mut out = FloatImage::new(image.width(), image.height(), image.channel_count());
    for channel in 0..image.channel_count() {
        let blurred = convolve(
            image.plane(channel),
            image.width() as usize,
            image.height() as usize,
            kernel,
            kernel_width,
            kernel_height,
            border,
        );
        out.plane_mut(channel).copy_from_slice(&blurred);
    }
    out
}

/// Convolves every channel of an image with a separable kernel pair.
pub fn convolve_separable_image(
    image: &FloatImage,
    row_kernel: &[f32],
    col_kernel: &[f32],
    border: Border,
) -> FloatImage {
    let mut out = FloatImage::new(image.width(), image.height(), image.channel_count());
    for channel in 0..image.channel_count() {
        let blurred = convolve_separable(
            image.plane(channel),
            image.width() as usize,
            image.height() as usize,
            row_kernel,
            col_kernel,
            border,
        );
        out.plane_mut(channel).copy_from_slice(&blurred);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Convolves a 1-pixel-tall row `[10, 20, 30]` with the kernel `[1, 0, 0]`.
    /// True convolution shifts: `out(x) = in(x + 1)`, so this exercises every
    /// border mode on the right edge.
    fn shifted_row(border: Border) -> Vec<f32> {
        convolve(&[10.0, 20.0, 30.0], 3, 1, &[1.0, 0.0, 0.0], 3, 1, border)
    }

    #[test]
    fn zero_border_contributes_nothing() {
        assert_eq!(shifted_row(Border::Zero), vec![20.0, 30.0, 0.0]);
    }

    #[test]
    fn replicate_border_repeats_the_edge_pixel() {
        assert_eq!(shifted_row(Border::Replicate), vec![20.0, 30.0, 30.0]);
    }

    #[test]
    fn reflect_border_mirrors_without_repeating_the_edge() {
        // Index 3 mirrors to index 1.
        assert_eq!(shifted_row(Border::Reflect), vec![20.0, 30.0, 20.0]);
    }

    #[test]
    fn wrap_border_continues_on_the_other_side() {
        assert_eq!(shifted_row(Border::Wrap), vec![20.0, 30.0, 10.0]);
    }

    #[test]
    fn reflect_handles_negative_coordinates() {
        // Kernel [0, 0, 1] shifts the other way: out(x) = in(x - 1).
        let out = convolve(
            &[10.0, 20.0, 30.0],
            3,
            1,
            &[0.0, 0.0, 1.0],
            3,
            1,
            Border::Reflect,
        );
        // out(0) reads index -1, which mirrors to 1.
        assert_eq!(out, vec![20.0, 10.0, 20.0]);
    }

    #[test]
    fn reflect_folds_deep_out_of_range_coordinates() {
        // A 7-tap kernel with a single tap at its first position shifts the
        // output by 3: out(x) reads index x + 3 on a 3-wide row, so every
        // output pixel needs an index at least 3 past the edge.
        let kernel = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let out = convolve(&[10.0, 20.0, 30.0], 3, 1, &kernel, 7, 1, Border::Reflect);
        // Index 3, 4 and 5 fold to 1, 0 and 1.
        assert_eq!(out, vec![20.0, 10.0, 20.0]);

        // The same setup under Wrap reads 3, 4, 5 as 0, 1, 2.
        let out = convolve(&[10.0, 20.0, 30.0], 3, 1, &kernel, 7, 1, Border::Wrap);
        assert_eq!(out, vec![10.0, 20.0, 30.0]);
    }

    #[test]
    #[should_panic(expected = "odd")]
    fn even_kernel_size_is_rejected() {
        convolve(&[0.0; 4], 2, 2, &[0.5, 0.5], 2, 1, Border::Zero);
    }
}
