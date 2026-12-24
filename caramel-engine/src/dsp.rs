//! Filters and statistics that match the SciPy/NumPy calls in the reference.

use std::f64::consts::PI;

/// A second-order filter section, normalized so a0 = 1.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    pub fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self { b: b.map(|x| x / a[0]), a: [a[1] / a[0], a[2] / a[0]] }
    }

    pub fn run(&self, x: &mut [f64]) {
        let (mut z1, mut z2) = (0.0, 0.0);
        for s in x {
            let y = self.b[0] * *s + z1;
            z1 = self.b[1] * *s - self.a[0] * y + z2;
            z2 = self.b[2] * *s - self.a[1] * y;
            *s = y;
        }
    }
}

/// Second-order Butterworth high-pass.
pub fn highpass(freq: f64, rate: f64) -> Biquad {
    let k = (PI * freq / rate).tan();
    let r = std::f64::consts::SQRT_2 * k;
    Biquad::new([1.0, -2.0, 1.0], [1.0 + r + k * k, 2.0 * (k * k - 1.0), 1.0 - r + k * k])
}

/// Third-order Butterworth band-pass (six poles, three sections).
pub fn bandpass3(lo: f64, hi: f64, rate: f64) -> [Biquad; 3] {
    let warp = |f: f64| 4.0 * (PI * f / rate).tan();
    let (w1, w2) = (warp(lo), warp(hi));
    let (bw, w0sq) = (w2 - w1, w1 * w2);
    // Each low-pass prototype pole p becomes the two roots of s^2 - p*bw*s + w0^2. The product of
    // a conjugate pair of those quadratics splits into two real sections, so work with the
    // digital poles z = (4 + s) / (4 - s) directly.
    let digital = |re: f64, im: f64| {
        let d = (4.0 - re) * (4.0 - re) + im * im;
        ((16.0 - re * re - im * im) / d, 8.0 * im / d)
    };
    let mut gain = (4.0 * bw).powi(3);
    let mut sections = [[0.0; 2]; 3]; // a1, a2

    // Real prototype pole at -1.
    let disc = bw * bw / 4.0 - w0sq;
    gain /= 16.0 + 4.0 * bw + w0sq;
    sections[0] = if disc >= 0.0 {
        let (p, q) = (digital(-bw / 2.0 + disc.sqrt(), 0.0).0, digital(-bw / 2.0 - disc.sqrt(), 0.0).0);
        [-(p + q), p * q]
    } else {
        let (re, im) = digital(-bw / 2.0, (-disc).sqrt());
        [-2.0 * re, re * re + im * im]
    };

    // Complex prototype pole at -1/2 + i*sqrt(3)/2; its conjugate gives the conjugate roots.
    let (hr, hi_) = (-bw / 4.0, bw * 3f64.sqrt() / 4.0);
    let (dr, di) = (hr * hr - hi_ * hi_ - w0sq, 2.0 * hr * hi_);
    let mag = dr.hypot(di);
    let (sr, si) = (((mag + dr) / 2.0).max(0.0).sqrt(), ((mag - dr) / 2.0).max(0.0).sqrt().copysign(di));
    for (i, sign) in [1.0, -1.0].into_iter().enumerate() {
        let (re, im) = (hr + sign * sr, hi_ + sign * si);
        gain /= (4.0 - re) * (4.0 - re) + im * im;
        let (zr, zi) = digital(re, im);
        sections[i + 1] = [-2.0 * zr, zr * zr + zi * zi];
    }
    let mut g = Some(gain);
    sections.map(|[a1, a2]| {
        let k = g.take().unwrap_or(1.0);
        Biquad::new([k, 0.0, -k], [1.0, a1, a2])
    })
}

/// Percentile with linear interpolation. `q` is 0 to 100.
pub fn percentile(x: &[f64], q: f64) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let i = pos as usize;
    let next = v[(i + 1).min(v.len() - 1)];
    v[i] + (next - v[i]) * (pos - i as f64)
}

pub fn median(x: &[f64]) -> f64 {
    percentile(x, 50.0)
}

/// Integrated loudness in LUFS (pyloudnorm's default K-weighting meter), mono.
pub fn loudness(x: &[f64], rate: f64) -> f64 {
    let mut y = x.to_vec();
    // High shelf, +4 dB at 1500 Hz.
    let a = 10f64.powf(4.0 / 40.0);
    let w = 2.0 * PI * 1500.0 / rate;
    let (c, s) = (w.cos(), 2.0 * a.sqrt() * w.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2));
    Biquad::new(
        [a * ((a + 1.0) + (a - 1.0) * c + s), -2.0 * a * ((a - 1.0) + (a + 1.0) * c), a * ((a + 1.0) + (a - 1.0) * c - s)],
        [(a + 1.0) - (a - 1.0) * c + s, 2.0 * ((a - 1.0) - (a + 1.0) * c), (a + 1.0) - (a - 1.0) * c - s],
    )
    .run(&mut y);
    // High-pass at 38 Hz, Q = 0.5.
    let w = 2.0 * PI * 38.0 / rate;
    let (c, al) = (w.cos(), w.sin());
    Biquad::new([(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0], [1.0 + al, -2.0 * c, 1.0 - al]).run(&mut y);

    let (block, step) = (0.4, 0.25);
    let blocks = (((x.len() as f64 / rate - block) / (block * step)).round_ties_even() + 1.0).max(0.0) as usize;
    let power: Vec<f64> = (0..blocks)
        .map(|j| {
            let lo = (block * (j as f64 * step) * rate) as usize;
            let hi = ((block * (j as f64 * step + 1.0) * rate) as usize).min(y.len());
            y[lo.min(hi)..hi].iter().map(|v| v * v).sum::<f64>() / (block * rate)
        })
        .collect();
    let lufs = |p: f64| -0.691 + 10.0 * p.log10();
    let gated = |min: f64, strict: bool| {
        let v: Vec<f64> =
            power.iter().copied().filter(|&p| if strict { lufs(p) > min } else { lufs(p) >= min }).collect();
        if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
    };
    let relative = lufs(gated(-70.0, false)) - 10.0;
    lufs(gated(relative.max(-70.0), true))
}
