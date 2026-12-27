//! Measure saved linear images against the same independent reference.
//! Run with REFERENCE.exr CYCLES.exr RUST.exr [MORE.exr ...].
use rust_cycles::Image;
use std::{env, path::Path};

#[derive(Debug)]
struct Error {
    squared: f64,
    absolute: f64,
    alpha: f64,
}

fn measure(reference: &Image, actual: &Image) -> Result<Error, String> {
    if (reference.width, reference.height) != (actual.width, actual.height) {
        return Err("image dimensions differ".into());
    }
    let mut error = Error {
        squared: 0.,
        absolute: 0.,
        alpha: 0.,
    };
    let (mut norm, mut lengths) = (0., 0.);
    for (&(a, x), &(b, y)) in reference.pixels.iter().zip(&actual.pixels) {
        if !a.finite() || !b.finite() || !x.is_finite() || !y.is_finite() {
            return Err("non-finite pixel".into());
        }
        let mut d = 0.;
        let mut energy = 0.;
        for i in 0..3 {
            d += (f64::from(a[i]) - f64::from(b[i])).powi(2);
            energy += f64::from(a[i]).powi(2);
        }
        error.squared += d;
        error.absolute += d.sqrt();
        error.alpha += (f64::from(x) - f64::from(y)).abs();
        norm += energy;
        lengths += energy.sqrt();
    }
    if norm == 0. {
        return Err("reference has zero RGB energy".into());
    }
    error.squared = (error.squared / norm).sqrt();
    error.absolute /= lengths;
    error.alpha /= reference.pixels.len() as f64;
    Ok(error)
}
fn main() -> Result<(), String> {
    let mut files = env::args().skip(1);
    let reference = files
        .next()
        .ok_or("expected REFERENCE.exr and one or more images")?;
    let reference = Image::read(Path::new(&reference), true)?;
    if files.len() == 0 {
        return Err("missing test images".into());
    }
    for path in files {
        let error = measure(&reference, &Image::read(Path::new(&path), true)?)?;
        println!(
            "{:.7} {:.7} {:.7} {}",
            100. * error.squared,
            100. * error.absolute,
            error.alpha,
            path
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use rust_cycles::Vec3;
    #[test]
    fn distinguishes_outliers_and_checks_alpha() {
        let mut img = Image {
            width: 2,
            height: 1,
            pixels: vec![(Vec3(1., 0., 0.), 1.); 2],
        };
        let mut other = Image {
            width: 2,
            height: 1,
            pixels: img.pixels.clone(),
        };
        assert_eq!(measure(&img, &other).unwrap().squared, 0.);
        other.pixels[0] = (Vec3(0., 0., 0.), 0.);
        let e = measure(&img, &other).unwrap();
        assert_eq!((e.absolute, e.alpha), (0.5, 0.5));
        assert_eq!(e.squared, 0.5f64.sqrt());
        img.height = 2;
        assert!(measure(&img, &other).is_err());
    }
}
