//! Repeatable noise frames. One file for the crate's unit tests and the
//! frame bench: an integration test cannot see the crate's `cfg(test)`
//! items, so both include this by path.
use super::Grey;

pub fn noisy(w: usize, h: usize, seed: u64) -> Grey {
    let mut g = Grey::new(w, h);
    let mut s = seed;
    for v in g.data.iter_mut() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *v = (s >> 56) as u8;
    }
    g
}
