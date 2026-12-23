//! Presentation-attack gate built on the illuminator's flash response.
//!
//! Deny-only: it can refuse a frame pair, never accept one on its own. Two
//! physical measurements on `lit - unlit` (the strobe following the gate's
//! mask, a lit frame paired with the unlit one before it):
//!
//! - **Reflectance.** Paper and card reflect near-infrared several times more
//!   than skin. The face's flash response per unit exposure, normalised for
//!   distance through the face width (flash goes as 1/d^2, width as 1/d), is an
//!   albedo estimate: measured 0.28 for a face and 1.7 for a plain-paper print.
//! - **Surround.** A print's surround is at the print's distance and lights up
//!   with the face; a real head's surround is the room behind it, several times
//!   farther, and the inverse-square falloff leaves it dark. The ring is taken
//!   beside and above the head only; below the chin are the shoulders, as close
//!   as the face. First measurements with the full ring: 0.31 to 0.36 for a face
//!   and 0.44 to 0.54 for a print; re-measured with the trimmed ring in the pack.
//!
//! Both measurements need the lit frame to be a measurement: at the exposure
//! a scan settles on (256 to 400 lines, from a 500-line start stepping down
//! by a fifth every 400 ms) a print's flash is several hundred grey levels
//! and the 8-bit frame clips at 255, which reads as an ordinary reflectance.
//! A pair whose face is mostly clipped is therefore no signal, not a pass.
//!
//! Thresholds are published constants set from the first measurements with
//! margin; re-measure before changing them and record the runs.

use crate::image::Grey;
use crate::Face;

/// Face width the reflectance was calibrated at, in pixels of the oriented frame.
pub const REFERENCE_FACE_PX: f32 = 87.0;
/// Normalised reflectance above this is not skin (face 0.28, print 1.66).
pub const REFLECTANCE_DENY: f32 = 0.80;
/// Surround-to-face flash ratio above this means the surround is at the face's distance.
pub const SURROUND_DENY: f32 = 0.42;
/// Below this flash response the pair carries no usable signal (LEDs off, or too far).
pub const MIN_FACE_FLASH: f32 = 4.0;
/// A lit pixel at or above this is clipped: its flash is unknown.
pub const CLIP_LEVEL: u8 = 250;
/// When more of the face than this is clipped the reflectance cannot be
/// read. A clipped print is clipped over its whole face; a real face wearing
/// glasses throws two glints of a few pixels each, a percent or two of the
/// face, so this is set well above what glints reach and well below a print.
pub const MAX_CLIPPED: f32 = 0.20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashResponse {
    /// Mean lit-minus-unlit over the inner 70% of the face box.
    pub face_flash: f32,
    /// Mean lit-minus-unlit over the ring 1.4x..2.0x the face box.
    pub ring_flash: f32,
    /// ring / face.
    pub surround: f32,
    /// face_flash / (exposure * gain/16), distance-normalised to REFERENCE_FACE_PX.
    pub reflectance: f32,
    pub face_px: f32,
    /// Share of the inner face's lit pixels at or above `CLIP_LEVEL`.
    pub clipped: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing in the flash response rules the pair out.
    Pass,
    /// Too little flash signal to judge, or a lit face too clipped to read
    /// (treated as a failed attempt, not an attack).
    NoSignal,
    /// Reflectance says paper or card.
    DenyReflectance,
    /// The surround lit up with the face: a flat object at one distance.
    DenySurround,
}

/// The flash response at one pixel of a frame pair of the same size: lit
/// less unlit, never below zero, and zero outside the frame.
#[inline]
pub fn flash_at(lit: &Grey, unlit: &Grey, x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= lit.width as i32 || y >= lit.height as i32 {
        return 0.0;
    }
    let i = y as usize * lit.width + x as usize;
    (lit.data[i] as f32 - unlit.data[i] as f32).max(0.0)
}

impl FlashResponse {
    /// `lit` and `unlit` are consecutive frames of the same size in the oriented
    /// orientation; `face` was detected on `lit`; `exposure` and `gain` are the
    /// sensor settings both frames were taken at (gain in the ov7251 scale, 16 = 1x).
    pub fn measure(
        lit: &Grey,
        unlit: &Grey,
        face: &Face,
        exposure: i64,
        gain: i64,
    ) -> FlashResponse {
        let (fw, fh) = (lit.width as i32, lit.height as i32);
        let [bx, by, bw, bh] = face.bbox;
        let (cx, cy) = (bx + bw / 2.0, by + bh / 2.0);
        // Region between `lo` and `hi` times the box, optionally only the part
        // beside and above the face (below the chin are the shoulders, which are
        // as close as the face and lit like it).
        let mean_region = |lo: f32, hi: f32, above_chin_only: bool| -> f32 {
            let (rx_lo, ry_lo, rx_hi, ry_hi) =
                (bw * lo / 2.0, bh * lo / 2.0, bw * hi / 2.0, bh * hi / 2.0);
            let (x0, x1) = (
                (cx - rx_hi).max(0.0) as i32,
                (cx + rx_hi).min(fw as f32 - 1.0) as i32,
            );
            let (y0, y1) = (
                (cy - ry_hi).max(0.0) as i32,
                (cy + ry_hi).min(fh as f32 - 1.0) as i32,
            );
            let chin = cy + bh * 0.35;
            let (mut s, mut n) = (0f32, 0usize);
            let mut y = y0;
            while y <= y1 {
                if !(above_chin_only && y as f32 > chin) {
                    let mut x = x0;
                    while x <= x1 {
                        let inside =
                            ((x as f32 - cx).abs() < rx_lo) && ((y as f32 - cy).abs() < ry_lo);
                        if !inside {
                            s += flash_at(lit, unlit, x, y);
                            n += 1;
                        }
                        x += 2;
                    }
                }
                y += 2;
            }
            if n == 0 {
                0.0
            } else {
                s / n as f32
            }
        };
        let face_flash = mean_region(0.0, 0.7, false);
        let ring_flash = mean_region(1.4, 2.0, true);
        // The same inner region and sampling grid, counting lit pixels the
        // sensor could not measure.
        let clipped = {
            let (rx, ry) = (bw * 0.7 / 2.0, bh * 0.7 / 2.0);
            let (x0, x1) = (
                (cx - rx).max(0.0) as i32,
                (cx + rx).min(fw as f32 - 1.0) as i32,
            );
            let (y0, y1) = (
                (cy - ry).max(0.0) as i32,
                (cy + ry).min(fh as f32 - 1.0) as i32,
            );
            let (mut hot, mut n) = (0usize, 0usize);
            let mut y = y0;
            while y <= y1 {
                let mut x = x0;
                while x <= x1 {
                    if x >= 0 && y >= 0 {
                        if lit.data[y as usize * lit.width + x as usize] >= CLIP_LEVEL {
                            hot += 1;
                        }
                        n += 1;
                    }
                    x += 2;
                }
                y += 2;
            }
            if n == 0 {
                0.0
            } else {
                hot as f32 / n as f32
            }
        };
        let surround = if face_flash > 0.0 {
            ring_flash / face_flash
        } else {
            f32::INFINITY
        };
        let denom = (exposure.max(1) as f32) * (gain.max(1) as f32 / 16.0);
        let raw = face_flash / denom;
        let scale = if bw > 1.0 {
            (REFERENCE_FACE_PX / bw).powi(2)
        } else {
            1.0
        };
        FlashResponse {
            face_flash,
            ring_flash,
            surround,
            reflectance: raw * scale,
            face_px: bw,
            clipped,
        }
    }

    pub fn verdict(&self) -> Verdict {
        if self.face_flash < MIN_FACE_FLASH || self.clipped > MAX_CLIPPED {
            Verdict::NoSignal
        } else if self.reflectance > REFLECTANCE_DENY {
            Verdict::DenyReflectance
        } else if self.surround > SURROUND_DENY {
            Verdict::DenySurround
        } else {
            Verdict::Pass
        }
    }
}

/// The illuminator's frame pattern for one gate, and the check that the
/// frames the camera delivers follow it.
///
/// The sensor lights frames per an 8-frame bitmask. A fixed mask (the
/// alternating 0xaa the gate first used) is one a prerecorded stream can
/// carry: any clip with a 15 percent brightness step every other frame
/// reads as strobed. So each gate draws a fresh mask with four lit and four
/// unlit frames, never plain alternation, and only scores a lit/unlit pair
/// once the last eight frames' brightness has followed a rotation of that
/// mask. A stream that brightens on its own schedule is never a pair.
///
/// What that is worth, measured (`phase_tests`): the 68 masks fall into 9
/// rotation classes, and any rotation is accepted, so a recording that
/// loops one fixed balanced mask is in phase for 8 of the 68 draws, one
/// gate in nine. A gate that redraws the mask after each scored pair
/// (`redraw`) and wants its pairs under different masks brings that to 64
/// in 4624, about 1.4 percent. Out-of-phase frames cost the replayer
/// nothing unless the caller charges them; `edges_off_mask` counts the
/// brightness steps that never lined up, which a steady scene never
/// produces. A device that honours the control but replays a face in step
/// is not caught by any of this (see the README's "Not defended" list).
#[derive(Clone, Debug)]
pub struct StrobePhase {
    pattern: u8,
    /// Brightness class of the frames seen so far, newest last: true is lit.
    bits: Vec<bool>,
    last_mean: Option<f64>,
    /// Rising edges seen while the frames were not following the mask.
    edges_off_mask: usize,
    /// Whether the frames have followed the mask at least once.
    matched: bool,
    /// Masks drawn so far, counting the first.
    draws: usize,
}

/// A lit frame is at least this much brighter than the frame before it (the
/// same margin every gate path used before the phase check existed).
pub const LIT_STEP: f64 = 1.15;
/// The fall-back mask when the OS gives no randomness: plain alternation,
/// which the phase check still enforces.
pub const ALTERNATING: u8 = 0xaa;

impl StrobePhase {
    /// A fresh random mask: four lit, four unlit, not plain alternation.
    pub fn random() -> Self {
        Self::with_pattern(random_pattern().unwrap_or(ALTERNATING))
    }

    pub fn with_pattern(pattern: u8) -> Self {
        StrobePhase {
            pattern,
            bits: Vec::new(),
            last_mean: None,
            edges_off_mask: 0,
            matched: false,
            draws: 1,
        }
    }

    /// The mask to write to `strobe_frame_pattern`.
    pub fn pattern(&self) -> u8 {
        self.pattern
    }

    /// Draw a fresh mask for the next pair and forget the frames seen so
    /// far, so the next pair is offered only once eight frames have
    /// followed the new mask. The caller writes `pattern()` to the sensor.
    pub fn redraw(&mut self) -> u8 {
        self.pattern = random_pattern().unwrap_or(ALTERNATING);
        self.bits.clear();
        self.draws += 1;
        self.pattern
    }

    /// Forget the frames seen so far and keep the mask: after a dropped
    /// frame the frames either side of the gap may be any two of the mask,
    /// so the next pair is offered only once eight frames have followed
    /// it again (J8).
    pub fn reset(&mut self) {
        self.bits.clear();
        self.last_mean = None;
    }

    /// How many masks this gate has drawn.
    pub fn draws(&self) -> usize {
        self.draws
    }

    /// Brightness steps up that arrived while the frames were not following
    /// the mask. A scene under the strobe steps only on the mask; a stream
    /// brightening on its own schedule steps and never lines up.
    pub fn edges_off_mask(&self) -> usize {
        self.edges_off_mask
    }

    /// Have the frames followed the mask at any point?
    pub fn ever_in_phase(&self) -> bool {
        self.matched
    }

    /// Record one frame's mean brightness. Returns true when this frame is a
    /// lit frame after an unlit one, and the eight frames ending here follow
    /// the mask: the pair is worth measuring. A frame that is neither a clear
    /// step up nor a clear step down keeps the class of the one before it.
    pub fn push(&mut self, mean: f64) -> bool {
        let lit = match self.last_mean {
            None => false,
            Some(p) if mean >= p * LIT_STEP => true,
            Some(p) if mean * LIT_STEP <= p => false,
            Some(_) => self.bits.last().copied().unwrap_or(false),
        };
        let rising = matches!(self.bits.last(), Some(false)) && lit;
        self.last_mean = Some(mean);
        self.bits.push(lit);
        if self.bits.len() > 16 {
            self.bits.remove(0);
        }
        let in_phase = self.in_phase();
        self.matched |= in_phase;
        if rising && !in_phase {
            self.edges_off_mask += 1;
        }
        rising && in_phase
    }

    /// Do the last eight frames follow some rotation of the mask?
    pub fn in_phase(&self) -> bool {
        if self.bits.len() < 8 {
            return false;
        }
        let tail = &self.bits[self.bits.len() - 8..];
        let observed = tail.iter().fold(0u8, |acc, &b| (acc << 1) | b as u8);
        (0..8).any(|r| self.pattern.rotate_left(r) == observed)
    }
}

/// A mask with four lit and four unlit frames that is not 0xaa or 0x55,
/// from the OS randomness; None when that cannot be read.
fn random_pattern() -> Option<u8> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").ok()?;
    let mut b = [0u8; 1];
    for _ in 0..64 {
        f.read_exact(&mut b).ok()?;
        if b[0].count_ones() == 4 && b[0] != 0xaa && b[0] != 0x55 {
            return Some(b[0]);
        }
    }
    None
}

#[cfg(test)]
mod phase_tests {
    use super::*;

    /// A gap in the frames (J8): a reset forgets the frames seen, keeps
    /// the mask, and offers no pair until eight frames have followed the
    /// mask again from wherever the sensor resumed.
    #[test]
    fn a_reset_after_a_gap_keeps_the_mask_and_locks_again() {
        let mask = 0b1100_0110u8;
        let mut p = StrobePhase::with_pattern(mask);
        let first = run(mask, &mut p, 0, 16);
        assert!(first[8..].iter().any(|x| *x), "locked on the first run");
        p.reset();
        assert_eq!(p.pattern(), mask, "the mask is kept");
        assert!(!p.in_phase(), "the frames are forgotten");
        let after = run(mask, &mut p, 5, 16);
        assert!(!after[..8].iter().any(|x| *x), "no pair before a new lock");
        assert!(after[8..].iter().any(|x| *x), "pairs again once locked");
    }

    /// Feed a phase tracker the brightness sequence a mask produces, from
    /// bit `start`, and return which frames it offered as pairs.
    fn run(mask: u8, phase: &mut StrobePhase, start: u32, n: usize) -> Vec<bool> {
        (0..n)
            .map(|i| {
                let bit = (mask.rotate_left(start) >> (7 - (i % 8))) & 1;
                phase.push(if bit == 1 { 120.0 } else { 60.0 })
            })
            .collect()
    }

    #[test]
    fn a_random_mask_is_balanced_and_never_plain_alternation() {
        for _ in 0..50 {
            let p = StrobePhase::random().pattern();
            assert_eq!(p.count_ones(), 4, "{:#04x}", p);
            assert!(p != 0xaa && p != 0x55, "{:#04x}", p);
        }
    }

    #[test]
    fn pairs_count_only_once_the_frames_follow_the_mask() {
        let mask = 0b1011_0100u8;
        let mut phase = StrobePhase::with_pattern(mask);
        let offered = run(mask, &mut phase, 3, 24);
        assert!(
            offered[..7].iter().all(|o| !o),
            "nothing before eight frames: {:?}",
            offered
        );
        assert!(
            offered[8..].iter().any(|o| *o),
            "rising edges in phase are offered: {:?}",
            offered
        );
        // Every offer is a lit frame after an unlit one.
        for (i, o) in offered.iter().enumerate() {
            if *o {
                let at = |k: usize| (mask.rotate_left(3) >> (7 - (k % 8))) & 1;
                assert_eq!((at(i - 1), at(i)), (0, 1), "frame {}", i);
            }
        }
    }

    /// Which pairs the daemon's strobe gate offers, on a synthetic lit/unlit
    /// sequence: only the ones that follow the mask, and none across a
    /// dropped frame (H7, J8). The gate drives this tracker and resets it
    /// at a gap; the camera itself is not covered here.
    #[test]
    fn pairs_only_follow_the_mask_and_a_gap_starts_the_lock_over() {
        let mask = 0b1011_0010u8;
        let mut phase = StrobePhase::with_pattern(mask);
        let offered = run(mask, &mut phase, 0, 24);
        assert!(
            !offered[..8].iter().any(|p| *p),
            "nothing before eight frames have followed the mask"
        );
        let rising: Vec<usize> = (8..24)
            .filter(|&i| {
                let prev = (mask >> (7 - ((i - 1) % 8))) & 1;
                let now = (mask >> (7 - (i % 8))) & 1;
                prev == 0 && now == 1
            })
            .collect();
        for (i, offered) in offered.iter().enumerate().skip(8) {
            assert_eq!(*offered, rising.contains(&i), "frame {}", i);
        }
        // A dropped frame: the gate resets the phase, and the next pair
        // comes only after eight more frames on the mask.
        phase.reset();
        let again = run(mask, &mut phase, 3, 20);
        assert!(
            !again[..8].iter().any(|p| *p),
            "no pair inside the new lock"
        );
        assert!(again[8..].iter().any(|p| *p), "and pairs again once locked");
        // A stream that brightens on its own schedule is never a pair.
        let mut phase = StrobePhase::with_pattern(mask);
        let stray = run(0b1010_1010, &mut phase, 0, 32);
        assert!(!stray.iter().any(|p| *p));
    }

    #[test]
    fn a_stream_that_alternates_on_its_own_is_never_in_phase() {
        let mask = 0b1011_0100u8;
        let mut phase = StrobePhase::with_pattern(mask);
        let offered = run(0xaa, &mut phase, 0, 40);
        assert!(
            offered.iter().all(|o| !o),
            "a canned alternation must not read as strobed: {:?}",
            offered
        );
        let mut phase = StrobePhase::with_pattern(mask);
        let offered = run(0b1100_0011, &mut phase, 0, 40);
        assert!(
            offered.iter().all(|o| !o),
            "a stream under another mask must not read as strobed"
        );
    }

    #[test]
    fn a_steady_stream_is_no_signal() {
        let mut phase = StrobePhase::with_pattern(0b1011_0100);
        assert!((0..30).all(|_| !phase.push(90.0)));
        assert!(!phase.in_phase());
        assert_eq!(phase.edges_off_mask(), 0);
        assert!(!phase.ever_in_phase());
    }

    /// Every mask `random()` can draw: four lit of eight, not 0xaa or 0x55.
    fn balanced_masks() -> Vec<u8> {
        (0u16..256)
            .map(|b| b as u8)
            .filter(|b| b.count_ones() == 4 && *b != 0xaa && *b != 0x55)
            .collect()
    }

    /// Did a stream that loops `canned` from bit 7 get a pair offered under
    /// a gate that drew `mask`?
    fn canned_pairs(mask: u8, canned: u8) -> bool {
        let mut phase = StrobePhase::with_pattern(mask);
        run(canned, &mut phase, 0, 48).iter().any(|o| *o)
    }

    /// The doc's numbers: 68 masks in 9 rotation classes, so the best fixed
    /// canned mask is in phase for 8 of 68 draws, and for 64 of 68 x 68
    /// pairs of independent draws.
    #[test]
    fn a_canned_stream_is_in_phase_for_eight_of_sixty_eight_masks() {
        let masks = balanced_masks();
        assert_eq!(masks.len(), 68);
        let classes: std::collections::BTreeSet<u8> = masks
            .iter()
            .map(|&m| (0..8).map(|r| m.rotate_left(r)).min().unwrap())
            .collect();
        assert_eq!(classes.len(), 9);
        let best = (0u16..256)
            .map(|c| masks.iter().filter(|&&m| canned_pairs(m, c as u8)).count())
            .max()
            .unwrap();
        assert_eq!(best, 8);
        let best_two = (0u16..256)
            .map(|c| {
                let hits = masks.iter().filter(|&&m| canned_pairs(m, c as u8)).count();
                hits * hits
            })
            .max()
            .unwrap();
        assert_eq!(best_two, 64);
        assert!((best_two as f64 / (68.0 * 68.0) - 0.0138).abs() < 0.001);
    }

    /// A stream brightening on its own schedule leaves a trail of steps that
    /// never lined up; a scene following the mask leaves none.
    #[test]
    fn off_mask_steps_are_counted_and_in_phase_steps_are_not() {
        let mask = 0b1011_0100u8;
        let mut canned = StrobePhase::with_pattern(mask);
        run(0xaa, &mut canned, 0, 40);
        assert!(!canned.ever_in_phase());
        assert!(canned.edges_off_mask() >= 16, "{}", canned.edges_off_mask());
        let mut real = StrobePhase::with_pattern(mask);
        run(mask, &mut real, 3, 40);
        assert!(real.ever_in_phase());
        // Only the edges before the first eight frames are off the mask.
        assert!(real.edges_off_mask() <= 3, "{}", real.edges_off_mask());
    }

    /// A redraw starts the eight-frame wait again under a fresh balanced
    /// mask, and counts the draw.
    #[test]
    fn a_redraw_waits_for_eight_frames_under_the_new_mask() {
        let mask = 0b1011_0100u8;
        let mut phase = StrobePhase::with_pattern(mask);
        assert!(run(mask, &mut phase, 0, 24).iter().any(|o| *o));
        assert_eq!(phase.draws(), 1);
        let next = phase.redraw();
        assert_eq!(phase.draws(), 2);
        assert_eq!(next.count_ones(), 4);
        assert!(next != 0xaa && next != 0x55);
        let offered = run(next, &mut phase, 0, 24);
        assert!(offered[..7].iter().all(|o| !o), "{:?}", offered);
        assert!(offered[8..].iter().any(|o| *o), "{:?}", offered);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, y: f32, w: f32, h: f32) -> Face {
        Face {
            bbox: [x, y, w, h],
            score: 0.9,
            landmarks: [[0.0; 2]; 5],
            embedding: None,
        }
    }

    /// A lit frame with a bright disc for the head and a dark surround; unlit black.
    fn head_only(size: usize, level: u8) -> (Grey, Grey) {
        let mut lit = Grey::new(size, size);
        let c = size as f32 / 2.0;
        for y in 0..size {
            for x in 0..size {
                let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
                if d < size as f32 * 0.2 {
                    lit.data[y * size + x] = level;
                }
            }
        }
        (lit, Grey::new(size, size))
    }

    #[test]
    fn real_head_passes_and_flat_print_is_denied() {
        let (lit, unlit) = head_only(200, 80);
        let f = face(60.0, 60.0, 80.0, 80.0);
        let r = FlashResponse::measure(&lit, &unlit, &f, 267, 16);
        assert!(r.surround < 0.1, "{:?}", r);
        assert!(r.reflectance < REFLECTANCE_DENY, "{:?}", r);
        assert_eq!(r.verdict(), Verdict::Pass);

        // A print: everything at one distance lights up, and it is bright at
        // a short exposure. 164 lines is the fifth step down from the
        // 500-line start, 2 s into a scan, where an unclipped print reads.
        let mut flat = Grey::new(200, 200);
        flat.data.iter_mut().for_each(|v| *v = 130);
        let p = FlashResponse::measure(&flat, &unlit, &f, 164, 16);
        assert!(p.surround > 0.9, "{:?}", p);
        assert!(p.clipped == 0.0, "{:?}", p);
        assert_eq!(p.verdict(), Verdict::DenyReflectance);
        let p2 = FlashResponse::measure(&flat, &unlit, &f, 1000, 16);
        assert_eq!(p2.verdict(), Verdict::DenySurround, "{:?}", p2);
    }

    /// The flash is the lit pixel less the unlit one, never below zero,
    /// read on every second pixel of the face and of the ring above the chin.
    #[test]
    fn the_flash_is_lit_less_unlit_and_never_negative() {
        let lit = box_frame(200, 200, |_, _| 60);
        // Every other sampled row is brighter without the flash.
        let unlit = box_frame(200, 200, |_, y| if y % 4 == 0 { 90 } else { 10 });
        let r = FlashResponse::measure(&lit, &unlit, &face(60.0, 60.0, 80.0, 80.0), 267, 16);
        // Rows 72 to 128 by two: 14 of the 29 flash, by 50.
        assert_eq!(r.face_flash, (14.0 * 50.0) / 29.0);
        // A box in the corner: the ring is cut at the frame's edge, and
        // four of its seven columns (48 to 60 by two) flash.
        let unlit = box_frame(200, 200, |x, _| if (40..54).contains(&x) { 90 } else { 10 });
        let r = FlashResponse::measure(&lit, &unlit, &face(0.0, 0.0, 40.0, 40.0), 267, 16);
        assert_eq!(r.face_flash, 50.0);
        assert_eq!(r.ring_flash, (4.0 * 50.0) / 7.0);
    }

    #[test]
    fn the_flash_of_a_pixel_outside_the_frame_is_zero() {
        let lit = box_frame(3, 2, |x, y| (100 + 10 * y + x) as u8);
        let unlit = box_frame(3, 2, |x, _| if x == 2 { 200 } else { 1 });
        let at = |x, y| flash_at(&lit, &unlit, x, y);
        assert_eq!((at(0, 0), at(1, 0), at(1, 1)), (99.0, 100.0, 110.0));
        assert_eq!(at(2, 1), 0.0, "darker with the flash");
        for (x, y) in [(-1, 0), (0, -1), (3, 0), (0, 2)] {
            assert_eq!(at(x, y), 0.0, "({}, {})", x, y);
        }
    }

    #[test]
    fn no_flash_is_no_signal_not_an_attack() {
        let (lit, _) = head_only(200, 80);
        let f = face(60.0, 60.0, 80.0, 80.0);
        let r = FlashResponse::measure(&lit, &lit, &f, 267, 16);
        assert_eq!(r.verdict(), Verdict::NoSignal);
    }

    fn box_frame(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Grey {
        let mut g = Grey::new(w, h);
        for y in 0..h {
            for x in 0..w {
                g.data[y * w + x] = f(x, y);
            }
        }
        g
    }

    /// A cut-out print (albedo 2.02, the flash-print CSV) at the exposures a
    /// scan freezes at, across the face widths of the reference distance.
    /// Its flash would be several hundred levels; the lit frame clips at
    /// 255 and the reflectance reads under the ceiling, so the pair is no
    /// signal, never a pass. At an exposure the print does not clip at it
    /// is denied outright.
    #[test]
    fn a_clipped_print_at_the_settled_exposure_is_never_a_pass() {
        let (w, h) = (480usize, 640usize);
        for &exposure in &[400i64, 360, 320, 256] {
            for &bw in &[80.0f32, 87.0, 92.0, 100.0, 110.0] {
                let bh = bw * 1.2;
                let (bx, by) = (240.0 - bw / 2.0, 320.0 - bh / 2.0);
                let inside = |x: usize, y: usize| {
                    (x as f32) >= bx - 10.0
                        && (x as f32) < bx + bw + 10.0
                        && (y as f32) >= by - 20.0
                        && (y as f32) < by + bh + 40.0
                };
                let true_flash = 2.02 * exposure as f32 * (bw / 87.0).powi(2);
                let unlit = box_frame(w, h, |x, y| if inside(x, y) { 4 } else { 3 });
                let lit = box_frame(w, h, |x, y| {
                    if inside(x, y) {
                        (4.0 + true_flash).min(255.0) as u8
                    } else {
                        4
                    }
                });
                let r = FlashResponse::measure(&lit, &unlit, &face(bx, by, bw, bh), exposure, 16);
                assert!(
                    r.clipped > 0.9,
                    "exposure {} width {}: {:?}",
                    exposure,
                    bw,
                    r
                );
                assert_eq!(
                    r.verdict(),
                    Verdict::NoSignal,
                    "exposure {} width {}: {:?}",
                    exposure,
                    bw,
                    r
                );
            }
        }
        // The operating point the finding names: 360 lines, 87 px.
        let (bx, by, bw, bh) = (196.5f32, 267.8f32, 87.0f32, 104.4f32);
        let unlit = box_frame(w, h, |_, _| 4);
        let lit = box_frame(w, h, |x, y| {
            if (x as f32) >= bx && (x as f32) < bx + bw && (y as f32) >= by && (y as f32) < by + bh
            {
                255
            } else {
                4
            }
        });
        let r = FlashResponse::measure(&lit, &unlit, &face(bx, by, bw, bh), 360, 16);
        assert!(
            r.reflectance < REFLECTANCE_DENY,
            "clipping reads under the ceiling: {:?}",
            r
        );
        assert_eq!(r.verdict(), Verdict::NoSignal, "{:?}", r);
        // The same print once the exposure has come down enough not to clip.
        let lit = box_frame(w, h, |x, y| {
            if (x as f32) >= bx && (x as f32) < bx + bw && (y as f32) >= by && (y as f32) < by + bh
            {
                (4.0 + 2.02 * 100.0) as u8
            } else {
                4
            }
        });
        let r = FlashResponse::measure(&lit, &unlit, &face(bx, by, bw, bh), 100, 16);
        assert_eq!(r.clipped, 0.0, "{:?}", r);
        assert_eq!(r.verdict(), Verdict::DenyReflectance, "{:?}", r);
    }

    /// Two glasses glints of 6x6 saturated pixels on a real face are a
    /// percent or two of it: the pair still measures, and passes.
    #[test]
    fn glasses_glints_do_not_make_a_real_face_unreadable() {
        let (mut lit, unlit) = head_only(200, 80);
        for (gx, gy) in [(85usize, 90usize), (110, 90)] {
            for y in gy..gy + 6 {
                for x in gx..gx + 6 {
                    lit.data[y * 200 + x] = 255;
                }
            }
        }
        let f = face(60.0, 60.0, 80.0, 80.0);
        let r = FlashResponse::measure(&lit, &unlit, &f, 267, 16);
        assert!(r.clipped > 0.0 && r.clipped < 0.05, "{:?}", r);
        assert_eq!(r.verdict(), Verdict::Pass, "{:?}", r);
    }

    #[test]
    fn reflectance_is_distance_normalised() {
        // Same albedo twice as far: half the face width, a quarter of the flash.
        let (lit_near, unlit) = head_only(200, 80);
        let (lit_far, _) = head_only(200, 20);
        let near =
            FlashResponse::measure(&lit_near, &unlit, &face(60.0, 60.0, 80.0, 80.0), 267, 16);
        let far = FlashResponse::measure(&lit_far, &unlit, &face(80.0, 80.0, 40.0, 40.0), 267, 16);
        assert!(
            (near.reflectance - far.reflectance).abs() / near.reflectance < 0.05,
            "{:?} vs {:?}",
            near,
            far
        );
    }
}
