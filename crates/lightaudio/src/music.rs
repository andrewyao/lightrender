//! Music's building blocks: notes, the tones each voice plays, the scales,
//! and the conductor that keeps bars scheduled ahead of an audio clock. A
//! game writes the bars.

use crate::{Tone, Wave};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Voice {
    Pad,
    Pluck,
    Bass,
    Tick,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Note {
    pub at_beat: f32,
    pub beats: f32,
    pub midi: u8,
    pub voice: Voice,
    pub gain: f32,
}

pub const BEATS_PER_BAR: f32 = 4.0;

/// Five-note scales, as semitones above a root.
pub const MAJOR: [u8; 5] = [0, 2, 4, 7, 9];
pub const MINOR: [u8; 5] = [0, 3, 5, 7, 10];
/// A dark five-note mode with a flat second.
pub const IN: [u8; 5] = [0, 1, 5, 7, 8];

/// The frequency of MIDI note `midi`.
pub fn hz(midi: u8) -> f32 {
    440.0 * 2f32.powf((f32::from(midi) - 69.0) / 12.0)
}

/// Pads ring on past their bar, so the next bar's chord, or the next
/// mood's, fades in over the last.
const PAD_TAIL_S: f32 = 1.0;

/// The tones that play `note`, timed from the start of its bar.
pub fn tones(note: &Note, beat_s: f32) -> Vec<Tone> {
    let at_s = note.at_beat * beat_s;
    let dur_s = note.beats * beat_s;
    let f = hz(note.midi);
    let base = Tone {
        wave: Wave::Triangle,
        from_hz: f,
        to_hz: f,
        at_s,
        attack_s: 0.005,
        dur_s,
        gain: note.gain,
        lowpass_hz: None,
    };
    match note.voice {
        Voice::Pad => {
            let pad = Tone {
                dur_s: dur_s + PAD_TAIL_S,
                gain: note.gain * 0.6,
                ..base
            }
            .attack(dur_s * 0.3)
            .lowpass(1400.0);
            let detuned = Tone {
                wave: Wave::Sine,
                from_hz: f * 1.004,
                to_hz: f * 1.004,
                ..pad
            };
            vec![pad, detuned]
        }
        Voice::Pluck => vec![Tone { dur_s: 0.6, ..base }.lowpass(2400.0)],
        Voice::Bass => vec![
            Tone {
                wave: Wave::Sine,
                dur_s: dur_s * 1.6,
                ..base
            }
            .attack(0.01),
        ],
        Voice::Tick => vec![
            Tone {
                wave: Wave::Noise,
                dur_s: 0.035,
                ..base
            }
            .attack(0.001)
            .lowpass(7000.0),
        ],
    }
}

/// Schedules bars ahead of an audio clock. The bar count runs on through
/// mood changes, so a mood that flickers at a threshold does not hold the
/// progression on its first chord.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Conductor {
    /// The next bar's index and start, in seconds on the audio clock.
    next: Option<(u32, f64)>,
}

/// A bar due to be played.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Due {
    pub bar: u32,
    pub start: f64,
    pub beat_s: f32,
}

impl Conductor {
    /// The bar to schedule now at `bpm`, if the next one starts within
    /// `ahead` seconds of `now`. A clock that has run past the next bar
    /// starts over just after `now`.
    pub fn tick(&mut self, bpm: f32, now: f64, ahead: f64) -> Option<Due> {
        let (bar, start) = match self.next {
            Some((bar, start)) if start >= now => (bar, start),
            _ => (0, now + 0.05),
        };
        self.next = Some((bar, start));
        if start > now + ahead {
            return None;
        }
        let beat_s = 60.0 / bpm;
        let bar_s = f64::from(BEATS_PER_BAR * beat_s);
        self.next = Some((bar.wrapping_add(1), start + bar_s));
        Some(Due { bar, start, beat_s })
    }

    /// Starts over at the first bar the next time it ticks.
    pub fn reset(&mut self) {
        self.next = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conductor_keeps_counting_bars_and_starts_over_on_reset() {
        let mut c = Conductor::default();
        let mut bars = Vec::new();
        let mut now = 0.0;
        for frame in 0..2000 {
            let bpm = if frame % 2 == 0 { 90.0 } else { 120.0 };
            if let Some(due) = c.tick(bpm, now, 0.2) {
                bars.push(due.bar);
            }
            now += 1.0 / 60.0;
        }
        assert!(bars.len() > 8, "{bars:?}");
        assert!(
            bars.iter().enumerate().all(|(i, &b)| b == i as u32),
            "{bars:?}"
        );
        c.reset();
        assert_eq!(c.tick(90.0, now, 0.2).map(|d| d.bar), Some(0));
    }

    #[test]
    fn a_pad_rings_into_the_next_bar() {
        let beat_s = 60.0 / 90.0;
        let pad = Note {
            at_beat: 0.0,
            beats: BEATS_PER_BAR,
            midi: 57,
            voice: Voice::Pad,
            gain: 0.05,
        };
        let bar_s = BEATS_PER_BAR * beat_s;
        assert!(tones(&pad, beat_s).iter().all(|t| t.at_s + t.dur_s > bar_s));
    }

    #[test]
    fn a4_is_440_hz() {
        assert!((hz(69) - 440.0).abs() < 1e-3);
        assert!((hz(81) - 880.0).abs() < 1e-2);
    }
}
