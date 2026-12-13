//! lightaudio: the synthesized sound and music the games share. A sound is
//! a table of [`Tone`]s; music is bars of [`music::Note`]s scheduled by a
//! [`music::Conductor`]. The `web` feature plays them through Web Audio,
//! with sound effects and music switched on and off apart.

pub mod music;
#[cfg(feature = "web")]
pub mod web;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Wave {
    Sine,
    Triangle,
    Square,
    Saw,
    Noise,
}

/// One synthesized voice: a linear attack to `gain`, then an exponential
/// fall to silence at `at_s + dur_s`, gliding from `from_hz` to `to_hz`.
/// Noise ignores the pitch.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Tone {
    pub wave: Wave,
    pub from_hz: f32,
    pub to_hz: f32,
    pub at_s: f32,
    pub attack_s: f32,
    pub dur_s: f32,
    pub gain: f32,
    pub lowpass_hz: Option<f32>,
}

/// A tone with a 5 ms attack and no filter.
pub const fn tone(wave: Wave, from_hz: f32, to_hz: f32, at_s: f32, dur_s: f32, gain: f32) -> Tone {
    Tone {
        wave,
        from_hz,
        to_hz,
        at_s,
        attack_s: 0.005,
        dur_s,
        gain,
        lowpass_hz: None,
    }
}

impl Tone {
    pub const fn lowpass(self, hz: f32) -> Tone {
        Tone {
            lowpass_hz: Some(hz),
            ..self
        }
    }

    pub const fn attack(self, s: f32) -> Tone {
        Tone {
            attack_s: s,
            ..self
        }
    }
}
