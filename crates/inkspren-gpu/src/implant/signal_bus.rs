//! Device-side named signal bus (`f32` values + `u32` trigger/fire counters)
//! enabling zero-host-sync cross-hook communication between implant sensors and
//! actuators.

use crate::driver::{Buffer, DevicePtr, Stream};
use crate::Result;
use smol_str::SmolStr;
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) const MAX_SLOTS: usize = 64;

/// Named values, triggers and fires read back after a turn.
pub(crate) type Snapshot = (BTreeMap<SmolStr, f32>, BTreeMap<SmolStr, u32>, BTreeMap<SmolStr, u32>);

pub(crate) struct SignalBus {
    signal_slots: BTreeMap<SmolStr, u32>,
    sensor_slots: BTreeMap<SmolStr, u32>,
    actuator_slots: BTreeMap<SmolStr, u32>,
    pub(crate) values: Buffer<f32>,
    pub(crate) sensor_triggers: Buffer<u32>,
    pub(crate) actuator_fires: Buffer<u32>,
}

const CYCLE_RING: usize = 2048;
const CYCLE_MASK: usize = CYCLE_RING - 1;

/// Exact verbatim token-cycle fallback for closed-loop `loop-escape`.
/// Runs strictly on host-side committed token IDs (zero GPU syncs), stays 100%
/// dormant on normal text and 3-row verbatim copies, and pulses the gated
/// `TOP16` attention-zeroing signal bus when an exact cycle locks in.
///
/// Tiered `--loop-break` strengths:
/// - `0`: loop-escape disabled
/// - `1`: L17 sparse MoE sensor only (`CycleEscape` dormant)
/// - `2` (default): L17 sensor + `CycleEscape` (`p <= 128`) -> `TOP16=0.0x`
/// - `3` (opt-in): wider `CycleEscape` (`p <= 512`, 2x verbatim repeats for
///   `129..=512`) + 2-step cycle-continuation token ban if the exact same
///   period re-triggers consecutively (meaning `TOP16=0.0x` alone did not break it)
#[derive(Clone, Debug)]
pub(crate) struct CycleEscape {
    ring: [u32; CYCLE_RING],
    head: usize,
    len: usize,
    cooldown: u32,
    armed: bool,
    last_trigger_period: usize,
    tokens_since_trigger: u32,
    consecutive_same_cycle: u32,
    ban_steps_left: u8,
    pub(crate) triggers: u32,
    pub(crate) escalated_bans: u32,
}

impl Default for CycleEscape {
    fn default() -> Self {
        Self {
            ring: [0; CYCLE_RING],
            head: 0,
            len: 0,
            cooldown: 0,
            armed: false,
            last_trigger_period: 0,
            tokens_since_trigger: u32::MAX,
            consecutive_same_cycle: 0,
            ban_steps_left: 0,
            triggers: 0,
            escalated_bans: 0,
        }
    }
}

impl CycleEscape {
    pub(crate) fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.cooldown = 0;
        self.armed = false;
        self.last_trigger_period = 0;
        self.tokens_since_trigger = u32::MAX;
        self.consecutive_same_cycle = 0;
        self.ban_steps_left = 0;
        self.triggers = 0;
        self.escalated_bans = 0;
    }

    #[cfg(test)]
    pub(crate) fn observe(&mut self, token: u32) {
        self.observe_with_strength(token, 2);
    }

    pub(crate) fn observe_with_strength(&mut self, token: u32, strength: u8) {
        if strength < 2 {
            return;
        }
        self.ring[self.head] = token;
        self.head = (self.head + 1) & CYCLE_MASK;
        if self.len < CYCLE_RING {
            self.len += 1;
        }
        self.tokens_since_trigger = self.tokens_since_trigger.saturating_add(1);
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }
        let last = token;
        let max_p = if strength >= 3 { 512 } else { 128 };
        for p in 1..=max_p {
            let (min_reps, min_span) = if p <= 8 {
                (6, 18)
            } else if p <= 32 {
                (4, 36)
            } else if p <= 128 {
                (3, 99)
            } else {
                // Opt-in level 3 long-period table/enumeration cycles (258..1024
                // consecutive verbatim identical tokens).
                (2, 258)
            };
            let need = (p * min_reps).max(min_span);
            if self.len < need {
                continue;
            }
            // Fast-reject on the newest token before scanning the full period.
            if self.ring[(self.head + CYCLE_RING - 1 - p) & CYCLE_MASK] != last {
                continue;
            }
            let mut matched = true;
            for i in 1..(need - p) {
                let a = self.ring[(self.head + CYCLE_RING - 1 - i) & CYCLE_MASK];
                let b = self.ring[(self.head + CYCLE_RING - 1 - i - p) & CYCLE_MASK];
                if a != b {
                    matched = false;
                    break;
                }
            }
            if matched {
                let same_window = (p as u32 * 4).max(64);
                if self.last_trigger_period == p && self.tokens_since_trigger <= same_window {
                    self.consecutive_same_cycle = self.consecutive_same_cycle.saturating_add(1);
                } else {
                    self.consecutive_same_cycle = 1;
                }
                self.last_trigger_period = p;
                self.tokens_since_trigger = 0;
                self.armed = true;
                self.cooldown = 20;
                self.triggers += 1;
                if strength >= 3 && self.consecutive_same_cycle >= 2 {
                    self.ban_steps_left = 2;
                }
                return;
            }
        }
    }

    pub(crate) fn take_armed(&mut self) -> bool {
        std::mem::take(&mut self.armed)
    }

    /// Returns the predicted next verbatim cycle token to ban on an opt-in
    /// level-3 escalated scalar step, or `None` when dormant (always `None` at strength <= 2).
    pub(crate) fn take_banned_token(&mut self) -> Option<u32> {
        if self.ban_steps_left == 0 || self.last_trigger_period == 0 || self.len < self.last_trigger_period {
            return None;
        }
        self.ban_steps_left -= 1;
        self.escalated_bans = self.escalated_bans.saturating_add(1);
        Some(self.ring[(self.head + CYCLE_RING - self.last_trigger_period) & CYCLE_MASK])
    }
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
pub(crate) struct SignalState {
    values: Buffer<f32>,
    sensor_triggers: Buffer<u32>,
    actuator_fires: Buffer<u32>,
    pub(crate) writer_diag: Option<super::WriterDiag>,
    pub(crate) cycle: CycleEscape,
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
impl SignalState {
    pub(crate) const BASE_BYTES: usize = MAX_SLOTS * (size_of::<f32>() + 2 * size_of::<u32>());

    /// The writer diagnostic pair is charged only when writers are installed.
    pub(crate) const WRITER_BYTES: usize = 4 * size_of::<u32>() + 2 * size_of::<f32>();

    pub(crate) fn new(stream: &Arc<Stream>, writer_diag: bool) -> Result<Self> {
        let writer_diag = if writer_diag {
            Some(super::WriterDiag {
                counts: stream.alloc_zeros(4)?,
                amps: stream.alloc_zeros(2)?,
            })
        } else {
            None
        };
        Ok(Self {
            values: stream.alloc_zeros(MAX_SLOTS)?,
            sensor_triggers: stream.alloc_zeros(MAX_SLOTS)?,
            actuator_fires: stream.alloc_zeros(MAX_SLOTS)?,
            writer_diag,
            cycle: CycleEscape::default(),
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        Self::BASE_BYTES + self.writer_diag.as_ref().map_or(0, |_| Self::WRITER_BYTES)
    }
}

impl SignalBus {
    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn has_state(&self) -> bool {
        !(self.signal_slots.is_empty() && self.sensor_slots.is_empty() && self.actuator_slots.is_empty())
    }

    /// Device address of the `MAX_SLOTS` signal values when the plan installed any signal.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn values_address(&self, stream: &Arc<Stream>) -> Option<u64> {
        if !self.has_state() {
            return None;
        }
        let (pointer, _guard) = self.values.device_ptr(stream);
        Some(crate::driver::address(pointer) as u64)
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn swap_state(&mut self, state: &mut SignalState) {
        std::mem::swap(&mut self.values, &mut state.values);
        std::mem::swap(&mut self.sensor_triggers, &mut state.sensor_triggers);
        std::mem::swap(&mut self.actuator_fires, &mut state.actuator_fires);
    }

    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        Ok(Self {
            signal_slots: BTreeMap::new(),
            sensor_slots: BTreeMap::new(),
            actuator_slots: BTreeMap::new(),
            values: stream.alloc_zeros(MAX_SLOTS)?,
            sensor_triggers: stream.alloc_zeros(MAX_SLOTS)?,
            actuator_fires: stream.alloc_zeros(MAX_SLOTS)?,
        })
    }

    pub fn clear_registry(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.signal_slots.clear();
        self.sensor_slots.clear();
        self.actuator_slots.clear();
        self.reset(stream)
    }

    pub fn intern_signal(&mut self, name: &str) -> Result<u32> {
        if let Some(&id) = self.signal_slots.get(name) {
            return Ok(id);
        }
        let id = self.signal_slots.len();
        if id >= MAX_SLOTS {
            return Err(crate::ImplantGpuError::SignalBusFull {
                kind: "signal",
                limit: MAX_SLOTS,
            }
            .into());
        }
        self.signal_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    pub fn intern_sensor(&mut self, name: &str) -> Result<u32> {
        if let Some(&id) = self.sensor_slots.get(name) {
            return Ok(id);
        }
        let id = self.sensor_slots.len();
        if id >= MAX_SLOTS {
            return Err(crate::ImplantGpuError::SignalBusFull {
                kind: "sensor",
                limit: MAX_SLOTS,
            }
            .into());
        }
        self.sensor_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    pub fn intern_actuator(&mut self, name: &str) -> Result<u32> {
        if let Some(&id) = self.actuator_slots.get(name) {
            return Ok(id);
        }
        let id = self.actuator_slots.len();
        if id >= MAX_SLOTS {
            return Err(crate::ImplantGpuError::SignalBusFull {
                kind: "actuator",
                limit: MAX_SLOTS,
            }
            .into());
        }
        self.actuator_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    pub fn reset(&mut self, stream: &Arc<Stream>) -> Result<()> {
        stream.memset_zeros(&mut self.values)?;
        stream.memset_zeros(&mut self.sensor_triggers)?;
        stream.memset_zeros(&mut self.actuator_fires)?;
        Ok(())
    }

    pub fn write_signal(&mut self, stream: &Arc<Stream>, slot: u32, value: f32) -> Result<()> {
        let idx = slot as usize;
        if idx < MAX_SLOTS {
            stream.memcpy_htod(&[value], &mut self.values.slice_mut(idx..idx + 1))?;
        }
        Ok(())
    }

    pub fn snapshot(
        &self,
        stream: &Arc<Stream>,
    ) -> Result<Snapshot> {
        let mut vals = vec![0.0f32; MAX_SLOTS];
        let mut strig = vec![0u32; MAX_SLOTS];
        let mut afires = vec![0u32; MAX_SLOTS];
        if !self.signal_slots.is_empty() {
            stream.memcpy_dtoh(&self.values, &mut vals)?;
        }
        if !self.sensor_slots.is_empty() {
            stream.memcpy_dtoh(&self.sensor_triggers, &mut strig)?;
        }
        if !self.actuator_slots.is_empty() {
            stream.memcpy_dtoh(&self.actuator_fires, &mut afires)?;
        }
        let signals = self
            .signal_slots
            .iter()
            .map(|(k, &id)| (k.clone(), vals[id as usize]))
            .collect();
        let sensors = self
            .sensor_slots
            .iter()
            .map(|(k, &id)| (k.clone(), strig[id as usize]))
            .collect();
        let actuators = self
            .actuator_slots
            .iter()
            .map(|(k, &id)| (k.clone(), afires[id as usize]))
            .collect();
        Ok((signals, sensors, actuators))
    }
}

#[cfg(test)]
mod tests {
    use super::CycleEscape;

    #[test]
    fn cycle_escape_ignores_three_row_copy_and_catches_six_rep_period_four() {
        let mut det = CycleEscape::default();
        // 3-row verbatim JSON copy: must stay dormant.
        for _ in 0..3 {
            for tok in [10, 20, 30, 40, 50] {
                det.observe(tok);
                assert!(!det.take_armed());
            }
        }
        assert_eq!(det.triggers, 0);

        // Period-4 token loop ("k=l=?"): 5 reps = 20 tok -> dormant; 6th rep = 24 tok -> fires.
        det.reset();
        for rep in 0..6 {
            for (j, tok) in [100, 200, 300, 400].into_iter().enumerate() {
                det.observe(tok);
                let fired = det.take_armed();
                if rep == 5 && j == 3 {
                    assert!(fired, "expected trigger on 6th period-4 repeat");
                } else {
                    assert!(!fired, "unexpected early trigger at rep={rep} j={j}");
                }
            }
        }
        assert_eq!(det.triggers, 1);
        // Cooldown prevents re-triggering during the 16-step EMA decay window.
        for _ in 0..4 {
            for tok in [100, 200, 300, 400] {
                det.observe(tok);
                assert!(!det.take_armed());
            }
        }
    }

    #[test]
    fn cycle_escape_catches_four_rep_sentence_loop() {
        let mut det = CycleEscape::default();
        let sentence: [u32; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        for rep in 0..4 {
            for (j, tok) in sentence.into_iter().enumerate() {
                det.observe(tok);
                let fired = det.take_armed();
                if rep == 3 && j == 14 {
                    assert!(fired, "expected trigger on 4th period-15 repeat");
                } else {
                    assert!(!fired);
                }
            }
        }
        assert_eq!(det.triggers, 1);
    }

    #[test]
    fn cycle_escape_catches_three_rep_period_sixty_bullet_loop() {
        let mut det = CycleEscape::default();
        let unit: Vec<u32> = (1000..1060).collect();
        for rep in 0..3 {
            for (j, &tok) in unit.iter().enumerate() {
                det.observe(tok);
                let fired = det.take_armed();
                if rep == 2 && j == 59 {
                    assert!(fired, "expected trigger on 3rd period-60 repeat");
                } else {
                    assert!(!fired);
                }
            }
        }
        assert_eq!(det.triggers, 1);
    }

    #[test]
    fn cycle_escape_tiered_strength_dormancy_and_level3_escalation() {
        // Strength 1: CycleEscape stays completely dormant even on 40x "Sole." loop.
        let mut s1 = CycleEscape::default();
        for _ in 0..40 {
            s1.observe_with_strength(501, 1);
            s1.observe_with_strength(502, 1);
            assert!(!s1.take_armed());
            assert_eq!(s1.take_banned_token(), None);
        }
        assert_eq!(s1.triggers, 0);

        // Strength 2 (default): triggers TOP16 pulse repeatedly on stuck "Sole." loop,
        // but NEVER bans tokens.
        let mut s2 = CycleEscape::default();
        for _ in 0..40 {
            for tok in [501, 502] {
                s2.observe_with_strength(tok, 2);
                let _ = s2.take_armed();
                assert_eq!(s2.take_banned_token(), None);
            }
        }
        assert!(s2.triggers >= 2);
        assert_eq!(s2.escalated_bans, 0);

        // Strength 3 (opt-in): 1st trigger uses TOP16 only (no ban); 2nd consecutive
        // trigger on the same period escalates to a 2-step ban of the exact predicted
        // next cycle token (if last observed was 501, next in [501, 502] is 502).
        let mut s3 = CycleEscape::default();
        let mut first_trigger_bans = 0;
        let mut second_trigger_banned = Vec::new();
        for _ in 0..30 {
            for tok in [501, 502] {
                s3.observe_with_strength(tok, 3);
                if s3.take_armed() {
                    if s3.triggers == 1 {
                        if s3.take_banned_token().is_some() {
                            first_trigger_bans += 1;
                        }
                    } else if s3.triggers == 2 {
                        let expected_next = if tok == 501 { 502 } else { 501 };
                        let b1 = s3.take_banned_token();
                        assert_eq!(b1, Some(expected_next));
                        // After emitting a different token, step 2 bans the next cycle slot.
                        s3.observe_with_strength(999, 3);
                        let b2 = s3.take_banned_token();
                        assert_eq!(b2, Some(tok));
                        assert_eq!(s3.take_banned_token(), None);
                        second_trigger_banned.extend([b1.unwrap(), b2.unwrap()]);
                    }
                }
            }
        }
        assert_eq!(first_trigger_bans, 0, "1st trigger must not ban tokens");
        assert!(s3.triggers >= 2);
        assert_eq!(second_trigger_banned.len(), 2);

        // Dormancy at strength 3 on structured repetition (4-row table with varied cells).
        let mut table = CycleEscape::default();
        for row in 0..4u32 {
            for tok in [10, 11, 12, 100 + row, 13, 14, 200 + row, 15] {
                table.observe_with_strength(tok, 3);
                assert!(!table.take_armed());
                assert_eq!(table.take_banned_token(), None);
            }
        }
        assert_eq!(table.triggers, 0);
        assert_eq!(table.escalated_bans, 0);
    }

    #[test]
    fn cycle_escape_level3_catches_long_period_260_cycle_while_level2_stays_at_128() {
        let unit: Vec<u32> = (2000..2260).collect();

        // Strength 2 (default) stays capped at p <= 128.
        let mut s2 = CycleEscape::default();
        for _ in 0..3 {
            for &tok in &unit {
                s2.observe_with_strength(tok, 2);
                assert!(!s2.take_armed());
                assert_eq!(s2.take_banned_token(), None);
            }
        }
        assert_eq!(s2.triggers, 0);

        // Strength 3 stays dormant if the 2nd pass has even one differing token.
        let mut varied = CycleEscape::default();
        for &tok in &unit {
            varied.observe_with_strength(tok, 3);
            assert!(!varied.take_armed());
        }
        for (idx, &tok) in unit.iter().enumerate() {
            let t = if idx == 130 { 99999 } else { tok };
            varied.observe_with_strength(t, 3);
            assert!(!varied.take_armed());
        }
        assert_eq!(varied.triggers, 0);

        // Strength 3 triggers on the 2nd verbatim pass (TOP16 only), then escalates
        // to a 2-step cycle-continuation ban if it persists past the 20-token cooldown.
        let mut s3 = CycleEscape::default();
        let mut escalated = false;
        for rep in 0..3 {
            for (j, &tok) in unit.iter().enumerate() {
                s3.observe_with_strength(tok, 3);
                if s3.take_armed() {
                    if s3.triggers == 1 {
                        assert_eq!((rep, j), (1, 259), "expected 1st trigger at end of 2nd pass");
                        assert_eq!(s3.take_banned_token(), None);
                    } else if s3.triggers == 2 {
                        let expected_next = unit[(j + 1) % unit.len()];
                        assert_eq!(s3.take_banned_token(), Some(expected_next));
                        escalated = true;
                        break;
                    }
                }
            }
            if escalated {
                break;
            }
        }
        assert!(escalated, "expected level-3 escalation on persistent p=260 cycle");
    }
}
