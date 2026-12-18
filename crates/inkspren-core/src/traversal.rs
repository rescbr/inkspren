pub const N_PHYS: usize = 24;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const N_PASS: usize = 3;
pub const BLOCK: usize = 6;
pub const N_SLOT: usize = N_PHYS + (N_PASS - 1) * (LOOP_END - LOOP_START);
/// First physical layer of the second pipeline shard; layers below it belong to shard 0.
pub const SPLIT_LAYER: usize = LOOP_START + BLOCK;

/// Shard that owns `layer`'s weights and runs its visits.
pub fn shard_of(layer: usize) -> usize {
    (layer >= SPLIT_LAYER) as usize
}

use arrayvec::ArrayVec;

/// Residual block starts of one traversal: the prelude, two per loop pass and the coda.
pub type Blocks = ArrayVec<usize, 6>;

pub fn physical_layer(slot: usize) -> usize {
    if slot < N_PHYS {
        slot
    } else {
        LOOP_START + (slot - N_PHYS) % (LOOP_END - LOOP_START)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub slot: usize,
}

fn loop_visits(pass: usize) -> impl Iterator<Item = Visit> {
    let first = if pass == 0 {
        LOOP_START
    } else {
        N_PHYS + (pass - 1) * (LOOP_END - LOOP_START)
    };
    (LOOP_START..LOOP_END)
        .enumerate()
        .map(move |(offset, layer)| Visit {
            layer,
            slot: first + offset,
        })
}

pub fn execution_slots() -> impl Iterator<Item = usize> {
    (0..LOOP_START)
        .chain((0..N_PASS).flat_map(loop_visits).map(|v| v.slot))
        .chain(LOOP_END..N_PHYS)
}

/// The `index`-th visit of a forward (`0..N_SLOT`): the prelude, three loop passes, the coda.
pub fn visit_at(index: usize) -> Visit {
    if index < LOOP_START {
        Visit { layer: index, slot: index }
    } else if index < N_SLOT - LOOP_START {
        let offset = index - LOOP_START;
        Visit {
            layer: LOOP_START + offset % (LOOP_END - LOOP_START),
            slot: loop_visits(offset / (LOOP_END - LOOP_START))
                .nth(offset % (LOOP_END - LOOP_START))
                .expect("loop visit")
                .slot,
        }
    } else {
        let layer = LOOP_END + index - (N_SLOT - LOOP_START);
        Visit { layer, slot: layer }
    }
}

/// The visits of one forward, in execution order.
pub fn visits() -> impl Iterator<Item = Visit> {
    (0..N_SLOT).map(visit_at)
}

/// Resumable twin of [`execute`]: hands out the inputs of each next visit and takes its
/// output, so a scheduler can run the visits of one forward in several segments.
#[derive(Clone)]
pub struct Cursor {
    current: usize,
    blocks: Blocks,
    prelude: usize,
    prelude_blocks: Blocks,
    message: Option<(usize, usize)>,
    pin: [usize; 3],
    pinned_len: usize,
    next: usize,
}

impl Default for Cursor {
    fn default() -> Self {
        Self::new()
    }
}

impl Cursor {
    pub fn new() -> Self {
        Self {
            current: 0,
            blocks: Blocks::new(),
            prelude: 0,
            prelude_blocks: Blocks::new(),
            message: None,
            pin: [0; 3],
            pinned_len: 0,
            next: 0,
        }
    }

    /// Index of the next visit (`0..N_SLOT`); the forward is complete at
    /// `N_SLOT`.
    pub fn next(&self) -> usize {
        self.next
    }

    /// Inputs of the next visit: `(current, blocks, message, pinned)`; `visit` must be that
    /// visit. Entering a loop pass restores the prelude exit of the forward.
    pub fn enter(&mut self, visit: Visit) -> (usize, &mut Blocks, Option<(usize, usize)>, &[usize]) {
        debug_assert_eq!(visit, visit_at(self.next));
        if self.next == LOOP_START {
            self.prelude = self.current;
            self.prelude_blocks.clone_from(&self.blocks);
        }
        let loop_start = (LOOP_START..N_SLOT - LOOP_START).contains(&self.next) && (self.next - LOOP_START) % (LOOP_END - LOOP_START) == 0;
        if loop_start {
            if self.message.is_some() {
                self.current = self.prelude;
                self.blocks.clone_from(&self.prelude_blocks);
            }
            match self.message {
                Some((first, last)) => {
                    self.pin = [self.prelude, first, last];
                    self.pinned_len = 3;
                }
                None => {
                    self.pin[0] = self.prelude;
                    self.pinned_len = 1;
                }
            }
        }
        // The loop passes carry the previous pass's message; prelude and coda do not.
        let message = ((LOOP_START..N_SLOT - LOOP_START).contains(&self.next)).then_some(self.message).flatten();
        let pinned = &self.pin[..self.pinned_len];
        (self.current, &mut self.blocks, message, pinned)
    }

    /// `(current, blocks)` of a completed forward, as [`execute`] returns them.
    pub fn finish(self) -> (usize, Blocks) {
        debug_assert_eq!(self.next, N_SLOT);
        (self.current, self.blocks)
    }

    /// Output of the visit just entered; closes its loop pass when it was the last visit.
    pub fn leave(&mut self, out: usize) {
        self.current = out;
        self.next += 1;
        if [LOOP_END, 2 * LOOP_END - LOOP_START, N_SLOT - LOOP_START].contains(&self.next) {
            self.message = Some((self.blocks[self.prelude_blocks.len() + 1], self.current));
        }
    }
}

pub fn execute<E>(
    mut dispatch: impl FnMut(
        Visit,
        usize,
        &mut Blocks,
        Option<(usize, usize)>,
        &[usize],
    ) -> Result<usize, E>,
) -> Result<(usize, Blocks), E> {
    let mut cursor = Cursor::new();
    for visit in visits() {
        let (current, blocks, message, pinned) = cursor.enter(visit);
        let out = dispatch(visit, current, blocks, message, pinned)?;
        cursor.leave(out);
    }
    Ok((cursor.current, cursor.blocks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[test]
    fn traversal_keeps_cache_identity_and_previous_pass_messages() {
        let mut slots = Vec::new();
        let mut pass_entries = Vec::new();
        let (last, blocks) = execute(|visit, input, blocks, message, pinned| {
            assert_eq!(visit.layer, physical_layer(visit.slot));
            slots.push(visit.slot);
            if visit.layer == LOOP_START {
                pass_entries.push((input, blocks.to_vec(), message, pinned.to_vec()));
            }
            if visit.layer % BLOCK == 0 {
                blocks.push(input);
            }
            Ok::<_, Infallible>(100 + visit.slot)
        })
        .unwrap();
        assert_eq!(
            slots,
            (0..18).chain(24..48).chain(18..24).collect::<Vec<_>>()
        );
        assert_eq!(slots, execution_slots().collect::<Vec<_>>());
        assert_eq!(
            pass_entries,
            [
                (105, vec![0], None, vec![105]),
                (105, vec![0], Some((111, 117)), vec![105, 111, 117]),
                (105, vec![0], Some((129, 135)), vec![105, 129, 135]),
            ]
        );
        assert_eq!((last, blocks.as_slice()), (123, &[0, 105, 141, 147][..]));
    }

    type Seen = (Visit, usize, Vec<usize>, Option<(usize, usize)>, Vec<usize>);

    fn record(
        visit: Visit,
        input: usize,
        blocks: &mut Blocks,
        message: Option<(usize, usize)>,
        pinned: &[usize],
        log: &mut Vec<Seen>,
    ) -> usize {
        log.push((visit, input, blocks.to_vec(), message, pinned.to_vec()));
        if visit.layer % BLOCK == 0 {
            blocks.push(input);
        }
        100 + visit.slot
    }

    #[test]
    fn segmented_walk_sees_the_inputs_of_the_plain_traversal() {
        // The inputs of `execute`, against the same visits run through a `Cursor` that is
        // kept across segments of 12, 6, 6, 6, 6, 6, 6 visits (the two shards' six segments).
        let mut plain = Vec::new();
        let plain_end = execute(|visit, input, blocks, message, pinned| {
            Ok::<_, Infallible>(record(visit, input, blocks, message, pinned, &mut plain))
        })
        .unwrap();
        let mut cursor = Cursor::new();
        let mut segmented = Vec::new();
        for len in [12, 6, 6, 6, 6, 6, 6] {
            for _ in 0..len {
                let visit = visit_at(cursor.next());
                let (input, blocks, message, pinned) = cursor.enter(visit);
                let out = record(visit, input, blocks, message, pinned, &mut segmented);
                cursor.leave(out);
            }
        }
        assert!(plain[..LOOP_START].iter().chain(&plain[N_SLOT - LOOP_START..]).all(|seen| seen.3.is_none()));
        assert!(plain[LOOP_START..N_SLOT - LOOP_START].iter().all(|seen| seen.4.len() >= 1));
        assert_eq!(plain.len(), segmented.len(), "visit count");
        for (index, (plain, segmented)) in plain.iter().zip(&segmented).enumerate() {
            assert_eq!(plain, segmented, "visit {index}");
        }
        assert_eq!((cursor.current, cursor.blocks.as_slice()), (plain_end.0, plain_end.1.as_slice()));
        assert_eq!(cursor.next(), N_SLOT);
        assert_eq!(visits().count(), N_SLOT);
    }

    #[test]
    fn shards_own_balanced_halves_with_six_segments() {
        let mut visits = [0usize; 2];
        let mut segments = Vec::new();
        let mut previous = None;
        execute(|visit, _input, _blocks, _msg, _pinned| {
            let shard = shard_of(visit.layer);
            visits[shard] += 1;
            if visit.layer % BLOCK == 0 {
                _blocks.push(_input);
            }
            if previous != Some(shard) {
                segments.push((shard, visit.slot));
            }
            previous = Some(shard);
            Ok::<_, Infallible>(0)
        })
        .unwrap();
        assert_eq!(visits, [24, 24]);
        assert_eq!(
            segments,
            [(0, 0), (1, 12), (0, 24), (1, 30), (0, 36), (1, 42)]
        );
        assert_eq!((0..N_PHYS).map(shard_of).filter(|&s| s == 0).count(), 12);
        assert!(execution_slots().map(physical_layer).all(|layer| {
            shard_of(layer) == usize::from(!(0..SPLIT_LAYER).contains(&layer))
        }));
    }
}
