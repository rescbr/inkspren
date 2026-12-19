//! Per-request state for the serial GPU owner. A swap moves owners, not their contents.
use crate::cache::pager::Pager;
use crate::device::SequenceBuffers;
use crate::model::{NCH, N_SLOT};
use crate::{Engine, Geometry, Session, Stats};
use crate::Result;

pub(crate) struct Live {
    pub(super) cache: Geometry,
    pub(crate) pager: Option<Pager>,
    pub(super) buffers: SequenceBuffers,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) draft: Option<crate::draft::DraftRuntime>,
    pub(super) draft_charge: usize,
    pub pos: usize,
    pub pending: Option<u32>,
    pub stats: Stats,
}

/// Token tape entries a live sequence allocates at once on the ROCm IQ3 backend.
const TAPE_PREALLOC: usize = 64 * 1024;

/// `INKSPREN_KV_PRESIZE` (default 1024 rows, `0` off): rows of KV a live sequence is allocated
/// for at admission when prompt + max_tokens fits. A growth of a KV bank drains both shards
/// and retires the request's segment graphs, which are then captured again (~20 ms each) while
/// the GPUs idle; a 600-token generation grows four times (64 -> 128 -> 192 -> 256 -> 320).
/// Costs about 96 KiB per row per shard against the on-demand sizing.
fn kv_presize_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    let default = 1024;
    #[cfg(not(all(feature = "rocm", feature = "iq3")))]
    let default = 0;
    *ROWS.get_or_init(|| {
        std::env::var_os("INKSPREN_KV_PRESIZE")
            .and_then(|value| value.into_string().ok()?.trim().parse::<usize>().ok())
            .unwrap_or(default)
    })
}

impl Live {
    pub(crate) fn whole_b1_replays(&self) -> u64 {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        return self.buffers.whole.replays;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        0
    }

    pub(crate) fn graph_count(&self) -> usize {
        self.buffers.graph_count()
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn draft_counts(&self) -> Option<(&'static str, u64, u64)> {
        self.draft.as_ref().map(crate::draft::DraftRuntime::counts)
    }

    pub(crate) fn draft_bytes(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.draft.is_none() {
            return 0;
        }
        self.draft_charge
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.pager.as_ref().is_some_and(|pager| pager.wht.is_some())
    }

    pub(crate) fn total_bytes(&self) -> usize {
        let (device, host) = self.bytes();
        device + host
    }

    /// `(shard 0, host)` device bytes; a split request holds the same again on shard 1
    /// (`all_device_bytes`).
    pub(crate) fn bytes(&self) -> (usize, usize) {
        let (device, host) = self.pager.as_ref().map_or((0, 0), |pager| {
            (
                pager.allocated_device_bytes(),
                pager.serving_host_bytes(),
            )
        });
        (self.buffers.bytes() + device + self.draft_bytes(), host)
    }

    /// Sum of `bytes` over every shard of a pipeline split.
    pub(crate) fn all_device_bytes(&self) -> usize {
        let (device, _) = self.bytes();
        device + self.buffers.all_bytes() - self.buffers.bytes()
            + if self.buffers.replica.is_some() { self.draft_bytes() } else { 0 }
    }
}

impl Engine {
    pub(crate) fn draft_charge(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(source) = &self.draft_source {
            return source.charge();
        }
        0
    }

    fn live_geometry(&self, extent: usize) -> Geometry {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if !self.pager_policy.auto_sparse && self.pager_policy.kv4.is_none() && self.draft_charge() != 0 {
            return self.cache.private_tail_geometry(extent);
        }
        self.cache.initial_sequence(extent)
    }

    /// Rows a dense, drafter-less live sequence with `prompt` input tokens and at most
    /// `max_tokens` outputs is allocated for: everything it can reach (as the growth policy
    /// would size it) under `kv_presize_rows`, else the prompt alone (`None` = on demand).
    fn presized_rows(&self, prompt: usize, max_tokens: usize) -> Option<usize> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let dense = !self.pager_policy.auto_sparse && self.pager_policy.kv4.is_none() && self.draft_charge() == 0;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let dense = false;
        let limit = kv_presize_rows();
        let required = prompt.saturating_add(max_tokens).saturating_add(1);
        (dense && limit > 0 && required <= limit && required > prompt).then(|| {
            required.saturating_add(required / 16).next_multiple_of(64)
        })
    }

    /// Extent to charge and allocate a live sequence for.
    pub(crate) fn live_extent(&self, prompt: usize, max_tokens: usize) -> usize {
        self.presized_rows(prompt, max_tokens).unwrap_or(prompt)
    }

    /// `live_extent` also reserves the full-attention bank up front (`live_extent` alone
    /// keeps the on-demand sizing of the full bank, as a prefill does).
    pub(crate) fn new_live_sized(&self, prompt: usize, max_tokens: usize) -> Result<Live> {
        match self.presized_rows(prompt, max_tokens) {
            Some(rows) => self.new_live_geometry(rows, Some(rows)),
            None => self.new_live(prompt),
        }
    }

    pub(crate) fn sequence_charge(&self, extent: usize, draft_bytes: usize) -> usize {
        self.cache.sequence_charge(extent, self.position_limit())
            + N_SLOT * NCH * 3 * size_of::<f32>()
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
            + self.device.sequence_detector_bytes()
            + draft_bytes
    }

    pub(crate) fn live_device_minimum(&self, extent: usize) -> usize {
        self.live_geometry(extent)
            .allocation()
            .iter()
            .sum::<usize>()
            * size_of::<u16>()
            + self.device.sequence_fixed_bytes(self.tape_len(extent))
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
            + self.draft_charge()
    }

    /// Token tape entries of a live sequence: `extent + 1`, or the smaller of the position
    /// limit and `TAPE_PREALLOC` where segment graphs bake the tape (ROCm IQ3). A growth of
    /// the tape drains both shards and retires the request's graphs, which then have to be
    /// captured again (about 20 ms each) while the GPUs idle; up to 256 KiB per request
    /// removes every such growth for generations under 64K tokens.
    fn tape_len(&self, extent: usize) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let full = self.position_limit().min(TAPE_PREALLOC);
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let full = extent + 1;
        full.max(extent + 1)
    }

    pub(crate) fn new_live(&self, extent: usize) -> Result<Live> {
        self.new_live_geometry(extent, None)
    }

    /// `full`: a `Some` capacity for the full-attention bank from the start (a presized
    /// sequence); `None` sizes both banks as a prefill would, on demand.
    fn new_live_geometry(&self, extent: usize, full: Option<usize>) -> Result<Live> {
        let draft_charge = self.draft_charge();
        let cache = match full {
            Some(full) => self.cache.sequence_with_full(extent, full),
            None => self.live_geometry(extent),
        };
        let mut buffers = self.new_sequence(cache.allocation(), self.tape_len(extent))?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            buffers.whole.enabled = self.device.whole_decode.enabled;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft = if draft_charge != 0 {
            Some(self.draft_source.as_ref().unwrap().attach(self, &cache, &mut buffers)?)
        } else { None };
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let _ = &mut buffers;
        Ok(Live {
            cache,
            pager: None,
            buffers,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            draft,
            draft_charge,
            pos: 0,
            pending: None,
            stats: Stats::default(),
        })
    }

    pub(crate) fn with_live<T>(
        &mut self,
        live: &mut Live,
        eos: u32,
        operation: impl FnOnce(&mut Session<'_>) -> T,
    ) -> T {
        self.swap_live(live);
        let mut session = Session {
            engine: self,
            eos,
            pos: live.pos,
            pending: live.pending,
            stats: live.stats,
        };
        let result = operation(&mut session);
        live.pos = session.pos;
        live.pending = session.pending;
        live.stats = session.stats;
        self.swap_live(live);
        result
    }

    fn swap_live(&mut self, live: &mut Live) {
        self.swap_sequence(&mut live.buffers);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        std::mem::swap(&mut self.draft, &mut live.draft);
        std::mem::swap(&mut self.pager, &mut live.pager);
        std::mem::swap(&mut self.cache, &mut live.cache);
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Capacity {
    Available,
    Wait,
    TooLarge,
}

pub(crate) struct ActiveBudget {
    max_requests: usize,
    max_bytes: usize,
    pub active: usize,
    pub bytes: usize,
}

impl ActiveBudget {
    pub(crate) fn new(max_requests: usize, max_bytes: usize) -> Self {
        assert!(max_requests > 0 && max_bytes > 0);
        Self {
            max_requests,
            max_bytes,
            active: 0,
            bytes: 0,
        }
    }

    pub(crate) fn fits_empty(&self, charge: usize) -> bool {
        charge <= self.max_bytes
    }

    pub(crate) fn check(&self, charge: usize) -> Capacity {
        if self.active == 0 {
            Capacity::Available
        } else if self.active == self.max_requests
            || charge > self.max_bytes.saturating_sub(self.bytes)
        {
            Capacity::Wait
        } else {
            Capacity::Available
        }
    }

    pub(crate) fn acquire(&mut self, charge: usize) {
        assert_eq!(self.check(charge), Capacity::Available);
        self.active += 1;
        self.bytes += charge;
    }

    pub(crate) fn limit_with_others(&self, charge: usize) -> Option<usize> {
        (self.active > 1).then(|| self.max_bytes.saturating_sub(self.bytes - charge))
    }

    pub(crate) fn resize(&mut self, old: usize, next: usize) -> bool {
        let others = self.bytes - old;
        if next > old && self.active > 1 && next > self.max_bytes.saturating_sub(others) {
            return false;
        }
        self.bytes = others + next;
        true
    }

    pub(crate) fn release(&mut self, charge: usize) {
        self.active -= 1;
        self.bytes -= charge;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_is_charged_without_using_the_requested_output_ceiling() {
        let mut budget = ActiveBudget::new(3, 100);
        budget.acquire(40);
        budget.acquire(40);
        assert!(budget.resize(40, 60));
        assert!(!budget.resize(60, 61));
        assert_eq!(budget.bytes, 100);
        budget.release(40);
        assert!(budget.resize(60, 101));
        assert_eq!(budget.check(1), Capacity::Wait);
        assert!(budget.resize(101, 90));
        assert_eq!(budget.check(10), Capacity::Available);
    }

    #[test]
    fn packed_growth_limit_excludes_the_incumbents_original_reservation() {
        let mut budget = ActiveBudget::new(3, 100);
        budget.acquire(70);
        assert_eq!(budget.limit_with_others(70), None);
        budget.acquire(20);
        assert_eq!(budget.limit_with_others(70), Some(80));
        assert!(budget.resize(70, 35));
        assert_eq!(budget.limit_with_others(35), Some(80));
        assert_eq!(budget.check(45), Capacity::Available);
    }

    #[test]
    fn count_and_bytes_are_independent_and_failures_do_not_charge() {
        let mut budget = ActiveBudget::new(4, 100);
        budget.acquire(101);
        assert_eq!(budget.check(1), Capacity::Wait);
        budget.release(101);
        for bytes in [10, 20, 30] {
            budget.acquire(bytes);
        }
        assert_eq!(budget.check(41), Capacity::Wait);
        assert_eq!((budget.active, budget.bytes), (3, 60));
        budget.acquire(39);
        assert_eq!(budget.check(1), Capacity::Wait);
        budget.release(20);
        budget.acquire(21);
        assert_eq!(budget.check(1), Capacity::Wait);
        for bytes in [10, 30, 39, 21] {
            budget.release(bytes);
        }
        assert_eq!((budget.active, budget.bytes), (0, 0));
        assert_eq!(budget.check(100), Capacity::Available);
    }
}
