//! `INKSPREN_TRACE_STEP=1`: host wall µs of every phase of a decode step, one stderr line
//! per step. `=2` also records a timing event on each shard's stream at every phase
//! boundary and prints the GPU-busy µs per phase per shard (a shard idle between two
//! boundaries shows the host wall, since its event completes at once). The step waits for
//! both streams before printing, so level 2 runs are slower than production: read ratios.

use crate::driver::{Event, Stream};
use std::sync::Arc;
use std::time::Instant;

/// 0 = off. Read once per process.
pub(crate) fn level() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let Some(raw) = std::env::var_os("INKSPREN_TRACE_STEP") else {
            return 0;
        };
        match raw.to_string_lossy().trim() {
            "" | "0" | "off" | "false" | "no" => 0,
            "2" | "gpu" => 2,
            _ => 1,
        }
    })
}

struct Span {
    label: &'static str,
    host_us: f64,
    /// `(start, end)` per shard; an event is shared with the neighbouring span.
    gpu: [Option<(Arc<Event>, Arc<Event>)>; 2],
}

pub(crate) struct StepTrace {
    spans: Vec<Span>,
    /// Host time and per-shard events at the previous mark.
    marks: (Instant, [Option<Arc<Event>>; 2]),
    streams: [Option<Arc<Stream>>; 2],
}

impl StepTrace {
    /// Opens the trace of one step; `streams` are shard 0's and shard 1's (the head shard).
    pub(crate) fn new(streams: [Option<Arc<Stream>>; 2]) -> Self {
        Self { spans: Vec::new(), marks: (Instant::now(), [None, None]), streams }
    }

    fn event(stream: &Stream) -> Event {
        stream.record_event(Some(0)).expect("timing event")
    }

    fn mark(&mut self, label: &'static str) {
        let now = Instant::now();
        let events: [Option<Arc<Event>>; 2] = std::array::from_fn(|shard| {
            (level() >= 2)
                .then(|| self.streams[shard].as_ref().map(|s| Arc::new(Self::event(s))))
                .flatten()
        });
        let host_us = (now - self.marks.0).as_secs_f64() * 1e6;
        if level() >= 2 {
            self.spans.push(Span {
                label,
                host_us,
                gpu: std::array::from_fn(|shard| self.marks.1[shard].clone().zip(events[shard].clone())),
            });
        } else {
            self.spans.push(Span { label, host_us, gpu: [None, None] });
        }
        self.marks = (now, events);
    }

    /// Prints the per-phase line once both shard streams finished (trace runs only).
    pub(crate) fn report(self, pos: usize, width: usize, keep: usize) {
        let mut text = format!("[step-trace] pos={pos} width={width} keep={keep} | host us:");
        for span in &self.spans {
            text.push_str(&format!(" {}={:.0}", span.label, span.host_us));
        }
        if level() >= 2 {
            for shard in 0..2 {
                let mut line = String::new();
                for span in &self.spans {
                    let us = match &span.gpu[shard] {
                        Some((start, end)) => {
                            let stream = self.streams[shard].as_ref().unwrap();
                            let _ = stream.synchronize();
                            let _ = stream.context().bind_to_thread();
                            crate::driver::event_elapsed_ms(start, end).map_or(0.0, |ms| ms as f64 * 1e3)
                        }
                        None => 0.0,
                    };
                    line.push_str(&format!(" {}={us:.0}", span.label));
                }
                text.push_str(&format!(" | gpu{shard} us:{line}"));
            }
        }
        eprintln!("{text}");
    }
}

thread_local! {
    static CURRENT: std::cell::RefCell<Option<StepTrace>> = const { std::cell::RefCell::new(None) };
}

/// Arms the trace of the step in progress on this thread (`streams`: shard 0, shard 1).
pub(crate) fn begin(streams: [Option<Arc<Stream>>; 2]) {
    if level() != 0 {
        CURRENT.with_borrow_mut(|current| *current = Some(StepTrace::new(streams)));
    }
}

/// Closes the span of the current step that began at the previous mark under `label`;
/// a no-op without an armed trace.
pub(crate) fn mark(label: &'static str) {
    if level() != 0 {
        CURRENT.with_borrow_mut(|current| current.as_mut().expect("armed step trace").mark(label));
    }
}

/// Prints and disarms the trace of the current step, if armed.
pub(crate) fn report(pos: usize, width: usize, keep: usize) {
    if level() != 0 {
        CURRENT.with_borrow_mut(|current| current.take().expect("armed step trace").report(pos, width, keep));
    }
}
