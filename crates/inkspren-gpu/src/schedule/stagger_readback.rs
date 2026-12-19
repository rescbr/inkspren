//! Token readback tickets of a staggered round. The copy of a member's next token is queued
//! on shard 1 right behind that member's output-head block, with its own event; the host
//! then reads the token as soon as that one block ran, while later members' heads are still
//! queued on the same stream.
//!
//! `INKSPREN_TRACE_TICKETS` settles on the host clock when each copy really completes: the
//! stamps are µs since the round began, of the copy's enqueue, of the first poll that saw
//! its event complete and of `take`'s return. `wait` only stamps; `poll` also spins on every
//! pending ticket's event (the polling itself may change when the runtime hands the copies
//! over). The line is printed for the rounds of `INKSPREN_TRACE_STAGGER_ROUNDS`.

use crate::driver::{self, ReadBack, Stream};
use crate::Result;
use std::cell::RefCell;
use std::time::Instant;

struct Ticket {
    host: ReadBack<i32>,
    event: Option<driver::Event>,
    /// `(enqueued, seen complete by a poll, take returned)` on the host clock.
    stamps: [Option<Instant>; 3],
}

thread_local! {
    static TICKETS: RefCell<Vec<Option<Ticket>>> = const { RefCell::new(Vec::new()) };
    static STARTED: RefCell<Option<Instant>> = const { RefCell::new(None) };
    static SIDE: RefCell<Option<std::sync::Arc<Stream>>> = const { RefCell::new(None) };
}

/// A host-written value no token id can equal.
const SENTINEL: u32 = u32::MAX;

/// `INKSPREN_TICKET_MODE`: `event` (default) copies on shard 1's stream behind the member's
/// head and records an event; `memory` does the same copy without the event and the host
/// spins on the buffer (tells a late copy from a late event); `stream` runs the copy on a
/// second stream of shard 1 behind an event recorded after the head.
fn mode() -> u8 {
    thread_local! {
        static MODE: u8 = match std::env::var("INKSPREN_TICKET_MODE").as_deref() {
            Ok("memory") => 1,
            Ok("stream") => 2,
            _ => 0,
        };
    }
    MODE.with(|mode| *mode)
}

/// 0 off, 1 `wait`, 2 `poll`.
fn tracing() -> u8 {
    thread_local! {
        static LEVEL: u8 = match std::env::var("INKSPREN_TRACE_TICKETS").as_deref() {
            Ok("wait") => 1,
            Ok("poll") => 2,
            _ => 0,
        };
    }
    LEVEL.with(|level| *level)
}

/// Starts the host clock of a round's stamps at `started`.
pub(crate) fn begin(started: Instant) {
    if tracing() != 0 {
        // A ticket whose token was read is stamped again by its next enqueue; one queued
        // for a step that streams into this round keeps its (earlier) enqueue stamp.
        STARTED.with_borrow_mut(|clock| *clock = Some(started));
        TICKETS.with_borrow_mut(|tickets| {
            for ticket in tickets.iter_mut().flatten().filter(|ticket| ticket.stamps[2].is_some()) {
                ticket.stamps = [None; 3];
            }
        });
    }
}

/// Prints the stamps of the round's tickets, in replay order.
pub(crate) fn report(round: u64) {
    if tracing() == 0 {
        return;
    }
    let Some(started) = STARTED.with_borrow(|clock| *clock) else { return };
    if !super::stagger_trace::in_window(round) {
        return;
    }
    // Negative: queued before this round began (a step that streams into it).
    let us = |at: Option<Instant>| {
        at.map_or_else(|| "?".to_owned(), |at| {
            let (later, earlier) = if at >= started { (at, started) } else { (started, at) };
            format!("{}{:.0}", if at < started { "-" } else { "" }, later.duration_since(earlier).as_secs_f64() * 1e6)
        })
    };
    let line = TICKETS.with_borrow(|tickets| {
        let mut line = Vec::new();
        for (position, ticket) in tickets.iter().enumerate() {
            if let Some(ticket) = ticket.as_ref().filter(|ticket| ticket.stamps[0].is_some()) {
                line.push(format!("m{position} enq={} seen={} take={}", us(ticket.stamps[0]), us(ticket.stamps[1]), us(ticket.stamps[2])));
            }
        }
        line.join(" | ")
    });
    let replay = super::stagger_trace::host_us("replay").map_or_else(|| "?".to_owned(), |us| format!("{us:.0}"));
    eprintln!("[stagger-t] round={round} us since the round began (host clock): {line} | replay_enqueued_us={replay}");
}

/// Queues the copy of the token at device address `at` for the member at `position` of the
/// replay list, then the event the host waits for. Binds the thread to `stream`'s shard.
pub(crate) fn enqueue(stream: &Stream, position: usize, at: u64) -> Result<()> {
    driver::bind_stream_device(stream)?;
    TICKETS.with_borrow_mut(|tickets| {
        while tickets.len() <= position {
            tickets.push(None);
        }
        if tickets[position].is_none() {
            tickets[position] = Some(Ticket { host: driver::read_back::<i32>(stream, 1)?, event: None, stamps: [None; 3] });
        }
        let ticket = tickets[position].as_mut().expect("just set");
        let host = ticket.host.as_mut_ptr() as *mut u8;
        // SAFETY: four bytes of the ticket's own pinned buffer; the event below orders the
        // host's read behind the copy, and the host reads before re-queuing this ticket.
        unsafe { *host.cast::<u32>() = SENTINEL };
        match mode() {
            1 => {
                // SAFETY: as above; the host reads only a value other than the sentinel it wrote.
                unsafe { rocmrc::hip::result::memcpy_dtoh_async(std::slice::from_raw_parts_mut(host, 4), at, stream.hip_stream())? };
                ticket.event = None;
            }
            2 => {
                let head = stream.record_event(Some(0))?;
                let side = SIDE.with_borrow_mut(|side| {
                    Some(std::sync::Arc::clone(side.get_or_insert_with(|| {
                        let ctx = stream.context().clone();
                        ctx.new_stream().expect("a second stream of the ticket's shard")
                    })))
                })
                .expect("just set");
                side.wait(&head)?;
                // SAFETY: as above.
                unsafe { rocmrc::hip::result::memcpy_dtoh_async(std::slice::from_raw_parts_mut(host, 4), at, side.hip_stream())? };
                ticket.event = Some(side.record_event(Some(0))?);
            }
            _ => {
                // SAFETY: as above.
                unsafe { rocmrc::hip::result::memcpy_dtoh_async(std::slice::from_raw_parts_mut(host, 4), at, stream.hip_stream())? };
                ticket.event = Some(stream.record_event(Some(0))?);
            }
        }
        if tracing() != 0 && ticket.stamps[0].is_none() {
            ticket.stamps[0] = Some(Instant::now());
        }
        Ok(())
    })
}

/// The member's token: waits for the copy queued by `enqueue`.
pub(crate) fn take(position: usize) -> Result<u32> {
    if tracing() == 2 {
        poll(position)?;
    }
    let token: u32 = TICKETS.with_borrow_mut(|tickets| -> Result<u32> {
        let ticket = tickets[position].as_mut().expect("a queued ticket");
        if mode() == 1 {
            // SAFETY: the host wrote the sentinel before queuing the copy and reads until
            // the copy replaced it; nothing else writes the ticket's buffer meanwhile.
            while unsafe { ticket.host.as_mut_ptr().cast::<u32>().read_volatile() } == SENTINEL {
                std::hint::spin_loop();
            }
            if tracing() != 0 {
                ticket.stamps[1] = Some(Instant::now());
            }
        } else if let Some(event) = &ticket.event {
            event.synchronize()?;
            ticket.event = None;
        }
        if tracing() != 0 {
            ticket.stamps[2] = Some(Instant::now());
        }
        // SAFETY: the copy ordered before the event has completed; the buffer is not
        // written again until the next `enqueue` for this position, after this read.
        Ok(unsafe { ticket.host.completed_slice()[0] as u32 })
    })?;
    Ok(token)
}

/// Spins until the ticket of `position` is complete, stamping every pending ticket's event
/// the first time it reads complete. `is_complete` binds the thread to the tickets' shard;
/// the previous binding is restored afterwards.
fn poll(position: usize) -> Result<()> {
    let (shard, previous) = TICKETS.with_borrow(|tickets| {
        (tickets.iter().flatten().next().expect("a queued ticket").host.ordinal(), rocmrc::hip::HipContext::current_device().ok())
    });
    loop {
        let mut failed = false;
        let ready = TICKETS.with_borrow_mut(|tickets| {
            for ticket in tickets.iter_mut().flatten() {
                let Some(event) = ticket.event.as_ref().filter(|_| ticket.stamps[0].is_some() && ticket.stamps[1].is_none()) else {
                    continue;
                };
                match event.is_complete() {
                    Ok(true) => ticket.stamps[1] = Some(Instant::now()),
                    Ok(false) => {}
                    Err(_) => failed = true,
                }
            }
            failed || tickets[position].as_ref().is_none_or(|ticket| ticket.event.is_none() || ticket.stamps[1].is_some())
        });
        if ready {
            break;
        }
        std::hint::spin_loop();
    }
    if let Some(previous) = previous.filter(|previous| *previous as usize != shard) {
        let _ = rocmrc::hip::result::device::set_device(previous);
    }
    Ok(())
}
