//! Token readback tickets of a staggered round. The copy of a member's next token is queued
//! on shard 1 right behind that member's output-head block, with its own event; the host
//! then reads the token as soon as that one block ran, while later members' heads are still
//! queued on the same stream.

use crate::driver::{self, ReadBack, Stream};
use crate::Result;
use std::cell::RefCell;

struct Ticket {
    host: ReadBack<i32>,
    event: Option<driver::Event>,
}

thread_local! {
    static TICKETS: RefCell<Vec<Option<Ticket>>> = const { RefCell::new(Vec::new()) };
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
            tickets[position] = Some(Ticket { host: driver::read_back::<i32>(stream, 1)?, event: None });
        }
        let ticket = tickets[position].as_mut().expect("just set");
        let host = ticket.host.as_mut_ptr() as *mut u8;
        // SAFETY: four bytes of the ticket's own pinned buffer; the event below orders the
        // host's read behind the copy, and the host reads before re-queuing this ticket.
        unsafe { rocmrc::hip::result::memcpy_dtoh_async(std::slice::from_raw_parts_mut(host, 4), at, stream.hip_stream())? };
        ticket.event = Some(stream.record_event(Some(0))?);
        Ok(())
    })
}

/// The member's token: waits for the copy queued by `enqueue`.
pub(crate) fn take(position: usize) -> Result<u32> {
    TICKETS.with_borrow_mut(|tickets| {
        let ticket = tickets[position].as_mut().expect("a queued ticket");
        if let Some(event) = &ticket.event {
            event.synchronize()?;
            ticket.event = None;
        }
        // SAFETY: the copy ordered before the event has completed; the buffer is not
        // written again until the next `enqueue` for this position, after this read.
        Ok(unsafe { ticket.host.completed_slice()[0] as u32 })
    })
}
