use super::super::{Sampler, Session};
use inkspren_serve::Failure;
use std::{ops::Range, time::Instant};

pub(crate) use super::super::driver::fail_if_context_lost;

pub(super) fn internal(error: impl Into<crate::GpuError>) -> Failure {
    let error = error.into();
    fail_if_context_lost(&error);
    Failure::Internal(error.safe_diagnostic())
}

pub(super) fn next_prompt_rows(
    pos: usize,
    end: usize,
    capture_at: Option<usize>,
    width: usize,
) -> Range<usize> {
    let limit = capture_at.filter(|&boundary| boundary > pos).unwrap_or(end);
    pos..(pos + width).min(limit)
}

pub(super) fn prefill(
    session: &mut Session<'_>,
    full: &[u32],
    images: &[crate::ImageRows],
    capture_at: Option<usize>,
    plan_wide: bool,
    sampler: &mut Sampler,
    cancelled: impl Fn() -> bool,
) -> Result<usize, Failure> {
    let started = Instant::now();
    let engine = &mut session.engine;
    let boundary = capture_at.unwrap_or(full.len());
    let wide_end = if engine.uses_wht_pager() {
        full.len()
    } else {
        boundary
    };
    if engine.wht_wide_under_pressure(session.pos).map_err(internal)? {
        engine
            .finish_wide_prefill(false)
            .map_err(internal)?;
        engine
            .try_wide_prefill(wide_end, wide_end - session.pos, images.is_empty())
            .map_err(internal)?;
    } else if plan_wide && !engine.device.has_wide_prefill() {
        engine
            .try_wide_prefill(wide_end, wide_end - session.pos, images.is_empty())
            .map_err(internal)?;
    }
    let (_, width) = engine
        .device
        .prefill_geometry(engine.arena, engine.prefill_width);
    let rows = if engine.device.sparse.indexer_tap_dir.is_some() {
        session.pos..full.len()
    } else {
        next_prompt_rows(session.pos, full.len(), capture_at, width)
    };
    let end = rows.end;
    let emit = end == full.len();
    let result = if images.is_empty() {
        engine.prefill_range(rows.start, &full[rows], emit, Some(&cancelled), None)
    } else {
        engine.prefill_range_media(rows.start, &full[rows], emit, Some(&cancelled), None, images)
    };
    if let Err(error) = &result {
        fail_if_context_lost(&error);
    }
    // A split decodes from whole-step segment graphs only while no wide arena is held
    // (`can_capture_whole_decode`); the per-slot graphs they replace cross eagerly.
    let split_done = engine.split.is_some() && engine.device.has_wide_prefill() && end >= full.len();
    if width > engine.prefill_width
        && (end >= wide_end || !matches!(result, Ok(true)) || cancelled())
        || split_done
    {
        engine
            .finish_wide_prefill(emit && matches!(result, Ok(true)))
            .map_err(internal)?;
    }
    if !result.map_err(internal)? || cancelled() {
        return Err(Failure::Cancelled);
    }
    // Greedy selection reads the tape at the committed cursor.
    session.pos = end;
    if emit {
        session.pending = Some(session.choose(sampler).map_err(internal)?);
        session.stats.prompt_tokens = full.len();
    }
    session.stats.prompt_time += started.elapsed();
    Ok(width)
}

pub(super) fn decode(
    session: &mut Session<'_>,
    maximum: usize,
    begin_solo: bool,
    sampler: &mut Sampler,
    mut emit: impl FnMut(u32) -> Result<(), Failure>,
) -> Result<bool, Failure> {
    if begin_solo {
        session.engine.device.begin_hot_turn();
    }
    let mut failure = None;
    let first = session.stats.gen_tokens == 0;
    let done = session.advance_decode(maximum, first, begin_solo, sampler, &mut |token| {
        match emit(token) {
            Ok(()) => true,
            Err(error) => { failure = Some(error); false }
        }
    }).map_err(internal)?;
    // The common advance treats EOS as a stop rather than a visible output.
    if done && session.pending == Some(session.eos) {
        emit(session.eos)?;
    }
    failure.map_or(Ok(done), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisoned_driver_error_exits_worker_but_out_of_memory_stays_local() {
        use super::super::super::driver;
        use std::process::Command;

        const CHILD: &str = "INK_TEST_FATAL_WORKER";
        if std::env::var_os(CHILD).is_some() {
            let _ = internal(driver::Error(driver::ILLEGAL_ADDRESS_STATUS));
            panic!("poisoned worker survived");
        }
        assert!(matches!(
            internal(driver::Error(driver::OOM_STATUS)),
            Failure::Internal(_)
        ));
        let path = module_path!().split_once("::").unwrap().1;
        let test = format!("{path}::poisoned_driver_error_exits_worker_but_out_of_memory_stays_local");
        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--nocapture", "--exact", &test])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(70), "{child:?}");
        assert!(String::from_utf8_lossy(&child.stderr).contains("fatal Messages worker failure"));
    }

    #[test]
    fn chunking_preserves_unaligned_restore_capture_and_tail() {
        let mut pos = 108;
        let mut chunks = Vec::new();
        while pos < 1_051 {
            let rows = next_prompt_rows(pos, 1051, Some(768), 256);
            pos = rows.end;
            chunks.push(rows);
        }
        assert_eq!(
            chunks,
            [108..364, 364..620, 620..768, 768..1024, 1024..1051]
        );
    }
}
