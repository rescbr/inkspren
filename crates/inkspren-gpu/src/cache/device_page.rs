use crate::driver::{self, Buffer, Context, Error, Stream, OOM_STATUS as OOM};
use std::sync::Arc;

fn optional_allocation<T>(
    check_prior: impl FnOnce() -> Result<(), Error>,
    allocate: impl FnOnce() -> Result<T, Error>,
    acknowledge: impl FnOnce() -> Result<(), Error>,
    settle: impl FnOnce() -> Result<(), Error>,
) -> Result<Option<T>, Error> {
    check_prior()?;
    match allocate() {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.0 == OOM => {
            acknowledge()?;
            settle()?;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn adopt<T>(
    raw: u64,
    wrap: impl FnOnce(u64) -> Result<T, Error>,
    free: impl FnOnce(u64),
) -> Result<T, Error> {
    wrap(raw).inspect_err(|_| free(raw))
}

// This owner retires buffers through the synchronous allocator rather than
// the stream allocation pool.
pub(crate) struct DedicatedBuffer<T>(Option<Buffer<T>>);
pub(super) type DevicePage = DedicatedBuffer<u16>;

impl<T> DedicatedBuffer<T> {
    pub(crate) fn allocate_words(
        stream: &Arc<Stream>,
        words: usize,
    ) -> Result<Option<Self>, Error> {
        stream.context().bind_to_thread()?;
        let check_prior = || driver::check_before_alloc(stream.context());
        let request = || driver::malloc_sync(stream.context(), words * size_of::<T>());
        let acknowledge = || driver::acknowledge_oom(stream.context());
        let Some(raw) =
            optional_allocation(check_prior, request, acknowledge, || stream.synchronize())?
        else {
            return Ok(None);
        };
        let buffer = adopt(
            raw,
            // Successful malloc allocated the requested words on the stream device.
            |raw| unsafe { driver::upgrade_ptr(stream, raw, words) },
            |raw| free(stream.context(), raw),
        )?;
        Ok(Some(Self(Some(buffer))))
    }

    pub(crate) fn buffer(&self) -> &Buffer<T> {
        self.0.as_ref().unwrap()
    }

    pub(crate) fn buffer_mut(&mut self) -> &mut Buffer<T> {
        self.0.as_mut().unwrap()
    }
}

pub(crate) struct DenseKv(DevicePage);

impl DenseKv {
    pub(crate) fn allocate(
        stream: &Arc<Stream>,
        words: usize,
    ) -> Result<Option<Self>, Error> {
        let Some(page) = DevicePage::allocate_words(
            stream,
            words,
                    )?
        else {
            return Ok(None);
        };
        let mut dense = Self(page);
        stream.memset_zeros(dense.buffer_mut())?;
        Ok(Some(dense))
    }

    pub(crate) fn buffer(&self) -> &Buffer<u16> {
        self.0.buffer()
    }

    pub(crate) fn buffer_mut(&mut self) -> &mut Buffer<u16> {
        self.0.buffer_mut()
    }
}

impl Drop for DenseKv {
    fn drop(&mut self) {
        // Error paths also retire a partly copied candidate before freeing it.
        fence_for_drop(self.buffer().stream());
    }
}

pub(crate) fn fence_for_drop(stream: &Stream) {
    // Deferred wrapper errors must not skip the actual stream drain.
    if let Err(error) = driver::bind_stream_device(stream) {
        eprintln!("bind GPU KV pager for retirement: {error}");
    }
    if let Err(error) = driver::sync_raw_stream(stream) {
        eprintln!("drain GPU KV pager: {error}");
    }
}

fn free(ctx: &Context, raw: u64) {
    if let Err(error) = driver::free_sync(ctx, raw) {
        eprintln!("free synchronous GPU KV page: {error}");
    }
}

impl<T> DedicatedBuffer<T> {
    pub(crate) fn retire(mut self) -> Result<(), Error> {
        self.release()
    }

    fn release(&mut self) -> Result<(), Error> {
        let Some(buffer) = self.0.take() else {
            return Ok(());
        };
        let stream = Arc::clone(buffer.stream());
        let raw = driver::leak_slice(buffer);
        driver::bind_stream_device(&stream)?;
        driver::free_sync(stream.context(), raw)
    }
}

impl<T> Drop for DedicatedBuffer<T> {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            eprintln!("retire synchronous device allocation: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn only_allocation_oom_runs_fallback_checks() {
        let error = driver::INVALID_VALUE_STATUS;
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(Error(error)),
            || panic!(),
            || panic!(),
        );
        assert_eq!(outcome.unwrap_err().0, error);
        assert_eq!(
            optional_allocation(|| Ok(()), || Ok(17), || panic!(), || panic!()).unwrap(),
            Some(17)
        );
        let step = Cell::new(0);
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(Error(OOM)),
            || {
                assert_eq!(step.replace(1), 0);
                Ok(())
            },
            || {
                assert_eq!(step.replace(2), 1);
                Ok(())
            },
        );
        assert_eq!(outcome.unwrap(), None);
        assert_eq!(step.get(), 2);
    }

    #[test]
    fn independent_latch_or_async_error_propagates() {
        let error = driver::ILLEGAL_ADDRESS_STATUS;
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(Error(OOM)),
            || Err(Error(error)),
            || panic!(),
        );
        assert_eq!(outcome.unwrap_err().0, error);
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(Error(OOM)),
            || Ok(()),
            || Err(Error(error)),
        );
        assert_eq!(outcome.unwrap_err().0, error);
    }

    #[test]
    fn dirty_prior_status_is_not_an_allocation_result() {
        let error = driver::ILLEGAL_ADDRESS_STATUS;
        let failed =
            optional_allocation(|| Err(Error(error)), || panic!(), || panic!(), || panic!());
        let failed: Result<Option<()>, Error> = failed;
        assert_eq!(failed.unwrap_err().0, error);
    }

    #[test]
    fn adoption_failure_frees_raw_allocation_once_and_never_falls_back() {
        let freed = Cell::new(0);
        let outcome = adopt(
            42,
            |raw| {
                assert_eq!(raw, 42);
                Err::<(), _>(Error(OOM))
            },
            |raw| {
                assert_eq!(raw, 42);
                freed.set(freed.get() + 1);
            },
        );
        assert_eq!(freed.get(), 1);
        assert_eq!(outcome.unwrap_err().0, OOM);
        assert_eq!(adopt(42, Ok, |_| panic!()).unwrap(), 42);
    }
}
