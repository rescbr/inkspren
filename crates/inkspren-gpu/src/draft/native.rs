//! ROCm producers with stream-ordered proposal and committed-feature borrowing.

use crate::{driver, model::E, Engine, Result};
use inkspren_core::assets::{DraftAssets, DraftKind};
use inkspren_core::gguf::{T_F32, T_Q4_K, T_Q5_K, T_Q6_K};
use driver::{Buffer, DevicePtr, Stream};
use std::{
    ffi::{c_char, c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    ptr::{self, NonNull},
    sync::{Arc, Weak},
};

#[repr(C)]
struct Config {
    kind: u32,
    target_extent: i32,
    weights_path: *const c_char,
    shortlist_path: *const c_char,
    stream: *mut c_void,
    embedding: *const u8,
    head: *const u8,
    head_ty: u32,
    norm: *const f32,
}

unsafe extern "C" {
    fn ink_draft_open(config: &Config, error: *mut c_char, len: usize) -> *mut c_void;
    #[cfg(feature = "serve")]
    fn ink_draft_fork_context(draft: *const c_void, error: *mut c_char, len: usize) -> *mut c_void;
    #[cfg(feature = "serve")]
    fn ink_draft_context_bytes(draft: *const c_void) -> usize;
    fn ink_draft_close(draft: *mut c_void);
    fn ink_draft_reset(draft: *mut c_void, error: *mut c_char, len: usize) -> i32;
    fn ink_draft_seek_empty(draft: *mut c_void, pos: i32, error: *mut c_char, len: usize) -> i32;
    #[cfg(feature = "serve")]
    fn ink_draft_supports_seek_empty(draft: *const c_void) -> i32;
    fn ink_draft_commit(
        draft: *mut c_void,
        features: *const u16,
        ids: *const u32,
        pos: i32,
        n: i32,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_propose(
        draft: *mut c_void,
        anchor: i32,
        pos: i32,
        temp: f32,
        top_p: f32,
        rng_seed: u64,
        tokens: &mut *const i32,
        conf: &mut *const f32,
        cand_idx: &mut *const i32,
        cand_probs: &mut *const f32,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_read_dists(
        draft: *mut c_void,
        steps: i32,
        idx_out: *mut i32,
        probs_out: *mut f32,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_bytes(draft: *mut c_void, bytes: &mut [usize; 2]);
    fn ink_draft_checkpoint_bytes(draft: *const c_void, pos: i32) -> usize;
    fn ink_draft_checkpoint_save(
        draft: *mut c_void,
        pos: i32,
        error: *mut c_char,
        len: usize,
    ) -> *mut c_void;
    fn ink_draft_checkpoint_restore(
        draft: *mut c_void,
        snapshot: *const c_void,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_checkpoint_close(snapshot: *mut c_void);
}

fn native_error(operation: &'static str, buffer: &[c_char; 512]) -> crate::GpuError {
    // Native errors are NUL terminated within the supplied buffer.
    let detail = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    crate::DraftError::Native {
        operation,
        detail: detail.into(),
    }
    .into()
}

/// A single producer. Consumers enqueue on this stream and use a proposal before reset or reuse.
pub(crate) struct Drafter {
    handle: NonNull<c_void>,
    stream: Arc<Stream>,
    identity: Arc<()>,
    aligned: Option<Weak<()>>,
    #[cfg(feature = "serve")]
    _weight_owner: Option<Arc<std::sync::Mutex<Self>>>,
}

// Ownership can move, but all submissions go through an exclusive mutable reference and bind the
// owning HIP context. Both target and producer lifetimes are kept by the engine owner.
unsafe impl Send for Drafter {}

impl Drafter {
    /// # Safety
    /// `e` must keep its stable host embedding mapping and resident head alive until the returned
    /// producer is dropped. Do not evict or replace those allocations while the producer is live.
    pub(crate) unsafe fn open(
        e: &Engine,
        paths: &DraftAssets,
    ) -> Result<Self> {
        let g = &e.model.g;
        let emb = g.tensor("token_embd.weight");
        let head = g.tensor("output.weight");
        let norm = g.tensor("token_embd_norm.weight");
        let head_ok = head.ty == T_Q5_K || (head.ty == T_Q6_K && paths.kind == DraftKind::DFlash2);
        if emb.ne != [E as u64, 201_024]
            || head.ne != emb.ne
            || norm.ne != [E as u64]
            || emb.ty != T_Q4_K
            || !head_ok
            || norm.ty != T_F32
            || e.model.n_vocab != 200_058
        {
            return Err(crate::DraftError::UnsupportedTargetWeights.into());
        }
        let weights_path = CString::new(paths.model.as_os_str().as_bytes())?;
        let shortlist_path = paths
            .shortlist
            .as_ref()
            .map(|path| CString::new(path.as_os_str().as_bytes()))
            .transpose()?;
        // The producer shares the stream of the shard holding the head (shard 1 of a split).
        let tail = e.tail_ref();
        let stream = Arc::clone(&tail.stream);
        driver::bind_stream_device(&stream)?;
        let config = Config {
            kind: match paths.kind {
                DraftKind::DSpark => 1,
                DraftKind::DFlash2 => 2,
            },
            target_extent: e.position_limit().try_into()?,
            weights_path: weights_path.as_ptr(),
            shortlist_path: shortlist_path
                .as_ref()
                .map_or(ptr::null(), |path| path.as_ptr()),
            stream: driver::raw_stream_ptr(&stream),
            embedding: g.bytes(emb).as_ptr(),
            head: tail.resident_draft_head(e.model.output)?,
            head_ty: head.ty,
            norm: g.bytes(norm).as_ptr().cast(),
        };
        let mut error = [0; 512];
        let handle =
            NonNull::new(unsafe { ink_draft_open(&config, error.as_mut_ptr(), error.len()) })
                .ok_or_else(|| native_error("open", &error))?;
        Ok(Self {
            handle,
            stream,
            identity: Arc::new(()),
            aligned: None,
            #[cfg(feature = "serve")]
            _weight_owner: None,
        })
    }

    #[cfg(feature = "serve")]
    pub(crate) fn fork_context(owner: &Arc<std::sync::Mutex<Self>>) -> Result<Self> {
        let parent = owner.lock().unwrap();
        let stream = Arc::clone(&parent.stream);
        driver::bind_stream_device(&stream)?;
        let mut error = [0; 512];
        let handle = NonNull::new(unsafe {
            ink_draft_fork_context(parent.handle.as_ptr(), error.as_mut_ptr(), error.len())
        }).ok_or_else(|| native_error("allocate context", &error))?;
        Ok(Self { handle, stream, identity: Arc::clone(&parent.identity), aligned: None, _weight_owner: Some(Arc::clone(owner)) })
    }

    #[cfg(feature = "serve")]
    pub(crate) fn context_bytes(&self) -> usize {
        unsafe { ink_draft_context_bytes(self.handle.as_ptr()) }
    }

    pub(crate) fn bytes(&self) -> [usize; 2] {
        let mut bytes = [0; 2];
        unsafe { ink_draft_bytes(self.handle.as_ptr(), &mut bytes) };
        bytes
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.invalidate_checkpoint();
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        if unsafe { ink_draft_reset(self.handle.as_ptr(), error.as_mut_ptr(), error.len()) } != 0 {
            return Err(native_error("reset", &error));
        }
        Ok(())
    }

    /// Resets a tagged sliding-window drafter (DFlash2) to an empty history at `pos`.
    /// Returns `Ok(false)` when the active drafter (DSpark) requires contiguous full history.
    pub(crate) fn seek_empty(&mut self, pos: usize) -> Result<bool> {
        self.invalidate_checkpoint();
        let pos = i32::try_from(pos)?;
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        match unsafe {
            ink_draft_seek_empty(self.handle.as_ptr(), pos, error.as_mut_ptr(), error.len())
        } {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(native_error("seek empty", &error)),
        }
    }

    #[cfg(feature = "serve")]
    pub(crate) fn supports_seek_empty(&self) -> bool {
        unsafe { ink_draft_supports_seek_empty(self.handle.as_ptr()) != 0 }
    }

    /// Commits a contiguous prefix of the current device tap lease, starting at row zero.
    /// `stream` is this producer's own (the head shard's) stream.
    pub(crate) fn commit(
        &mut self,
        stream: &Stream,
        pos: usize,
        ids: &[u32],
        buf: &Buffer<u16>,
    ) -> Result<()> {
        self.invalidate_checkpoint();
        assert!(ptr::eq(stream, &*self.stream));
        assert!(!ids.is_empty() && ids.len() <= buf.len() / (4 * E));
        let end = pos
            .checked_add(ids.len())
            .ok_or(crate::DraftError::PositionOverflow)?;
        i32::try_from(end)?;
        let pos = i32::try_from(pos)?;
        let rows = i32::try_from(ids.len())?;
        driver::bind_stream_device(stream)?;
        let (features, _guard) = buf.device_ptr(stream);
        let mut error = [0; 512];
        let status = unsafe {
            ink_draft_commit(
                self.handle.as_ptr(),
                features as *const u16,
                ids.as_ptr(),
                pos,
                rows,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(native_error("commit", &error));
        }
        Ok(())
    }

    /// Enqueues a full seven-ID proposal (and optional device confidence / sampling dists);
    /// these addresses are valid on the same stream until reuse.
    pub(crate) fn propose_device(
        &mut self,
        root: u32,
        pos: usize,
        temp: f32,
        top_p: f32,
        rng_seed: u64,
    ) -> Result<(*const i32, Option<NonNull<f32>>, bool)> {
        self.invalidate_checkpoint();
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        let mut tokens = ptr::null();
        let mut conf = ptr::null();
        let mut cand_idx = ptr::null();
        let mut cand_probs = ptr::null();
        let status = unsafe {
            ink_draft_propose(
                self.handle.as_ptr(),
                root.try_into()?,
                pos.try_into()?,
                temp,
                top_p,
                rng_seed,
                &mut tokens,
                &mut conf,
                &mut cand_idx,
                &mut cand_probs,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(native_error("propose", &error));
        }
        let has_dists = !cand_idx.is_null() && !cand_probs.is_null();
        Ok((tokens, NonNull::new(conf.cast_mut()), has_dists))
    }

    /// Reads `steps` (`1..=7`) Top-16 draft distributions `[(id, prob); 16]` to host.
    pub(crate) fn read_dists(&mut self, steps: usize) -> Result<Vec<[(u32, f32); 16]>> {
        if steps == 0 {
            return Ok(Vec::new());
        }
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        let mut idx = vec![0i32; steps * 16];
        let mut probs = vec![0.0f32; steps * 16];
        let status = unsafe {
            ink_draft_read_dists(
                self.handle.as_ptr(),
                steps.try_into()?,
                idx.as_mut_ptr(),
                probs.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(native_error("read_dists", &error));
        }
        Ok((0..steps)
            .map(|s| std::array::from_fn(|c| (idx[s * 16 + c] as u32, probs[s * 16 + c])))
            .collect())
    }
}

pub(crate) struct Checkpoint {
    handle: NonNull<c_void>,
    producer: Arc<()>,
    aligned: Arc<()>,
    pos: usize,
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        // The snapshot has no device allocations and does not borrow the producer.
        unsafe { ink_draft_checkpoint_close(self.handle.as_ptr()) };
    }
}

impl Drafter {
    fn invalidate_checkpoint(&mut self) {
        self.aligned = None;
    }

    pub(crate) fn checkpoint_bytes(&self, pos: usize) -> Option<u64> {
        let bytes =
            unsafe { ink_draft_checkpoint_bytes(self.handle.as_ptr(), pos.try_into().ok()?) };
        (bytes != 0).then_some((bytes + size_of::<Checkpoint>()) as u64)
    }

    pub(crate) fn save_checkpoint(&mut self, pos: usize) -> Result<Checkpoint> {
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        let handle = NonNull::new(unsafe {
            ink_draft_checkpoint_save(
                self.handle.as_ptr(),
                pos.try_into()?,
                error.as_mut_ptr(),
                error.len(),
            )
        })
        .ok_or_else(|| native_error("save checkpoint", &error))?;
        let aligned = Arc::new(());
        self.aligned = Some(Arc::downgrade(&aligned));
        Ok(Checkpoint {
            handle,
            producer: Arc::clone(&self.identity),
            aligned,
            pos,
        })
    }

    /// `Some(true)` reuses the unmodified live state; `Some(false)` transfers the image.
    pub(crate) fn restore_checkpoint(
        &mut self,
        pos: usize,
        image: &Checkpoint,
    ) -> Result<Option<bool>> {
        if pos != image.pos || !Arc::ptr_eq(&self.identity, &image.producer) {
            return Ok(None);
        }
        if self
            .aligned
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|state| Arc::ptr_eq(&state, &image.aligned))
        {
            return Ok(Some(true));
        }
        self.aligned = None;
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        if unsafe {
            ink_draft_checkpoint_restore(
                self.handle.as_ptr(),
                image.handle.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        } != 0
        {
            return Err(native_error("restore checkpoint", &error));
        }
        self.aligned = Some(Arc::downgrade(&image.aligned));
        Ok(Some(false))
    }
}

impl Drop for Drafter {
    fn drop(&mut self) {
        let _ = driver::bind_stream_device(&self.stream);
        // Native destruction drains the producer stream before releasing its allocations.
        unsafe { ink_draft_close(self.handle.as_ptr()) };
    }
}
