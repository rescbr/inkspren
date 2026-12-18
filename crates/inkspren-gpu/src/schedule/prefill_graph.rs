use std::sync::Arc;

use crate::{
    KernelId, Result,
    abi::ArgPack,
    decode_graph::{DecodeGraph, GraphBuilder},
    driver::{self, Buffer, Function, HostBuffer, HostPrefix, LaunchConfig, RawGraph, Stream},
    iq3_dispatch::ExpertRows,
    model::N_SLOT,
};

const VARIANTS: usize = 2;

// Capture records operations but does not execute them. The exclusive resident
// path uses one stream, and runtime read/write events belong to eager launches.
struct Capture {
    stream: Arc<Stream>,
    restore_tracking: bool,
    active: bool,
}

impl Capture {
    fn begin(stream: &Arc<Stream>) -> Result<Self> {
        stream.synchronize()?;
        driver::begin_graph_capture(stream)?;
        let restore_tracking = stream.context().is_event_tracking();
        // No allocations, transfers, foreign queues or callbacks are allowed
        // during capture. All captured operands remain single-stream-owned.
        if restore_tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        Ok(Self {
            stream: stream.clone(),
            restore_tracking,
            active: true,
        })
    }

    fn end(&mut self) -> std::result::Result<RawGraph, driver::Error> {
        self.active = false;
        let result = driver::guard_cleanup(driver::end_graph_capture(&self.stream));
        if self.restore_tracking {
            unsafe { self.stream.context().enable_event_tracking() };
        }
        result
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.active {
            match self.end() {
                Ok(graph) if !graph.is_null() => self
                    .stream
                    .context()
                    .record_err(driver::guard_cleanup(unsafe {
                        driver::destroy_graph(self.stream.context(), graph)
                    })),
                Ok(_) => {}
                Err(err) => self.stream.context().record_err::<()>(Err(err)),
            }
        }
    }
}

#[derive(PartialEq, Eq)]
pub(crate) enum Command {
    Kernel {
        id: KernelId,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        weight: usize,
        sliding: bool,
        act: std::ops::Range<usize>,
        constant: Option<Box<ArgPack>>,
    },
    Experts {
        layer: usize,
        slot: usize,
        rows: ExpertRows,
        post_rows: usize,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) rows: usize,
    pub(crate) caps: [usize; 2],
    pub(crate) short: [u8; 2],
}

struct Variant {
    graphs: Vec<DecodeGraph>,
    shape: Shape,
    commands: Vec<Command>,
}

struct Pending {
    shape: Shape,
    replay: Option<usize>,
    capture: Option<Capture>,
    graphs: Vec<DecodeGraph>,
    commands: Vec<Command>,
    packs: Vec<ArgPack>,
    len: usize,
    matched: bool,
}

pub(crate) struct Cache {
    variants: Vec<Variant>,
    pending: Option<Pending>,
    pub(crate) slab: Buffer<ArgPack>,
    host: HostBuffer<ArgPack>,
    functions: Vec<(KernelId, Function)>,
}

pub(crate) fn indirect(id: KernelId) -> bool {
    use KernelId::*;
    matches!(
        id,
        Embed
            | EmbedIq4Xs
            | EmbedBatch
            | EmbedIq4XsBatch
            | FullKvPrepare
            | FullKvPreparePar
            | FullKvCsUpdate
            | SwaKvPrepare
            | SwaKvPreparePar
            | SwaKvCsUpdate
            | SwaKvCommit
            | FullAttnChunk
            | SwaAttnChunk
            | FullAttnTensor
            | SwaAttnTensor
            | Attn
            | AttnCombineChunk
    )
}

impl Cache {
    pub(crate) fn new(stream: &Arc<Stream>, width: usize, encoding: crate::cache::Encoding) -> Result<Self> {
        use KernelId::*;
        let mut functions = Vec::new();
        let (attn_mod, full_mod, swa_mod, tensor_mod, swa_tensor_mod) = if encoding.is_kv8() {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_prefill_graph_attention.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_prefill_graph_full.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_prefill_graph_swa.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_prefill_graph_tensor.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_prefill_graph_swa_tensor.module")).as_slice(),
            )
        } else {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_attention.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_full.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_swa.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_tensor.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_swa_tensor.module")).as_slice(),
            )
        };
        for (bytes, names) in [
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_state.module")).as_slice(),
                &[Embed, EmbedIq4Xs, EmbedBatch, EmbedIq4XsBatch][..],
            ),
            (attn_mod, &[Attn][..]),
            (full_mod, &[FullKvPrepare, FullKvPreparePar, FullKvCsUpdate, FullAttnChunk][..]),
            (swa_mod, &[SwaKvPrepare, SwaKvPreparePar, SwaKvCsUpdate, SwaKvCommit, SwaAttnChunk][..]),
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/prefill_graph_combine.module"))
                    .as_slice(),
                &[AttnCombineChunk][..],
            ),
            (tensor_mod, &[FullAttnTensor][..]),
            (swa_tensor_mod, &[SwaAttnTensor][..]),
        ] {
            let module = driver::load_module(stream.context(), bytes)?;
            for &id in names {
                functions.push((id, module.load_function(id.name())?));
            }
        }
        let count = width + N_SLOT * width.div_ceil(crate::schedule::prefill::ATTENTION_PREFILL_WIDTH) * 4;
        let (slab, host) = unsafe {
            (
                stream.alloc(count)?,
                driver::alloc_pinned(stream.context(), count)?,
            )
        };
        Ok(Self {
            variants: Vec::new(),
            pending: None,
            slab,
            host,
            functions,
        })
    }

    pub(crate) fn function(&self, id: KernelId) -> &Function {
        &self
            .functions
            .iter()
            .find(|(kernel, _)| *kernel == id)
            .unwrap()
            .1
    }

    pub(crate) fn has_variants(&self) -> bool {
        !self.variants.is_empty()
    }

    pub(crate) fn invalidate(&mut self) {
        assert!(self.pending.is_none());
        self.variants.clear();
    }

    pub(crate) fn begin(&mut self, stream: &Arc<Stream>, shape: Shape) -> Result<()> {
        let replay = self
            .variants
            .iter()
            .position(|variant| variant.shape == shape);
        let capture = if replay.is_none() {
            if self.variants.len() == VARIANTS {
                stream.synchronize()?;
                self.variants.remove(0);
            }
            Some(Capture::begin(stream)?)
        } else {
            None
        };
        self.pending = Some(Pending {
            shape,
            replay,
            capture,
            graphs: Vec::new(),
            commands: Vec::new(),
            packs: Vec::new(),
            len: 0,
            matched: true,
        });
        Ok(())
    }

    pub(crate) fn cut(&mut self, stream: &Arc<Stream>) -> Result<()> {
        let pending = self.pending.as_mut().unwrap();
        if let Some(mut capture) = pending.capture.take() {
            let graph = capture.end()?;
            pending
                .graphs
                .push(GraphBuilder::finish_captured(stream, graph)?);
            pending.capture = Some(Capture::begin(stream)?);
        }
        Ok(())
    }

    pub(crate) fn abort(&mut self) {
        self.pending = None;
    }

    pub(crate) fn active(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn command(
        &mut self,
        command: Command,
        args: Option<&ArgPack>,
    ) -> Result<(bool, Option<usize>)> {
        let pending = self.pending.as_mut().unwrap();
        if args.is_some() && pending.packs.len() == self.slab.len() {
            return Err(crate::ScheduleError::PrefillParamSlabExhausted.into());
        }
        let index = args.map(|args| {
            let index = pending.packs.len();
            pending.packs.push(*args);
            index
        });
        if let Some(slot) = pending.replay {
            pending.matched &= self.variants[slot].commands.get(pending.len) == Some(&command);
        } else {
            pending.commands.push(command);
        }
        pending.len += 1;
        Ok((pending.replay.is_some(), index))
    }

    pub(crate) fn finish(
        &mut self,
        stream: &Arc<Stream>,
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<bool> {
        let mut pending = self.pending.take().unwrap();
        let template = if let Some(slot) = pending.replay {
            if !pending.matched || pending.len != self.variants[slot].commands.len() {
                return Ok(false);
            }
            slot
        } else {
            let graph = pending.capture.as_mut().unwrap().end()?;
            pending
                .graphs
                .push(GraphBuilder::finish_captured(stream, graph)?);
            self.variants.push(Variant {
                graphs: pending.graphs,
                shape: pending.shape,
                commands: pending.commands,
            });
            self.variants.len() - 1
        };
        let count = pending.packs.len();
        self.host.as_mut_slice()?[..count].copy_from_slice(&pending.packs);
        crate::schedule::prefill::checkpoint(stream, cancel)?;
        stream.memcpy_htod(
            &HostPrefix(&mut self.host, count),
            &mut self.slab.slice_mut(..count),
        )?;
        // Validate the whole capture/plan before submitting its first segment.
        for graph in &self.variants[template].graphs {
            graph.launch()?;
            crate::schedule::prefill::checkpoint(stream, cancel)?;
        }
        Ok(true)
    }
}

pub(crate) fn kernel(
    id: KernelId,
    config: LaunchConfig,
    weight: usize,
    sliding: bool,
    act: std::ops::Range<usize>,
    args: &ArgPack,
) -> Command {
    Command::Kernel {
        id,
        grid: config.grid_dim,
        block: config.block_dim,
        shared: config.shared_mem_bytes,
        weight,
        sliding,
        act,
        constant: (!indirect(id)).then(|| Box::new(*args)),
    }
}
