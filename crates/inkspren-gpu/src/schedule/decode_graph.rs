use std::ptr;
use std::sync::Arc;

use crate::driver::{self, Function, LaunchConfig, RawGraph, RawGraphExec, RawGraphNode, Stream};

use crate::model::abi::{ArgPack, MoeArgs};
use crate::Result;

// Owning native stream; the source graph must outlive the executable.
pub(crate) struct DecodeGraph {
    graph: RawGraph,
    exec: RawGraphExec,
    stream: Arc<Stream>,
    /// Kernel nodes of the captured graph.
    nodes: usize,
    pub(crate) route: (usize, MoeArgs),
    pub(crate) next_vec: usize,
}

// The Device serializes launches and destruction. Each driver operation binds its device.
unsafe impl Send for DecodeGraph {}

pub(crate) struct GraphBuilder {
    inner: DecodeGraph,
    tail: Option<RawGraphNode>,
    nodes: usize,
}

impl GraphBuilder {
    pub(crate) fn new(stream: &Arc<Stream>) -> Result<Self> {
        stream.context().bind_to_thread()?;
        Ok(Self::from_graph(stream, driver::new_graph(stream)?))
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn capture(stream: &Arc<Stream>, body: impl FnOnce() -> Result<()>) -> Result<Self> {
        stream.synchronize()?;
        let (recorded, graph) = driver::without_capture_waits(stream, || -> Result<_> {
            driver::begin_graph_capture(stream)?;
            let recorded = body();
            Ok((recorded, driver::end_graph_capture(stream)?))
        })?;
        if graph.is_null() {
            recorded?;
            return Err(crate::ScheduleError::HipGraphCaptureEmpty.into());
        }
        let mut builder = Self::from_graph(stream, graph);
        recorded?;
        builder.nodes = driver::graph_nodes(stream, graph)?;
        Ok(builder)
    }

    /// Instantiates a graph that a caller-ended stream capture produced on `stream`.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn finish_captured(stream: &Arc<Stream>, graph: RawGraph) -> Result<DecodeGraph> {
        if graph.is_null() {
            return Err(crate::ScheduleError::HipGraphCaptureEmpty.into());
        }
        let nodes = driver::graph_nodes(stream, graph)?;
        Self::from_graph(stream, graph).finish((0, MoeArgs::default()), 0, nodes)
    }

    fn from_graph(stream: &Arc<Stream>, graph: RawGraph) -> Self {
        Self {
            inner: DecodeGraph {
                graph,
                exec: ptr::null_mut(),
                stream: stream.clone(),
                nodes: 0,
                route: (0, MoeArgs::default()),
                next_vec: 0,
            },
            tail: None,
            nodes: 0,
        }
    }

    pub(crate) fn add(
        &mut self,
        function: &Function,
        config: LaunchConfig,
        pointers: &[usize; 6],
        args: &ArgPack,
    ) -> Result<()> {
        let mut params = [ptr::null_mut(); 7];
        for (arg, device_ptr) in params.iter_mut().zip(pointers) {
            *arg = ptr::from_ref(device_ptr).cast_mut().cast();
        }
        params[6] = ptr::from_ref(args).cast_mut().cast();
        unsafe { self.add_kernel(function, config, &mut params) }
    }

    /// `params` must match the function signature. Pointer operands and the
    /// loaded function must remain valid through the last launch.
    pub(crate) unsafe fn add_kernel(
        &mut self,
        function: &Function,
        config: LaunchConfig,
        params: &mut [*mut std::ffi::c_void],
    ) -> Result<()> {
        // Both drivers copy argument values when the node is added.
        self.tail = Some(unsafe {
            driver::add_graph_node(
                &self.inner.stream,
                self.inner.graph,
                self.tail.as_slice(),
                function,
                config,
                params,
            )?
        });
        self.nodes += 1;
        Ok(())
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes
    }

    pub(crate) fn finish(
        mut self,
        route: (usize, MoeArgs),
        next_vec: usize,
        nodes: usize,
    ) -> Result<DecodeGraph> {
        self.inner.route = route;
        self.inner.next_vec = next_vec;
        self.inner.nodes = nodes;
        self.inner.exec = driver::guard_cleanup(unsafe {
            driver::instantiate_graph(&self.inner.stream, self.inner.graph)
        })?;
        Ok(self.inner)
    }
}

impl DecodeGraph {
    /// Kernel nodes of the captured graph (one step, or one segment of a split forward).
    pub(crate) fn node_count(&self) -> usize {
        self.nodes
    }

    /// Shard of the stream this graph launches on: its index in `INK_ROCM_DEVICES` (the
    /// device ordinals need not alternate). Pipeline split diagnostics only.
    pub(crate) fn shard(&self) -> usize {
        static SPLIT: std::sync::OnceLock<Option<[usize; 2]>> = std::sync::OnceLock::new();
        let ordinal = self.stream.context().ordinal() as usize;
        match SPLIT.get_or_init(|| driver::split_devices().ok().flatten()) {
            Some([a, b]) => usize::from(ordinal != *a && ordinal == *b),
            None => ordinal & 1,
        }
    }

    /// Drains this graph's stream (diagnostics).
    pub(crate) fn finish(&self) {
        let _ = self.stream.synchronize();
    }

    /// The caller keeps the thread bound to the device for the whole step.
    pub(crate) fn launch(&self) -> Result<()> {
        unsafe { driver::launch_graph(self.exec, &self.stream)? };
        Ok(())
    }
}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        if let Err(err) = driver::guard_cleanup(ctx.bind_to_thread()) {
            ctx.record_err::<()>(Err(err));
            return;
        }
        if !self.exec.is_null() {
            ctx.record_err(driver::guard_cleanup(unsafe { driver::destroy_graph_exec(ctx, self.exec) }));
        }
        if !self.graph.is_null() {
            ctx.record_err(driver::guard_cleanup(unsafe { driver::destroy_graph(ctx, self.graph) }));
        }
    }
}
