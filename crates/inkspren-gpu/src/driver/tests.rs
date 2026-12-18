use super::{
    compile_module, device_ordinal, event_is_complete, new_context, validate_device, DevicePtr,
    LaunchConfig,
};
use crate::{abi::MoeArgs, decode_graph::GraphBuilder};
use std::ptr;

#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU"]
fn graph_and_event_roundtrip() -> crate::Result<()> {
    let ctx = new_context(device_ordinal()?)?;
    validate_device(&ctx)?;
    let stream = ctx.new_stream()?;
    let module = compile_module(
        &ctx,
        r#"
        extern "C" __global__ void add(unsigned *value, unsigned amount) {
            *value += amount;
        }
        extern "C" __global__ void multiply(unsigned *value, unsigned amount) {
            *value *= amount;
        }
    "#,
    )?;
    let add = module.load_function("add")?;
    let multiply = module.load_function("multiply")?;
    let data = stream.clone_htod(&[7u32])?;
    let mut builder = GraphBuilder::new(&stream)?;
    let config = || LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    // The graph owns neither the buffer nor its function; both outlive the launches.
    let address = data.device_ptr(&stream).0 as u64;
    for (function, amount) in [(&add, 2u32), (&multiply, 3)] {
        let mut params = [
            ptr::from_ref(&address).cast_mut().cast(),
            ptr::from_ref(&amount).cast_mut().cast(),
        ];
        unsafe {
            builder.add_kernel(function, config(), &mut params)?;
        }
    }
    let nodes = builder.node_count();
    let graph = builder.finish((0, MoeArgs::default()), 0, nodes)?;
    graph.launch()?;
    graph.launch()?;
    let done = stream.record_event(None)?;
    let _may_be_complete = event_is_complete(&done)?;
    done.synchronize()?;
    assert!(event_is_complete(&done)?);
    assert_eq!(stream.clone_dtoh(&data)?, [87]);
    drop(graph);
    ctx.check_err()?;
    Ok(())
}
