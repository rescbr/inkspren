pub(crate) mod cartridge;
#[cfg(all(
    feature = "serve",
    all(feature = "rocm", feature = "iq3"),
    target_os = "linux"
))]
pub(crate) mod fork_exact;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub(crate) mod metal;
#[cfg(any(
    all(target_os = "linux", any(feature = "rocm", feature = "cuda")),
    all(target_os = "macos", feature = "metal")
))]
pub(crate) mod multistream;
pub(crate) mod policy;
pub(crate) mod startup;
#[cfg(test)]
mod tests;

use inkspren_core::assets::{self, TargetChoice, TargetKind};
use inkspren_core::guidance;
use inkspren_core::runtime::parking;
use inkspren_core::{ConcurrencyOptions, CoreError, CoreErrorKind, GpuProfile, IkvError, Kv4Selection, Opts};
#[cfg(all(
    target_os = "linux",
    any(feature = "rocm", feature = "cuda")
))]
use inkspren_gpu as gpu;
use jane_eyre::{Help, Report, Result};
#[cfg(all(target_os = "macos", feature = "metal"))]
use metal::ReleaseAction;

fn supports_private_chat(command: &str) -> bool {
    cfg!(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )) && command == "chat"
}

/// Settings that belong to particular commands: giving one to another command on the command
/// line is a usage error, while the same key from the environment or the config file is merely
/// unused there (a file is shared by every command).
const COMMAND_SETTINGS: &[(&str, &[&str], &str)] = &[
    ("host", &["serve"], "serve"),
    ("port", &["serve", "multistream"], "serve and multistream"),
    ("parking_ram_mib", &["serve"], "serve"),
    ("parking_sessions", &["serve"], "serve"),
    ("parking_device_after", &["serve"], "serve"),
    ("parking_disk", &["serve"], "serve"),
    ("parking_disk_mib", &["serve"], "serve"),
    ("parking_disk_after", &["serve"], "serve"),
    ("active_requests", &["serve"], "serve"),
    ("active_kv_mib", &["serve"], "serve"),
    ("active_device_kv_mib", &["serve"], "serve"),
    ("admitted_requests", &["serve"], "serve"),
    ("output_buffer_kib", &["serve"], "serve"),
    ("serve_progress_secs", &["serve"], "serve"),
    ("serve_log_tokens", &["serve"], "serve"),
    ("serve_trace", &["serve"], "serve"),
    ("strict_tool_json", &["serve"], "serve"),
    ("adapter", &["serve", "multistream"], "serve and multistream"),
    ("max_kv", &["serve", "multistream"], "serve and multistream"),
    ("max_ticks", &["serve", "multistream"], "serve and multistream"),
    ("silence_penalty", &["serve", "multistream"], "serve and multistream"),
    ("tool_prefix_files", &["serve"], "serve"),
    ("cartridge_dirs", &["serve"], "serve"),
    ("cartridge_min_tokens", &["serve"], "serve"),
    ("cartridge_warm_tail", &["serve"], "serve"),
    ("reference", &["check"], "check"),
];

/// Generation-only settings that `serve` on Linux has no use for at all (the Messages API carries
/// them per request). On Metal the WebUI warns instead (see `startup::ignored`).
#[cfg(all(target_os = "linux", feature = "rocm"))]
const SERVE_GENERATION_SETTINGS: &[&str] = &["system", "raw", "prompt", "file", "quiet", "hide_thinking"];

/// The rules that need both the command and the layers, checked before anything is read.
pub(crate) fn validate(command: &str, parsed: &startup::Parsed) -> std::result::Result<(), startup::UsageError> {
    use startup::UsageError;
    let c = &parsed.startup;
    let backend = startup::Backend::current();
    if matches!(
        command,
        "check-spec" | "bench-spec" | "bench-turbo" | "check-loopcd" | "calibrate-loopcd" | "diag-mechinterp"
    ) && backend != startup::Backend::Metal
    {
        return Err(UsageError::NotYetImplementedOnBackend {
            feature: command.into(),
            backend: backend.name(),
        });
    }
    for (setting, commands, names) in COMMAND_SETTINGS {
        if !commands.contains(&command) && parsed.origin(setting) == Some(startup::Origin::Cli) {
            return Err(UsageError::CommandScope { flag: UsageError::flag(setting), commands: names });
        }
    }
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    if let Some(error) = validate_split(command, c, parsed) {
        return Err(error);
    }
    if command != "serve" && parsed.origin("tool_prefix_file") == Some(startup::Origin::Cli) {
        return Err(UsageError::CommandScope { flag: "tool-prefix-file".into(), commands: "serve" });
    }
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    if command == "serve" {
        for flag in SERVE_GENERATION_SETTINGS {
            if parsed.origin(*flag) == Some(startup::Origin::Cli) {
                return Err(UsageError::ServeGenerationFlag { flag });
            }
        }
    }
    for setting in startup::setting_fields() {
        if parsed.origin(setting).is_some() {
            if let Some(error) = startup::unsupported(setting, backend, c.drafter) {
                return Err(error);
            }
        }
    }
    if let Some(raw) = c.host.as_deref() {
        if !raw.eq_ignore_ascii_case("localhost") && raw.parse::<std::net::IpAddr>().is_err() {
            return Err(UsageError::from(format!(
                "--host `{raw}` must be `localhost` or a valid IP address (e.g. 127.0.0.1, 172.17.0.1, 0.0.0.0)"
            )));
        }
    }
    if c.loop_break > 3 {
        return Err(UsageError::from(format!(
            "--loop-break `{}` must be 0, 1, 2, or 3",
            c.loop_break
        )));
    }
    if c.ctx.is_some_and(|ctx| ctx < 64) {
        return Err(UsageError::CtxMinimum);
    }
    let private_chat = supports_private_chat(command);
    if c.local_slots && !private_chat {
        return Err(UsageError::LocalSlotsBackend);
    }
    if c.reuse_prefix_tokens.is_some() {
        if !private_chat {
            return Err(UsageError::ReusePrefixBackend);
        }
        if !c.reuse_prefix_tokens.is_some_and(|n| n.is_multiple_of(16)) {
            return Err(UsageError::ReusePrefixMultiple);
        }
    }
    if c.local_slots && c.reuse_prefix_tokens.is_some() {
        return Err(UsageError::SlotsAndReuse);
    }
    if let Some(cap) = c.ctx {
        if c.reuse_prefix_tokens.is_some_and(|prefix| prefix >= cap) {
            return Err(UsageError::ReusePrefixCap { cap });
        }
    }
    if c.kv8 && c.kv_disk {
        return Err(UsageError::Kv8AndKvDisk);
    }
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        if c.profile.is_some() && !GpuProfile::selectable(command) {
            return Err(UsageError::ProfileCommand);
        }
        if !matches!(command, "run" | "chat" | "serve") && c.kv_v8_on_spill {
            return Err(UsageError::SpillFlagCommand);
        }
        #[cfg(feature = "rocm")]
        if !matches!(command, "run" | "chat" | "serve" | "fork-exact") && c.kv_exact {
            return Err(UsageError::ExactFlagCommand);
        }
        #[cfg(feature = "rocm")]
        if c.kv_exact && (c.kv8 || c.kv4.is_some() || c.kv_v8_on_spill) {
            return Err(UsageError::ExactWithLossy);
        }
        if guidance::select(c.loopcd.map(Into::into), true, command).is_err() {
            return Err(UsageError::LoopcdCommand);
        }
    }
    if c.drafter.explicit()
        && !matches!(command, "run" | "chat" | "serve")
        && !matches!(&parsed.command, startup::Command::Cartridge(args) if args.uses_setting("drafter"))
    {
        return Err(UsageError::DrafterCommand);
    }
    #[cfg(all(feature = "serve", target_os = "linux"))]
    if command == "serve" {
        if c.active_requests > c.admitted_requests {
            return Err(UsageError::ActiveExceedsAdmitted);
        }
        for (flag, value, maximum) in [
            ("--active-requests", c.active_requests, 64),
            ("--active-kv-mib", c.active_kv_mib, 1_048_576),
            ("--admitted-requests", c.admitted_requests, 256),
            ("--output-buffer-kib", c.output_buffer_kib, 1024),
        ] {
            if !(1..=maximum).contains(&value) {
                return Err(UsageError::Range { flag, maximum });
            }
        }
        if c.active_device_kv_mib.is_some_and(|mib| !(1..=1_048_576).contains(&mib)) {
            return Err(UsageError::DeviceKvCapacity);
        }
    }
    Ok(())
}

/// `INK_ROCM_DEVICES=a,b` (pipeline split over two GPUs): only the single-stream `run`,
/// `chat`, `bench`, `check` and `multistream` paths run the split; everything else refuses up
/// front rather than silently running one device or misbehaving.
#[cfg(all(target_os = "linux", feature = "rocm"))]
fn validate_split(
    command: &str,
    c: &startup::Settings,
    parsed: &startup::Parsed,
) -> Option<startup::UsageError> {
    let split = match gpu::split_devices() {
        Ok(None) => return None,
        Ok(Some(_)) => true,
        Err(error) => return Some(startup::UsageError::from(format!(
            "INK_ROCM_DEVICES: {error} (expected two device ordinals, e.g. 0,1)"
        ))),
    };
    debug_assert!(split);
    let refuse = |what: &str| {
        Some(startup::UsageError::from(format!(
            "{what} is not supported with INK_ROCM_DEVICES (the GPU pipeline split) yet"
        )))
    };
    let unsupported = match command {
        "run" | "bench" | "check" => {
            if c.kv4.is_some() {
                "--kv4"
            } else {
                return None;
            }
        }
        "chat" => {
            if c.local_slots {
                "--local-slots"
            } else if c.reuse_prefix_tokens.is_some() {
                "--reuse-prefix-tokens"
            } else if c.kv4.is_some() {
                "--kv4"
            } else {
                return None;
            }
        }
        // The concurrent worker swaps each request's KV, `cs`, `toks` and tap lease on both
        // shards; checkpoints fold shard 1's visits in and restore onto both.
        "serve" => {
            if c.kv4.is_some() {
                "--kv4 (the sparse pager has no split path)"
            } else if !c.cartridge_dirs.is_empty() {
                "--cartridge-dir (a splice uploads rows into shard 0's banks only)"
            } else {
                return None;
            }
        }
        // Ticks, chunk-mode dumps and the dump daemon cross like the decode; the adapter
        // payload and the FP16 KV replicate onto both shards.
        "multistream" => {
            if matches!(&parsed.command, startup::Command::Multistream(args) if args.device.is_some()) {
                "`--device` (INK_ROCM_DEVICES names both GPUs)"
            } else {
                return None;
            }
        }
        other => return refuse(&format!("`{other}`")),
    };
    refuse(unsupported)
}

/// The settings this backend has no use for, as typed values; the caller prints them.
pub(crate) fn ignored_warnings(command: &str, parsed: &startup::Parsed) -> Vec<startup::IgnoredSetting> {
    ignored_warnings_on(startup::Backend::current(), command, parsed)
}

/// [`ignored_warnings`] for an explicit backend, so the policy can be checked on any machine.
pub(crate) fn ignored_warnings_on(backend: startup::Backend, command: &str, parsed: &startup::Parsed) -> Vec<startup::IgnoredSetting> {
    let mut warnings: Vec<startup::IgnoredSetting> = startup::setting_fields()
        .filter_map(|setting| {
            let origin = parsed.origin(setting)?;
            let fallback = startup::ignored(setting, backend, command)?;
            Some(startup::IgnoredSetting { setting, origin, backend, fallback })
        })
        .collect();
    if backend == startup::Backend::Metal && command == "serve" {
        if let Some(origin) = parsed.origin("tool_prefix_file") {
            warnings.push(startup::IgnoredSetting {
                setting: "tool_prefix_file",
                origin,
                backend,
                fallback: startup::Fallback::WebuiNoScheduler,
            });
        }
    }
    warnings
}

/// Warnings for explicitly set settings the cartridge action does not use.
fn cartridge_warnings(args: &cartridge::CartridgeArgs, parsed: &startup::Parsed) -> Vec<startup::IgnoredSetting> {
    let backend = startup::Backend::current();
    startup::setting_fields()
        .filter_map(|setting| {
            let origin = parsed.origin(setting)?;
            if args.uses_setting(setting) {
                return None;
            }
            Some(startup::IgnoredSetting { setting, origin, backend, fallback: startup::Fallback::CartridgeAction(args.name()) })
        })
        .collect()
}

/// Resolve the typed layers into [`Opts`] for one command, after [`validate`] accepted them.
pub(crate) fn startup_options(command: &str, parsed: &startup::Parsed) -> std::result::Result<Opts, startup::StartupError> {
    let c = &parsed.startup;
    let prompt = match c.file.as_ref().filter(|_| parsed.prompt_from_file()) {
        Some(path) => std::fs::read_to_string(path).map_err(|source| startup::StartupError::PromptFile {
            path: path.display().to_string().into(),
            source,
        })?,
        None => c.prompt.clone(),
    };
    let webui = matches!(command, "serve" | "multistream");
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    let (kv4, kv_exact) = (c.kv4.map(Kv4Selection::from), c.kv_exact);
    #[cfg(not(all(target_os = "linux", feature = "rocm")))]
    let (kv4, kv_exact) = (None, false);
    let selected_guidance = if cfg!(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )) {
        guidance::select(c.loopcd.map(Into::into), true, command).expect("validated")
    } else {
        guidance::Guidance::Off
    };
    let bind_host = match c.host.as_deref() {
        None => std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        Some(raw) if raw.eq_ignore_ascii_case("localhost") => {
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
        }
        Some(raw) => raw.parse::<std::net::IpAddr>().expect("validated"),
    };
    let mut o = Opts {
        host: bind_host,
        port: c.port.unwrap_or(if backend_is_metal() || command == "multistream" { 8765 } else { 8899 }),
        port_configured: c.port.is_some(),
        stop: 1,
        parking: parking::Options {
            ram_mib: c.parking_ram_mib,
            sessions: c.parking_sessions,
            device_after_s: c.parking_device_after,
            disk_dir: c.parking_disk.clone(),
            disk_mib: c.parking_disk_mib,
            disk_after_s: c.parking_disk_after,
        },
        tool_prefix_files: match parsed.tool_prefix_file.as_slice() {
            [] => c.tool_prefix_files.clone(),
            repeated => repeated.to_vec(),
        },
        cartridge_dirs: match parsed.cartridge_dir.as_slice() {
            [] => c.cartridge_dirs.clone(),
            repeated => repeated.to_vec(),
        },
        cartridge_min_tokens: c.cartridge_min_tokens,
        cartridge_warm_tail: c.cartridge_warm_tail,
        concurrency: ConcurrencyOptions {
            active_requests: c.active_requests,
            active_kv_mib: c.active_kv_mib,
            active_device_kv_mib: c.active_device_kv_mib,
            admitted_requests: c.admitted_requests,
            output_buffer_kib: c.output_buffer_kib,
            serve_progress_secs: c.serve_progress_secs,
            serve_log_tokens: c.serve_log_tokens,
            serve_trace: c.serve_trace,
            strict_tool_json: c.strict_tool_json,
        },
        kv8: c.kv8,
        kv_disk: c.kv_disk,
        kv_v8_on_spill: c.kv_v8_on_spill,
        kv4,
        kv_exact,
        sparse: inkspren_core::runtime::SparseOptions {
            wht_style: c.wht_style.into(),
            wht_top: c.wht_top,
            wht_decode_top: c.wht_decode_top,
            wht_stratify: c.wht_stratify,
            wht_centroid: c.wht_centroid.unwrap_or(false),
            wht_dc_mean: c.wht_dc_mean,
            wht_cold_cache_pages: c.wht_cold_cache_pages,
            wht_v_only_cache: c.wht_v_only_cache.unwrap_or(true),
            wht_cold_async_dma: c.wht_cold_async_dma,
            wht_adaptive_top: c.wht_adaptive_top,
            wht_adaptive_max_top: c.wht_adaptive_max_top,
            wht_cross_pass_pin: c.wht_cross_pass_pin,
            indexer_path: c.indexer_path.clone(),
            indexer_hybrid_top: c.indexer_hybrid_top,
            indexer_tap_dir: c.indexer_tap_dir.clone(),
            indexer_tap_queries: c.indexer_tap_queries,
            salsa_oracle: c.salsa_oracle,
            salsa_oracle_top: c.salsa_oracle_top,
            salsa_oracle_threads: c.salsa_oracle_threads,
            max_wide_width: c.max_wide_width,
            weight_budget_mib: c.weight_budget_mib,
            expert_hot_slots: c.expert_hot_slots,
            expert_prefetch: c.expert_prefetch,
            loop_diag: c.loop_diag.clone(),
            loop_diag_every: c.loop_diag_every,
        },
        reuse_prefix_tokens: c.reuse_prefix_tokens,
        local_slots: c.local_slots,
        guidance: selected_guidance,
        gpu_profile: c.profile.map(GpuProfile::from),
        patches: c.patches.iter().cloned().chain(parsed.patch.iter().cloned()).collect(),
        no_patch: parsed.no_patch,
        loop_break: c.loop_break,
        drafter: c.drafter.into(),
        registered_iq3: false,
        model: c.model.clone(),
        prompt,
        n: c.max_tokens.unwrap_or(16384),
        n_set: c.max_tokens.is_some(),
        ctx: c.ctx,
        raw: c.raw,
        effort: c.effort.clone(),
        reference: c.reference.clone(),
        quiet: c.quiet,
        system: c.system.clone(),
        temp: parsed.temperature(if webui && backend_is_metal() { 0.4 } else { 1.0 }),
        top_p: c.top_p,
        top_k: c.top_k,
        seed: c.seed,
        seed_set: c.seed != 0,
        hide_thinking: c.hide_thinking,
        adapter: c.adapter.clone(),
        max_kv: c.max_kv,
        max_ticks: c.max_ticks,
        silence_penalty: c.silence_penalty,
    };
    if o.seed == 0 {
        o.seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
    }
    Ok(o)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn backend_is_metal() -> bool {
    true
}
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn backend_is_metal() -> bool {
    false
}

/// A command's own validation failure is a usage error: reported on stderr, exit code 2.
pub(crate) fn usage<E: Into<startup::UsageError>>(result: std::result::Result<(), E>) -> Result<()> {
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            let error = error.into();
            tracing::error!(error = ?error, "usage error");
            eprintln!("{error}");
            std::process::exit(2);
        }
    }
}

/// The layers and their validation, with the executable's exit codes. `help` prints and exits.
fn parse_layers<S: Into<String>>(argv: impl IntoIterator<Item = S>) -> Result<startup::Parsed> {
    let parsed = startup::parse(argv, None, startup::xdg_config_home()).and_then(|parsed| match parsed.command {
        startup::Command::Help => Err(startup::ParseError::Help(startup::help_text())),
        _ => Ok(parsed),
    });
    let parsed = match parsed {
        Ok(parsed) => parsed,
        Err(startup::ParseError::Help(text)) => {
            println!("{text}");
            std::process::exit(0);
        }
        Err(startup::ParseError::Missing { text, suggestion }) => {
            eprintln!("{text}\n{}", suggestion.render_pretty());
            std::process::exit(2);
        }
        Err(startup::ParseError::Usage(report)) => {
            eprintln!("{}", report.render_pretty());
            std::process::exit(2);
        }
        Err(startup::ParseError::NonUtf8ConfigPath(path)) => {
            return Err(eyre::eyre!("config path is not valid UTF-8: {}", path.display()));
        }
        Err(startup::ParseError::Schema(error)) => return Err(eyre::eyre!("{error}")),
        Err(startup::ParseError::Driver(error)) => return Err(eyre::eyre!("{error}")),
    };
    let command = parsed.command.as_str();
    if let Err(error) = validate(command, &parsed) {
        tracing::error!(error = ?error, "usage error");
        eprintln!("{error}");
        std::process::exit(2);
    }
    Ok(parsed)
}

const GIB: u64 = 1024 * 1024 * 1024;
// Weight sizes plus ~2-3.5 GiB headroom for KV cache and scratch:
// Q4_K_M is ~16.3 GiB, IQ3_XXS is ~10.9 GiB, IQ2_XXS is ~7.9 GiB.
const Q4_VRAM_THRESHOLD: u64 = 20 * GIB;
const IQ3_VRAM_THRESHOLD: u64 = 13 * GIB;
const IQ2_VRAM_THRESHOLD: u64 = 10 * GIB;

fn auto_target_for_vram(
    available_vram: Option<u64>,
    has_q4: bool,
    has_iq3: bool,
) -> TargetKind {
    if !has_iq3 {
        return TargetKind::Q4;
    }
    match available_vram {
        Some(vram) if has_q4 && vram >= Q4_VRAM_THRESHOLD => TargetKind::Q4,
        Some(vram) if vram >= IQ3_VRAM_THRESHOLD => TargetKind::Iq3,
        Some(vram) if vram >= IQ2_VRAM_THRESHOLD => TargetKind::Iq2,
        // When no model fits cleanly in VRAM + KV headroom (or VRAM cannot be queried),
        // fall back to IQ3 rather than IQ2 for now: IQ3 currently has cold expert bank
        // staging, speculative drafting, and growing KV4, while IQ2 does not yet.
        // Switch this fallback to IQ2 once IQ2 has parity with the IQ3 optimizations.
        _ => TargetKind::Iq3,
    }
}

pub(crate) fn resolve_model_path(value: &str) -> Result<(String, bool)> {
    let has_iq3 = cfg!(all(target_os = "linux", feature = "iq3"));
    let has_q4 = cfg!(any(
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", feature = "q4")
    ));
    let default = if value == "auto" {
        auto_target_for_vram(available_vram_bytes(), has_q4, has_iq3)
    } else if has_iq3 {
        TargetKind::Iq3
    } else {
        TargetKind::Q4
    };
    let choice = target_choice(value, default);
    let registered_iq3 = matches!(
        choice,
        TargetChoice::Registered(TargetKind::Iq3)
    );
    let is_registered = matches!(choice, TargetChoice::Registered(_));
    let path = assets::resolve_target(choice)
        .map_err(|source| startup::StartupError::Asset { source })
        .map_err(|err| {
            let report = Report::new(err);
            if is_registered && std::env::var_os("INK_OFFLINE").is_some() {
                report.suggestion("pass a local GGUF path with --model /path/to/model.gguf")
            } else {
                report
            }
        })?
        .into_os_string()
        .into_string()
        .map_err(|_| startup::StartupError::NonUtf8ModelPath)?;
    Ok((path, registered_iq3))
}

fn available_vram_bytes() -> Option<u64> {
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        gpu::auto_model_vram_bytes()
    }
    #[cfg(not(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )))]
    {
        None
    }
}

fn target_choice(value: &str, default: TargetKind) -> TargetChoice {
    let named = match value {
        "auto" => default,
        "iq3" | "IQ3_XXS" | "UD-IQ3_XXS" => TargetKind::Iq3,
        "iq2" | "IQ2_XXS" | "UD-IQ2_XXS" => TargetKind::Iq2,
        "q4" | "Q4_K_M" => TargetKind::Q4,
        _ => return TargetChoice::Local(value.into()),
    };
    TargetChoice::Registered(named)
}

pub(crate) fn resolve_startup(command: &str, options: &mut Opts) -> Result<()> {
    if !matches!(command, "run" | "chat" | "serve" | "bench" | "check") {
        return Err(startup::StartupError::UnknownCommand.into());
    }
    #[cfg(all(target_os = "linux", not(feature = "serve")))]
    if command == "serve" {
        return Err(
            Report::new(startup::StartupError::ServeNeedsFeature)
                .suggestion("rebuild with `cargo build --release --features serve`"),
        );
    }
    if options.drafter.explicit() {
        if !cfg!(all(target_os = "linux", feature = "rocm", feature = "iq3")) {
            return Err(startup::StartupError::DrafterBackendBuild.into());
        }
        if !matches!(command, "run" | "chat" | "serve") {
            return Err(startup::UsageError::DrafterCommand.into());
        }
    }
    if options.kv8 && options.kv_disk {
        return Err(startup::UsageError::Kv8AndKvDisk.into());
    }
    let (model, registered_iq3) = resolve_model_path(&options.model)?;
    options.registered_iq3 = registered_iq3;
    options.model = model;
    Ok(())
}

pub(crate) fn enrich_core_error(err: CoreError) -> Report {
    let suggestion = match err.kind() {
        CoreErrorKind::Ikv(IkvError::ProvenanceMismatch) => {
            Some("re-pack the cartridge with the current model/source, or pass --raw-source")
        }
        CoreErrorKind::Ikv(IkvError::VocabMismatch { .. }) => {
            Some("mount this cartridge with the matching model checkpoint or re-pack it")
        }
        CoreErrorKind::Ikv(IkvError::SourceChanged) => {
            Some("wait for writes to finish and re-run `inkspren cartridge pack`")
        }
        _ => None,
    };
    let report = Report::new(err);
    match suggestion {
        Some(s) => report.suggestion(s),
        None => report,
    }
}

#[cfg(all(target_os = "linux", any(feature = "rocm", feature = "cuda")))]
pub(crate) fn enrich_gpu_error(err: gpu::GpuError) -> Report {
    use gpu::{DraftError, GpuErrorKind, ModelError, ServeGpuError};
    if err.is_oom() {
        return Report::new(err)
            .suggestion("reduce KV memory pressure with --kv8, --kv4 sparse, or a smaller --ctx");
    }
    let suggestion: Option<String> = match err.kind() {
        GpuErrorKind::Model(ModelError::UnsupportedFormat { hint, .. }) => {
            Some(format!("rebuild with {hint}"))
        }
        GpuErrorKind::Model(ModelError::MissingExpertBridgeEnv) => {
            Some("set INK_IQ3_BRIDGE or use default native IQ3 experts".into())
        }
        GpuErrorKind::Draft(
            DraftError::RequestedDrafterUnavailable { .. } | DraftError::OpenFailed { .. },
        ) => Some("pass --drafter off for ordinary target-only decode".into()),
        GpuErrorKind::Draft(DraftError::RequiresRegisteredIq3Target) => {
            Some("pass --model iq3 (or --drafter off for other checkpoints)".into())
        }
        GpuErrorKind::Serve(ServeGpuError::ToolPrefixRequiresConcurrent) => {
            Some("pass --active-requests 2 (or higher) to enable the concurrent Messages worker".into())
        }
        GpuErrorKind::Core(core) => {
            let extra = match core.kind() {
                CoreErrorKind::Ikv(IkvError::ProvenanceMismatch) => Some(
                    "re-pack the cartridge with the current model/source, or pass --raw-source"
                        .into(),
                ),
                CoreErrorKind::Ikv(IkvError::VocabMismatch { .. }) => {
                    Some("mount this cartridge with the matching model checkpoint or re-pack it".into())
                }
                _ => None,
            };
            extra
        }
        _ => None,
    };
    let report = Report::new(err);
    match suggestion {
        Some(s) => report.suggestion(s),
        None => report,
    }
}

/// Opt-in structured events on stderr: `INKSPREN_LOG=info` (or `RUST_LOG`), off otherwise.
/// Warnings and errors never depend on it, and no prompt or setting value is ever logged.
pub(crate) fn init_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_env("INKSPREN_LOG").or_else(|_| EnvFilter::try_from_default_env());
    if let Ok(filter) = filter {
        tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    }
}

pub(crate) fn main() -> Result<()> {
    let span = tracing::info_span!("startup");
    let _guard = span.enter();
    eprintln!(
        "[inkspren] {} git={}",
        env!("CARGO_PKG_VERSION"),
        env!("INKSPREN_GIT_REV")
    );
    let argv = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| startup::StartupError::NonUtf8Args)?;
    let parsed = parse_layers(argv)?;
    let command = parsed.command.as_str();
    let backend = startup::Backend::current();
    let set_in = |origin| startup::setting_fields().filter(|s| parsed.origin(s) == Some(origin)).count();
    tracing::info!(command, backend = %backend, cli = set_in(startup::Origin::Cli), env = set_in(startup::Origin::Env), file = set_in(startup::Origin::File), "layers resolved");
    let mut options = startup_options(command, &parsed)?;
    for warning in ignored_warnings(command, &parsed) {
        tracing::warn!(setting = warning.setting, origin = ?warning.origin, backend = %warning.backend, fallback = %warning.fallback, "setting ignored");
        eprintln!("{warning}");
    }
    tracing::info!(command, "dispatch");
    // Everything that borrows the layers happens before a match arm moves the command away.
    if let startup::Command::Cartridge(args) = &parsed.command {
        let settings = cartridge_settings(&parsed);
        usage(args.validate(&settings))?;
        for warning in cartridge_warnings(args, &parsed) {
            eprintln!("{warning}");
        }
        let startup::Command::Cartridge(args) = parsed.command else { unreachable!() };
        return cartridge::run(args, settings);
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let model_explicit = parsed.origin("model").is_some();
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let release = release_options(&parsed, &options);
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    if let startup::Command::Multistream(args) = &parsed.command {
        usage(args.validate(&options, &parsed))?;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let startup::Command::Multistream(args) = &parsed.command {
        usage(args.validate(&options, &parsed))?;
    }
    match parsed.command {
        startup::Command::Help => unreachable!("handled by parse_layers"),
        startup::Command::Policy(args) => {
            usage(args.validate())?;
            return policy::run(args);
        }
        startup::Command::Cartridge(_) => unreachable!("handled above"),
        startup::Command::CheckSpec
        | startup::Command::BenchSpec
        | startup::Command::BenchTurbo
        | startup::Command::CheckLoopcd
        | startup::Command::CalibrateLoopcd
        | startup::Command::DiagMechinterp => {
            return Err(eyre::eyre!(
                "`{command}` dispatch on {} is pending command-body wiring",
                backend.name()
            ));
        }
        #[cfg(all(target_os = "linux", feature = "rocm"))]
        startup::Command::Multistream(args) => {
            return gpu::run_multistream(args.into(), &options).map_err(enrich_gpu_error);
        }
        #[cfg(all(
            feature = "serve",
            all(feature = "rocm", feature = "iq3"),
            target_os = "linux"
        ))]
        startup::Command::ForkExact(args) => {
            let mut config: inkspren_core::ForkExactConfig = args.into();
            config.kv_exact = options.kv_exact;
            if let Some(model_str) = config.model.to_str() {
                let (resolved, _) = resolve_model_path(model_str)?;
                config.model = std::path::PathBuf::from(resolved);
            }
            return gpu::local_fork::run(config).map_err(enrich_gpu_error);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Multistream(args) => {
            let release = metal::ReleaseOptions {
                interrupt: args.interrupt,
                interrupt_at: args.interrupt_at,
                peer_kv: args.peer_kv,
                ..release
            };
            return metal_release(ReleaseAction::Multistream, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Debug(debug) => {
            usage(debug.action.validate(&options.reference))?;
            inkspren_metal::diagnostics::diagnostics(debug.action.into(), &options);
            return Ok(());
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Batch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::Batch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::BenchBatch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::BenchBatch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::ProfBatch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::ProfBatch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::CheckBatch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::CheckBatch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::BenchMoeOpt(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::BenchMoeOpt, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Kbatch => return metal_release(ReleaseAction::Kbatch, release, &options, model_explicit),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::KvShareProbe => return metal_release(ReleaseAction::KvShareProbe, release, &options, model_explicit),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::BenchOffload(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::BenchOffload, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Bench256k(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::Bench256k, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Needle10m(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::Needle10m, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::KvProbe(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::KvProbe, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::PersonaCheck(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::PersonaCheck, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::PersonaServe(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::PersonaServe, release, &options, model_explicit);
        }
        startup::Command::Run
        | startup::Command::Chat
        | startup::Command::Serve
        | startup::Command::Bench
        | startup::Command::Check => {}
    }
    resolve_startup(&command, &mut options)?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if command == "serve" {
        return metal_release(ReleaseAction::Serve, release_options(&parsed, &options), &options, model_explicit);
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    inkspren_metal::command(&command, &options).map_err(enrich_core_error)?;
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    gpu::command(&command, &options).map_err(enrich_gpu_error)?;
    Ok(())
}

/// The effective explicitly set shared settings a cartridge action may use.
fn cartridge_settings(parsed: &startup::Parsed) -> cartridge::CartridgeSettings {
    let c = &parsed.startup;
    let explicit = |setting: &str| parsed.origin(setting).is_some();
    cartridge::CartridgeSettings {
        model: explicit("model").then(|| c.model.clone()),
        ctx: c.ctx.filter(|_| explicit("ctx")),
        max_tokens: c.max_tokens,
        prompt: explicit("prompt").then(|| c.prompt.clone()),
        file: c.file.clone(),
        system: explicit("system").then(|| c.system.clone()),
        temp: (explicit("temp") || explicit("greedy")).then(|| parsed.temperature(1.0)),
        top_p: explicit("top_p").then_some(c.top_p),
        effort: explicit("effort").then(|| c.effort.clone()),
        loopcd: c.loopcd.map(Into::into),
        drafter: explicit("drafter").then_some(c.drafter.into()),
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn release_options(parsed: &startup::Parsed, options: &Opts) -> metal::ReleaseOptions {
    use metal::ReleaseOptions;
    let c = &parsed.startup;
    ReleaseOptions {
        adapter: c.adapter.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        port: options.port,
        max_kv: options.max_kv,
        max_ticks: options.max_ticks.unwrap_or(96),
        silence_penalty: options.silence_penalty,
        temp_set: parsed.origin("temp").is_some() || parsed.origin("greedy").is_some(),
        ..Default::default()
    }
}

/// A Metal release mode: its own validation runs before anything is resolved or loaded.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_release(
    action: metal::ReleaseAction,
    release: metal::ReleaseOptions,
    options: &Opts,
    model_explicit: bool,
) -> Result<()> {
    if !model_explicit {
        usage(Err(startup::UsageError::MetalModelRequired))?;
    }
    usage(release.validate(action, &options.reference))?;
    inkspren_metal::commands::run(action.into(), options, &release.into())
}

#[cfg(not(any(
    all(target_os = "macos", feature = "metal"),
    all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )
)))]
compile_error!(
    "inkspren requires the metal feature on macOS or the rocm/cuda feature on Linux"
);

#[cfg(test)]
mod auto_model_tests {
    use super::{auto_target_for_vram, TargetKind, GIB};

    #[test]
    fn auto_target_selects_by_vram() {
        // Both Q4 and IQ3 enabled:
        // 24 GiB GPU (~22 GiB free) -> Q4
        assert_eq!(auto_target_for_vram(Some(22 * GIB), true, true), TargetKind::Q4);
        // 16 GiB GPU (~14.2 GiB free with desktop usage) -> IQ3
        assert_eq!(auto_target_for_vram(Some(14 * GIB), true, true), TargetKind::Iq3);
        // 12 GiB GPU (~11 GiB free) -> IQ2
        assert_eq!(auto_target_for_vram(Some(11 * GIB), true, true), TargetKind::Iq2);
        // Below 10 GiB or unknown VRAM -> falls back to IQ3 until IQ2 has parity
        assert_eq!(auto_target_for_vram(Some(8 * GIB), true, true), TargetKind::Iq3);
        assert_eq!(auto_target_for_vram(None, true, true), TargetKind::Iq3);
        // IQ3-only build never selects Q4 even with 24+ GiB free
        assert_eq!(auto_target_for_vram(Some(22 * GIB), false, true), TargetKind::Iq3);
        assert_eq!(auto_target_for_vram(Some(11 * GIB), false, true), TargetKind::Iq2);
        assert_eq!(auto_target_for_vram(None, false, true), TargetKind::Iq3);
        // Q4-only / Metal builds always default to Q4
        assert_eq!(auto_target_for_vram(Some(14 * GIB), true, false), TargetKind::Q4);
        assert_eq!(auto_target_for_vram(None, true, false), TargetKind::Q4);
    }
}
