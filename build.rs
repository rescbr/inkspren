// Build identifier for the startup line: short git rev plus `-dirty` when the tree has changes.
use std::process::Command;

fn main() {
    let out = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
    };
    let rev = out(&["rev-parse", "--short=7", "HEAD"]).unwrap_or_else(|| "unknown".to_owned());
    let dirty = out(&["status", "--porcelain", "--untracked-files=no"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    println!("cargo:rustc-env=INKSPREN_GIT_REV={rev}{}", if dirty { "-dirty" } else { "" });
    for key in ["INKSPREN_GIT_REV"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
}
