#!/usr/bin/env python3
"""Reproducible engine runs: `tools/run_recipe.py recipes/<name>.toml`

One file, one run, repeated `warmup` (discarded) + `repeat` (timed) times, per prompt and per
variant. Python 3.11+ stdlib only. Every recipe invocation writes `runs/<utc-timestamp>-<name>/`
with the exact argv, the env delta, stdout, stderr, exit code, wall time and machine provenance.
The environment is a clean slate: every inherited `INK*` / `INKSPREN__*` variable is dropped, then
`INK_ASSET_CACHE` and `INK_OFFLINE=1` are set; a recipe can change neither, and nothing is ever
downloaded. Recipe keys are documented in recipes/README.md.

Options: --cache DIR, --repeat N, --list.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPES = ROOT / "recipes"
DEFAULT_CACHE = Path("~/ai-models/inkspren").expanduser()
DEFAULT_PCIE_CHECK = Path("~/Projects/inkspren-scratch/pcie-link-check.py").expanduser()
FORCED_ENV = {"INK_ASSET_CACHE": None, "INK_OFFLINE": "1"}  # cache is filled from --cache
DEFAULT_SUMMARY = (r"tok/s|token_digests|decode: drafter|W4_kept=|prompt \d+ tok|test result:|^ok$|FAILED"
                   r"|end-to-end|host overhead|crossing")
LONG_PROMPT = ROOT / "ref" / "long_prompt.txt"


class RecipeError(Exception):
    pass


def log(msg: str = "") -> None:
    print(msg, flush=True)


# --- provenance ---------------------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return "?"


def _int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


_GPU_NAMES: dict[str, str] = {}


def _pci_names() -> dict[str, str]:
    """Bus number -> GPU name; the pcie-link-check report wins over lspci."""
    if _GPU_NAMES:
        return _GPU_NAMES
    lspci = shutil.which("lspci")
    if not lspci:
        return {}
    try:
        out = subprocess.run([lspci, "-mm", "-D"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    names = {}
    for line in out.splitlines():
        try:
            slot, cls, _, name = re.findall(r'"([^"]*)"', line)[:4]
        except (ValueError, IndexError):
            continue
        if cls.startswith("03"):
            names[str(int(slot.split(":")[1]))] = name
    return names


def gpus() -> list[dict]:
    """Per-GPU name, clock, temperature and power from sysfs (amdgpu), by PCI bus."""
    names = _pci_names()
    out = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        dev = card / "device"
        if not (dev / "gpu_busy_percent").exists() or not any((dev / "hwmon").glob("hwmon*/power1_average")):
            continue  # not a discrete GPU with clock and power reporting
        bus = dev.resolve().name.split(":")[1].lower()
        entry = {
            "card": card.name,
            "pci_bus": bus,
            "name": names.get(bus.lstrip("0") or "0", f"{_read(dev / 'vendor')}:{_read(dev / 'device')}"),
            "busy_pct": _read(dev / "gpu_busy_percent"),
            "dpm_level": _read(dev / "power_dpm_force_performance_level"),
            "sclk_levels": _read(dev / "pp_dpm_sclk").replace("\n", "; "),
        }
        hw = sorted((dev / "hwmon").glob("hwmon*"))
        if hw:
            h = hw[0]
            temps = {}
            for t in h.glob("temp*_label"):
                v = _int(_read(h / t.name.replace("_label", "_input")))
                if v is not None:
                    temps[_read(t).split()[0]] = v // 1000
            entry["temp_c"] = temps
            for key, src, div in (("sclk_mhz", "freq1_input", 1_000_000), ("power_w", "power1_average", 1_000_000)):
                v = _int(_read(h / src))
                entry[key] = v // div if v is not None else None
        out.append(entry)
    return out


def rocm_version() -> str:
    for exe in ("hipconfig", "hipcc"):
        if shutil.which(exe):
            try:
                r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20)
                for line in (r.stdout + r.stderr).splitlines():
                    if re.search(r"\d+\.\d+", line):
                        return f"{exe}: {line.strip()}"
            except (OSError, subprocess.SubprocessError):
                pass
    for p in ("/opt/rocm/.info/version", "/usr/share/rocm/.info/version", "/usr/lib/hip/.info/version",
              "/usr/lib64/rocm/.info/version"):
        if Path(p).exists():
            return _read(Path(p))
    for p in ("/usr/lib/hipvs/.hipVersion", "/usr/share/rocm/hipvers/.hipVersion"):
        if Path(p).exists():
            return "hip " + _read(Path(p))
    return "unknown"


def git_state() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"rev": git("rev-parse", "--short=7", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def pcie(check: Path) -> dict | None:
    if not check.exists():
        return None
    try:
        r = subprocess.run([sys.executable, str(check), "--json"], capture_output=True, text=True, timeout=60)
        report = json.loads(r.stdout) if r.stdout.strip() else None
        for e in report or []:
            if isinstance(e, dict) and "bdf" in e and "name" in e:
                _GPU_NAMES[str(int(e["bdf"].split(":")[0]))] = e["name"]
        return {"exit": r.returncode, "stderr": r.stderr[-2000:], "report": report}
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return {"error": str(e)}


def inkspren_running() -> list[str]:
    found = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            exe = os.readlink(p / "exe")
        except OSError:
            continue
        if Path(exe).name == "inkspren":
            found.append(f"pid {p.name} ({exe})")
    return found


# --- recipe -------------------------------------------------------------------------------------


def long_prompt(tokens: int) -> str:
    """Same construction as benchmarks/engine/run_rocm_matrix.py::build_prefill_prompt."""
    base = LONG_PROMPT.read_text(encoding="utf-8")
    if tokens <= 64:
        return "Summarize the key tradeoff between sliding-window attention and full attention in two sentences."
    if tokens <= 2600:
        return base
    reps = max(1, round(tokens / 2394))
    chunks = [f"\n\n### Archive Section {i + 1:03d} (Checksum {hashlib.sha1(str(i).encode()).hexdigest()[:8]})\n{base}"
              for i in range(reps)]
    chunks.append("\n\nBriefly state the section number of the final archive section above.")
    return "".join(chunks)


def load(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            r = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise RecipeError(f"{path.name}: {e}") from e
    unknown = set(r) - {"about", "program", "args", "env", "assets", "prompts", "prompt_tokens", "warmup", "repeat",
                        "pre", "post", "ready", "client", "summary", "variant", "parity", "parity_files", "timeout"}
    if unknown:
        raise RecipeError(f"{path.name}: unknown key(s) {', '.join(sorted(unknown))}")
    types = {"program": str, "args": list, "env": dict, "assets": list, "prompts": list, "prompt_tokens": list,
             "warmup": int, "repeat": int, "pre": list, "post": list, "ready": str, "client": dict, "summary": str,
             "variant": list, "parity": bool, "parity_files": list, "timeout": (int, float), "about": str}
    for k, t in types.items():
        if k in r and not isinstance(r[k], t):
            raise RecipeError(f"{path.name}: `{k}` has the wrong type")
    for v in r.get("variant", []):
        if set(v) - {"name", "env", "args", "client_args"} or "name" not in v:
            raise RecipeError(f"{path.name}: [[variant]] takes name, env, args, client_args")
    if "client" in r and set(r["client"]) - {"program", "args"}:
        raise RecipeError(f"{path.name}: [client] takes program and args")
    envs = [r.get("env", {}), *[v.get("env", {}) for v in r.get("variant", [])]]
    for e in envs:
        if not all(isinstance(x, (str, int, float)) for x in e.values()):
            raise RecipeError(f"{path.name}: env values must be scalars")
        bad = sorted(set(e) & FORCED_ENV.keys())
        if bad:
            raise RecipeError(f"{path.name}: a recipe may not set {', '.join(bad)}")
    r.setdefault("program", "target/release/inkspren")
    r.setdefault("args", [])
    r.setdefault("env", {})
    r.setdefault("assets", [])
    r.setdefault("warmup", 0)
    r.setdefault("repeat", 1)
    r.setdefault("pre", [])
    r.setdefault("post", [])
    r.setdefault("parity", False)
    r.setdefault("timeout", 3600)
    r.setdefault("summary", DEFAULT_SUMMARY)
    r["variants"] = r.get("variant") or [{"name": "default"}]
    r["name"] = path.stem
    r["path"] = path
    return r


def prompts_of(r: dict, run_dir: Path) -> list[dict]:
    out = [{"id": f"p{i}", "prompt": text, "ctx": None} for i, text in enumerate(r.get("prompts", []))]
    out += [{"id": f"prefill_{n}", "prompt": long_prompt(n), "ctx": max(4096, n + 2048)} for n in r.get("prompt_tokens", [])]
    if not out:
        out = [{"id": "p0", "prompt": "", "ctx": None}]
    for p in out:
        p["file"] = run_dir / f"{p['id']}.txt"
        p["file"].write_text(p["prompt"], encoding="utf-8")
    return out


def fill(arg, sub: dict) -> str:
    """Substitutes the recipe placeholders that `sub` defines; leaves others (`{out}`, `{i}`) alone."""
    text = str(arg)
    return text.format(**sub) if any("{" + key + "}" in text for key in sub) else text


def clean_env(cache: Path, delta: dict) -> tuple[dict, dict]:
    env = {k: v for k, v in os.environ.items() if not (k.startswith("INK") or k.startswith("INKSPREN__"))}
    forced = dict(FORCED_ENV, INK_ASSET_CACHE=str(cache))
    env.update(forced)
    env.update({k: str(v) for k, v in delta.items()})
    return env, {**forced, **{k: str(v) for k, v in delta.items()}}


def asset_missing(cache: Path, names: list[str]) -> list[str]:
    return [n for n in names if not (cache / n).exists() and not any(True for _ in cache.rglob(n))]


def fingerprint(text: str) -> str:
    """What `parity` compares: serve_bench token digests when present, else the text itself."""
    for line in reversed(text.splitlines()):
        if '"token_digests"' in line:
            try:
                rec = json.loads(line[line.index("{"):])
                return json.dumps(rec["token_digests"])
            except ValueError:
                pass
    return "\n".join(l.rstrip() for l in text.splitlines())


def exec_shell(cmd: str, env: dict) -> dict:
    argv = shlex.split(cmd)
    t0 = time.monotonic()
    rec = {"cmd": cmd, "argv": argv}
    try:
        p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        rec.update(exit=p.returncode, stdout=p.stdout[-4000:], stderr=p.stderr[-4000:])
    except (OSError, subprocess.SubprocessError) as e:
        rec.update(exit=-1, stdout="", stderr=str(e))
    rec["wall_s"] = round(time.monotonic() - t0, 3)
    return rec


class Server:
    """A long-lived program (serve) whose stdout/stderr are collected while a client runs against it."""

    def __init__(self, argv: list[str], env: dict, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "argv.json").write_text(json.dumps(argv, indent=1))
        self.dest, self.out, self.err = dest, [], []
        self.t0 = time.monotonic()
        self.proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for src, sink in ((self.proc.stdout, self.out), (self.proc.stderr, self.err)):
            threading.Thread(target=lambda s=src, k=sink: k.extend(l.decode(errors="replace") for l in iter(s.readline, b"")),
                             daemon=True).start()

    def wait_ready(self, pattern: str, timeout: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if any(pattern in l for l in self.err):
                return
            if self.proc.poll() is not None:
                raise RecipeError(f"server exited with {self.proc.returncode} before `{pattern}`")
            time.sleep(0.05)
        raise RecipeError(f"timed out waiting for `{pattern}`")

    def close(self) -> dict:
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        time.sleep(0.2)
        out, err = "".join(self.out), "".join(self.err)
        (self.dest / "stdout").write_text(out)
        (self.dest / "stderr").write_text(err)
        return {"exit": self.proc.returncode, "wall_s": round(time.monotonic() - self.t0, 3),
                "stdout_sha256": hashlib.sha256(out.encode()).hexdigest(),
                "stderr_sha256": hashlib.sha256(err.encode()).hexdigest()}


def run_client(c: dict, env: dict, timeout: float) -> dict:
    try:
        p = subprocess.run(c["argv"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        return {"argv": c["argv"], "exit": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.SubprocessError) as e:
        return {"argv": c["argv"], "exit": -1, "stdout": "", "stderr": f"run_recipe: {e}"}


def program_run(argv: list[str], env: dict, dest: Path, timeout: float, summary_re: re.Pattern) -> dict:
    """One plain process: its summary lines come from stderr."""
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        out, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, err, code = "", f"run_recipe: timed out after {timeout:.0f} s", -1
    except OSError as e:
        out, err, code = "", f"run_recipe: {e}", -1
    dest.mkdir(parents=True, exist_ok=True)
    save_text(dest, "argv.json", json.dumps(argv, indent=1))
    save_text(dest, "stdout", out)
    save_text(dest, "stderr", err)
    return {"argv": argv, "mode": "program", "exit": code, "ok": code == 0, "wall_s": round(time.monotonic() - t0, 3),
            "summary": [l for l in err.splitlines() + out.splitlines() if summary_re.search(l)],
            "stdout_sha256": hashlib.sha256(out.encode()).hexdigest(), "fingerprint": fingerprint(out),
            "error": None if code == 0 else ((err.strip().splitlines() or ["program failed"])[-1])}


def client_runs(server_argv: list[str], client_argv: list[str], env: dict, dest: Path, ready: str, warmup: int,
                repeat: int, timeout: float, summary_re: re.Pattern) -> list[dict]:
    """Start the server once; run the client warmup + repeat times against it; stop it."""
    server = Server(server_argv, env, dest / "server")
    dest.mkdir(parents=True, exist_ok=True)
    client_argv = [arg.replace("{out}", str(dest)) for arg in client_argv]  # per-run output path
    plain_argv = list(client_argv)
    recs = []
    try:
        server.wait_ready(ready, 240.0)
        for i in range(warmup + repeat):
            timed = i >= warmup
            name = f"client_{'t' if timed else 'w'}{i - warmup if timed else i}"
            # `{i}` in client args is the pass number, so repeated passes can vary their inputs.
            c = run_client({"argv": [arg.replace("{i}", str(i - warmup)) for arg in plain_argv]}, env, timeout)
            save_text(dest, f"{name}.stdout", c["stdout"])
            save_text(dest, f"{name}.stderr", c["stderr"])
            summary = [l for l in (c["stdout"] + c["stderr"]).splitlines() if summary_re.search(l)]
            # The pass number and request count select the request set: both identify a parity case.
            first = next((json.loads(l[l.index("{"):]) for l in c["stdout"].splitlines() if l.startswith("{")), {})
            recs.append({"argv": c["argv"], "mode": "client", "timed": timed, "case": f"{i - warmup}/{first.get('n', 0)}", "exit": c["exit"], "ok": c["exit"] == 0, "summary": summary,
                         "fingerprint": fingerprint("\n".join(summary)),
                         "error": None if c["exit"] == 0 else (c["stderr"].strip().splitlines() or ["client failed"])[-1]})
    except RecipeError as e:
        recs.append({"argv": client_argv, "mode": "client", "timed": True, "exit": None, "ok": False, "summary": [], "fingerprint": "", "error": str(e)})
    finally:
        state = server.close()
    for rec in recs:
        rec["server"] = state
        rec["server_summary"] = [l for l in "".join(server.err).splitlines() if summary_re.search(l)]
    return recs


def save_text(dest: Path, name: str, text: str) -> None:
    (dest / name).write_text(text)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recipe", nargs="?", help="recipes/<name>.toml, <name> or a path")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="model cache (default ~/ai-models/inkspren)")
    ap.add_argument("--pcie-check", type=Path, default=DEFAULT_PCIE_CHECK, help="pcie-link-check.py location")
    ap.add_argument("--repeat", type=int, help="override the recipe's `repeat`")
    ap.add_argument("--list", action="store_true", help="list the recipes and exit")
    a = ap.parse_args(argv)

    if a.list:
        for p in sorted(RECIPES.glob("*.toml")):
            try:
                r = load(p)
                log(f"{p.stem:36s} {r.get('about', '')}")
            except RecipeError as e:
                log(f"{p.stem:36s} INVALID: {e}")
        return 0
    if not a.recipe:
        ap.error("a recipe is required")
    cand = [RECIPES / f"{a.recipe}.toml", RECIPES / a.recipe, Path(a.recipe)]
    path = next((c for c in cand if c.is_file()), None)
    if path is None:
        log(f"run_recipe: no such recipe: {a.recipe}")
        return 2
    try:
        r = load(path)
    except RecipeError as e:
        log(f"run_recipe: {e}")
        return 2
    repeat = a.repeat if a.repeat is not None else r["repeat"]
    timeout = float(r["timeout"])
    summary_re = re.compile(r["summary"])
    log(f"run_recipe: {r['name']}" + (f" — {r['about']}" if r.get("about") else ""))

    # Pre-flight: nothing else on the GPUs, every asset already in the cache.
    running = inkspren_running()
    if running:
        log("run_recipe: refusing to start, inkspren is already running: " + "; ".join(running))
        return 3
    missing = asset_missing(a.cache, r["assets"])
    if missing:
        log(f"run_recipe: asset(s) missing from the model cache {a.cache}: {', '.join(missing)}")
        return 3
    def resolve(name: str) -> str:
        """A name with a slash is a path relative to the repo root; a bare name comes from PATH."""
        return str(ROOT / name) if "/" in name else name

    prog = resolve(r["program"])
    client_prog = r.get("client") and resolve(r["client"].get("program", "python3"))
    for label, exe in (("program", prog), ("client", client_prog)):
        if exe is None:
            continue
        if "/" in exe and not Path(exe).exists():
            log(f"run_recipe: {label} not found: {exe}")
            return 2
        if "/" not in exe and shutil.which(exe) is None:
            log(f"run_recipe: {label} not on PATH: {exe}")
            return 2

    run_dir = ROOT / "runs" / f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{r['name']}"
    pcie_report = pcie(a.pcie_check)  # first: its report also names the GPUs
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "recipe": r["name"], "recipe_text": path.read_text(), "repeat": repeat, "cache": str(a.cache),
        "before": {"gpus": gpus(), "pcie": pcie_report},
        "provenance": {"git": git_state(), "kernel": platform.release(), "hostname": platform.node(),
                       "machine": platform.machine(), "rocm": rocm_version(), "python": platform.python_version()},
        "pre": [], "post": [], "runs": [],
    }
    for label, exe in (("program", prog), ("client_program", client_prog)):
        p = Path(exe) if exe and "/" in exe else (Path(shutil.which(exe)) if exe else None)
        if p is not None and p.exists():
            manifest[label] = {"path": str(p.resolve()), "mtime": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).isoformat(),
                               "bytes": p.stat().st_size}

    def flush() -> None:
        (run_dir / "run.json").write_text(json.dumps(manifest, indent=1) + "\n")

    log(f"run_recipe: git {manifest['provenance']['git']['rev']}{'-dirty' if manifest['provenance']['git']['dirty'] else ''}"
        f" — run directory {run_dir}")
    flush()
    failed = False
    try:
        env, _ = clean_env(a.cache, {})
        for cmd in r["pre"]:
            rec = exec_shell(cmd, env)
            manifest["pre"].append(rec)
            flush()
            if rec["exit"] != 0:
                log(f"run_recipe: `pre` failed ({rec['exit']}): {cmd}\n{rec['stderr'].strip()}")
                failed = True
        if not failed:
            prompts = prompts_of(r, run_dir)
            for v in r["variants"]:
                base_env, env_delta = clean_env(a.cache, {**r["env"], **v.get("env", {})})
                for p in prompts:
                    sub = {"prompt": p["prompt"], "prompt_file": str(p["file"]), "prompt_id": p["id"], "ctx": str(p["ctx"] or "")}
                    argv = [str(prog), *[str(x).format(**sub) for x in [*r["args"], *v.get("args", [])]]]
                    cargv = ([str(client_prog), *[fill(x, sub) for x in [*r["client"].get("args", []), *v.get("client_args", [])]]]
                             if r.get("client") else None)
                    for i in range(1 if cargv else r["warmup"] + repeat):
                        timed = cargv is not None or i >= r["warmup"]
                        kind = (f"t{i - r['warmup']}" if timed else f"w{i}") if not cargv else "passes"
                        dest = run_dir / f"{len(manifest['runs']):02d}-{v['name']}-{p['id']}-{kind}"
                        recs = (client_runs(argv, cargv, base_env, dest, r.get("ready", "Messages ready at"), r["warmup"], repeat,
                                            timeout, summary_re)
                                if cargv else [program_run(argv, base_env, dest, timeout, summary_re)])
                        for rec in recs:
                            rec.update(variant=v["name"], prompt=p["id"], env_delta=env_delta)
                            if "timed" not in rec:
                                rec["timed"] = i >= r["warmup"]
                            # Files the program wrote (parity_files) are kept with the run and hashed into its fingerprint.
                            hashes = []
                            for pattern in r.get("parity_files", []):
                                src = Path(pattern.format(**sub))
                                if src.is_file():
                                    shutil.move(str(src), dest / src.name)
                                    hashes.append(f"{src.name}:{hashlib.sha256((dest / src.name).read_bytes()).hexdigest()}")
                            if hashes:
                                rec["files"] = hashes
                                rec["fingerprint"] = repr([rec.get("fingerprint"), hashes])
                            if not rec["timed"]:
                                rec["fingerprint"] = None
                            manifest["runs"].append(rec)
                            flush()
                            log(f"  [{v['name']}/{p['id']}] {'run' if rec['timed'] else 'warmup'}: "
                                f"{'ok' if rec['ok'] else 'FAILED'}, exit {rec['exit']}")
                            for line in rec["summary"]:
                                log(f"      {line.strip()[:400]}")
                            if not rec["ok"]:
                                log(f"      {rec.get('error')}")
                                failed = True
                        if failed:
                            break
                    if failed:
                        break
                if failed:
                    break
            if r["parity"] and not failed:
                # Per case (prompt; with a client also its pass number, which selects the
                # request set): every timed run of every variant and repeat must carry the same tokens.
                by_prompt: dict[str, list] = {}
                for x in manifest["runs"]:
                    if x["timed"]:
                        by_prompt.setdefault(f"{x['prompt']}/{x.get('case', 0)}", []).append(x)
                bad = [pid for pid, xs in by_prompt.items() if len({x["fingerprint"] for x in xs}) != 1]
                if not by_prompt or bad:
                    failed = True
                    log(f"run_recipe: PARITY FAILED — runs differ for {', '.join(bad) or 'no timed runs'}")
                else:
                    log(f"run_recipe: parity OK — {sum(len(x) for x in by_prompt.values())} timed runs "
                        f"identical per prompt across {len(by_prompt)} prompt(s)")
    finally:
        env, _ = clean_env(a.cache, {})
        for cmd in r["post"]:
            rec = exec_shell(cmd, env)
            manifest["post"].append(rec)
            if rec["exit"] != 0:
                log(f"run_recipe: `post` failed ({rec['exit']}): {cmd}\n{rec['stderr'].strip()}")
        manifest["after"] = {"gpus": gpus()}
        flush()
    # Throughput figures per variant: the client's "tok_s" for serve, "generated N tok @ X tok/s" for `run`.
    stats: dict[str, list[float]] = {}
    for x in manifest["runs"]:
        if not x["timed"]:
            continue
        pattern = r'"tok_s": ([\d.]+)' if x["mode"] == "client" else r"generated \d+ tok @ ([\d.]+) tok/s"
        for line in x.get("summary", []):
            for m in re.finditer(pattern, line):
                stats.setdefault(x["variant"], []).append(float(m.group(1)))
    manifest["tok_s"] = {k: {"mean": round(sum(v) / len(v), 2), "min": min(v), "max": max(v), "n": len(v)} for k, v in stats.items() if v}
    flush()
    for k, v in manifest["tok_s"].items():
        log(f"run_recipe: [{k}] mean {v['mean']:.2f} tok/s (min {v['min']:.2f}, max {v['max']:.2f}, n={v['n']})")
    log(f"run_recipe: {'FAILED' if failed else 'done'} — {run_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
