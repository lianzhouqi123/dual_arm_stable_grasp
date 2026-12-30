"""Regenerate CoMLA experimental records without a historical results tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = HERE / "frozen"
KERNEL = HERE / "kernel"


def read(path):
    return json.loads(path.read_text())


def libraries(extra=None):
    paths = []
    for site in [extra, Path.home() / ".local/share/comla/py311"]:
        if site and site.is_dir():
            paths.extend(
                [
                    site.resolve(),
                    site.resolve() / "cmeel.prefix/lib/python3.11/site-packages",
                ]
            )
    paths.append(Path.home() / ".local/share/comla/flint-0.9.0")
    return paths


def environment(out, extra=None):
    src = out / "original/source_snapshot"
    env = os.environ.copy()
    paths = [KERNEL, src, ROOT, *libraries(extra)]
    env.update(
        P=str(out),
        S3=str(src),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for n in [3, 5, 6, 7, 8, 9]:
        env[f"H{n}"] = str(KERNEL if n <= 7 else out / f"code/3g{n-5}")
        env[f"R{n}"] = str(
            out / {3: "templates", 5: "dual", 6: "multi"}.get(n, f"3g{n-5}")
        )
    return env


def inputs():
    files = {}
    for key, expected in read(FROZEN / "SOURCE_SNAPSHOT_SHA256.json").items():
        f = FROZEN / "overlay" / key
        if not f.exists():
            f = ROOT / key
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {f}")
        files[key] = f
    return files


def setup(out, env):
    sources = inputs()
    src = Path(env["S3"])
    shutil.copytree(FROZEN, src.parent, ignore=shutil.ignore_patterns("overlay"))
    for key, f in sources.items():
        (src / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, src / key)
    templates = out / "templates/C"
    templates.mkdir(parents=True)
    for tag, job in read(KERNEL / "jobs.json").items():
        source = (
            KERNEL / ("plant.in" if tag.startswith("D") else "dual.in")
        ).read_text()
        for prefix in ["B3", "V23"]:
            (templates / f"{prefix}_{tag}.py").write_text(
                source.replace("__JOB__", repr(job))
            )
    for folder in ["multi", "dual", "3g2", "3g3", "3g4", "logs"]:
        (out / folder).mkdir()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from developsuit.ch5_4_generalization.configuration import prepare;"
            "prepare('multi/scene', cases=['G1','G2','G3','G4'], scenario='circle_with_noise')",
        ],
        env=env,
        cwd=out,
        check=True,
    )


PHASES = ("3g2", "3g3", "3g4", "3h1", "3h2", "3h3", "3h4")
EXPECTED = read(HERE / "expected.json")
TAGS = ["11", "D111", "D211", "G4_11"]


def plan(selected, full):
    phases = set(selected)
    if "3h4" in phases and full:
        phases.add("3h3")
    if "3h3" in phases:
        phases.add("3h2")
    if "3h2" in phases:
        phases.add("3h1")
    jobs = set()
    if "3g2" in phases:
        if full:
            jobs.update(k for k in EXPECTED if k.startswith("3g2/"))
        else:
            jobs.update(f"3g2/{g}/{t}" for g in ["P0", "B3"] for t in ["11", "00"])
    for phase in ["3g3", "3g4"]:
        if phase in phases:
            for key in EXPECTED:
                if key.startswith(phase + "/"):
                    jobs.add(key)
                    jobs.add("3g2/P0/" + key.split("/")[-1])
    if "3h1" in phases:
        jobs.update("3g2/P0/" + t for t in (TAGS + ["00"] if full else ["11"]))
    if "3h4" in phases:
        jobs.update(["3g2/P0/00", "3g2/B3/00", "3h4/P1", "3h4/B1"])
        if full:
            jobs.update(k for k in EXPECTED if k.startswith("3h4/"))
            jobs.update(
                "3g2/P0/" + t for t in ["G4_00", "D100", "D200", "D511", "D611", "D711"]
            )
            jobs.add("3g2/B3/G4_00")
    return sorted(phases), sorted(jobs)


def location(out, key):
    if key.startswith("3h4"):
        return next((out / "3h4/raw" / key.split("/")[1]).rglob("ctrl.npy")).parent
    phase, g, t = key.split("/")
    if g in ["B3", "F11"]:
        if t.startswith("G"):
            return out / "multi" / f"{t[:2]}_{g}_{t[-2:]}"
        phase = "dual"
    return (
        out
        / phase
        / g
        / (t if t.startswith("G") else ("B3_" if g == "B3" else "V23_") + t)
    )


def command(key):
    if key.startswith("3h4"):
        return ["worker", key.split("/")[1]]
    phase, g, t = key.split("/")
    if g in ["B3", "F11"]:
        if t.startswith("G"):
            return ["worker6", t[:2], g, t[-2:]]
        return ["worker5", g, t]
    return ["worker" + str(5 + int(phase[-1])), g, t]


def verify(out, key):
    from records import fingerprint

    found = fingerprint(location(out, key))
    bad = [signal for signal in found if found[signal] != EXPECTED[key][signal]]
    if bad:
        raise ValueError(f"{key} differs from historical record: {bad}")
    return found


def summary(out, keys):
    from records import force_rms

    results = {}
    for key in keys:
        if key.startswith("3h4"):
            name = key.split("/")[1]
            zero = (
                "3g2/"
                + ("B3/" if name.startswith("B") else "P0/")
                + (
                    "G4_00"
                    if name.startswith("G") or name == "BG"
                    else name + "00" if name in ["D1", "D2"] else "00"
                )
            )
        else:
            phase, g, t = key.split("/")
            if t.endswith("00"):
                continue
            zero = f"{phase}/{g}/" + (
                t[:-2] + "00" if t.startswith(("G", "D")) else "00"
            )
        if zero in keys:
            results[key] = dict(
                zero=zero, JF_N=force_rms(location(out, key), location(out, zero))
            )
    return results


def execute(out, env, phases, keys, full, workers):
    from concurrent.futures import ThreadPoolExecutor

    code = out / "code"
    for phase in PHASES[1:]:
        shutil.copytree(
            HERE / phase, code / phase, ignore=shutil.ignore_patterns("__pycache__")
        )
    env.update(
        HH=str(code / "3h1"),
        H2H=str(code / "3h2"),
        H3H=str(code / "3h3"),
        R1H=str(out / "3h1"),
        R2H=str(out / "3h2"),
        FULL=str(int(full)),
        WORKERS=str(workers),
    )
    window_names = [
        "11_100",
        "11_8500",
        "11_12000",
        "11_14420",
        "D111_12000",
        "D211_12000",
        "G4_11_12000",
    ]
    blocks = window_names if full else ["11_100", "11_12000"]
    (code / "3h2/configuration.json").write_text(json.dumps(dict(jobs=blocks)))
    for phase in phases:
        if phase.startswith("3h"):
            for sub in [
                "logs",
                "snap",
                "raw",
                "mat",
                "replay",
                "steps",
                "fine",
                "local",
            ]:
                (out / phase / sub).mkdir(parents=True)

    def call(phase, script, *args):
        cwd = KERNEL if phase == "3g2" else code / phase
        e = dict(env, RR=str(out / phase))
        if phase == "3g4":
            e["PYTHONPATH"] = str(code / "3g3") + os.pathsep + env["PYTHONPATH"]
        name = "_".join([phase, script, *args])
        print(name, flush=True)
        log = out / "logs" / (name + ".log")
        with log.open("w") as stream:
            rc = subprocess.call(
                [sys.executable, "-u", script + ".py", *args],
                env=e,
                cwd=cwd,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if rc:
            raise RuntimeError(f"{name} failed ({rc}), see {log}")

    def batch(fn, items, limit=workers):
        with ThreadPoolExecutor(min(workers, limit)) as pool:
            for result in pool.map(fn, items):
                yield result

    def run(key):
        call(key[:3], *command(key))
        return key, verify(out, key)

    checked = {}

    def group(items):
        for k, v in batch(run, items):
            checked[k] = v
            (out / "verified.json").write_text(json.dumps(checked, indent=2))

    for phase in PHASES[:3]:
        items = [k for k in keys if k.startswith(phase)]
        for mode in ["P0_REF", "REF", "L"]:
            group([k for k in items if k.split("/")[1] == mode])
        group([k for k in items if k not in checked])
    if "3h1" in phases:
        call("3h1", "digital")
        list(
            batch(
                lambda t: call("3h1", "replay", t), TAGS + ["00"] if full else ["11"], 2
            )
        )
        call("3h1", "analyse")
        if full:
            call("3h1", "ordered")
            variants = []
            for level in ["95", "105", "98", "102"]:
                (out / "3h1" / level).mkdir()
                variants.extend(
                    (level, g, t) for g in ["B3", "P0"] for t in ["11", "00"]
                )
            list(batch(lambda args: call("3h1", "local", *args), variants))
    if "3h2" in phases:
        shutil.copy(code / "3h1/storage_matrices.json", code / "3h2")
        call("3h2", "mech")
        list(batch(lambda t: call("3h2", "replay", t), TAGS if full else ["11"], 2))
    if "3h3" in phases:
        call("3h3", "replay", "11")
        call("3h3", "matrix")
        call("3h3", "strict_root")
    if "3h4" in phases:
        for sub in ["key", "waves"]:
            (code / "3h4" / sub).mkdir()
        call("3h4", "digital")
        if full:
            call("3h4", "old")
        group([k for k in keys if k.startswith("3h4/")])
        call("3h4", "direct")
        if full:
            for script in ["collect", "results4", "lift", "stable", "metric4"]:
                call("3h4", script)
    from records import diagnostic_checks

    names = diagnostic_checks(out, phases, full)
    (out / "diagnostics_verified.json").write_text(json.dumps(names, indent=2))
    (out / "summary.json").write_text(json.dumps(summary(out, checked), indent=2))
    print(f"Verified {len(checked)} trajectories. Output: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--phase", choices=PHASES, action="append")
    group.add_argument("--all", action="store_true")
    group.add_argument(
        "--check",
        action="store_true",
        help="Check all dependencies and frozen sources without simulation",
    )
    group.add_argument(
        "--verify",
        type=Path,
        help="Read-only validation of a previous output directory",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include all historical branches and windows",
    )
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument(
        "--deps", type=Path, help="Additional site-packages directory for python-flint"
    )
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    parser.add_argument(
        "--plan", action="store_true", help="Only print selected cases and dependencies"
    )
    args = parser.parse_args()
    for folder in reversed(libraries(args.deps)):
        sys.path.insert(1, str(folder))
    if args.verify:
        from records import diagnostic_checks

        out = args.verify.resolve()
        config = read(out / "plan.json")
        for key in config["keys"]:
            verify(out, key)
        names = diagnostic_checks(out, config["phases"], config["full"])
        print(
            f"Verified {len(config['keys'])} trajectories and {len(names)} diagnostic files"
        )
        return
    phases, keys = plan(PHASES if args.all or args.check else args.phase, args.full)
    config = dict(phases=phases, full=args.full, records=len(keys), keys=keys)
    if args.plan:
        print(json.dumps(config, indent=2))
        return
    from datetime import datetime

    out = (
        args.out
        or ROOT
        / "results/comla_reproduction"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    env = environment(out, args.deps)
    versions = ["mujoco", "pinocchio", "numpy", "scipy", "sympy"]
    if "3h4" in phases:
        versions.append("flint")
    probe = (
        "import "
        + ",".join(versions)
        + ",json;print(json.dumps({k:globals()[k].__version__ for k in "
        + repr(versions)
        + "}))"
    )
    try:
        config["versions"] = json.loads(
            subprocess.check_output([sys.executable, "-c", probe], env=env, cwd=ROOT)
        )
    except subprocess.CalledProcessError:
        parser.error(
            "Check requirements.txt and --deps in analysis/comla_reproduction/README.md"
        )
    if (
        config["versions"]["mujoco"] != "3.11.0"
        or config["versions"]["pinocchio"] != "4.1.0"
    ):
        parser.error("Requires mujoco==3.11.0 and pin==4.1.0")
    if args.check:
        for folder in [KERNEL, *(HERE / phase for phase in PHASES[1:])]:
            for file in folder.glob("*.py"):
                compile(file.read_bytes(), str(file), "exec")
        cases = read(KERNEL / "jobs.json")
        for name in ("dual", "plant"):
            template = (KERNEL / f"{name}.in").read_text()
            for tag, spec in cases.items():
                if tag.startswith("D") == (name == "plant"):
                    compile(template.replace("__JOB__", repr(spec)), tag, "exec")
        for key in plan(PHASES, True)[1]:
            if set(EXPECTED[key]) != {"q", "tau", "weld", "sites"}:
                raise ValueError(f"Incomplete fingerprint: {key}")
        print(config["versions"])
        print(
            f"Verified {len(inputs())} source files. Loaded fingerprints for {len(EXPECTED)} trajectories."
        )
        return
    print(out, flush=True)
    setup(out, env)
    (out / "plan.json").write_text(json.dumps(config, indent=2))
    execute(out, env, phases, keys, args.full, args.workers)


if __name__ == "__main__":
    main()
