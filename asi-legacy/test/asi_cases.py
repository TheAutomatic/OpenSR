# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenSR.asi against OpenSrRuntime.dll driven alone, byte for byte, on the kit sequence, plus the plugin's hand-offs.

python -I asi/test/asi_cases.py <host folder> [--fake] [--frames N] [--only name,...] [--ref-data <kernel folder>]
                                 [--dlss-path <nvngx_dlss.dll>]

<host folder> holds the host and plugins/OpenSR.asi, opensr/ (kernels + an nvngx_dlss*.dll 310.5 or newer):
  --fake: fake_host.dll (the onr_asi stand-in); the smoke loads it and the plugin.
  else:   dxgi.dll = an OptiScaler build with [Plugins] LoadAsiPlugins=true; the smoke runs from that folder (copied
          there), so OptiScaler loads as the exe's dxgi.dll and loads the plugin as in a game.
The reference runs use <build>/stage/OpenSrRuntime.dll (direct mode of the same smoke) with its opensr kernels, or
--ref-data (e.g. the opensr-lds set, when the host's opensr folder holds that set: the RX 7000 path on any GPU). Each case
writes OpenSR.ini. --dlss-path goes to the plugin's DlssPath (the reference runs always read the 310.9.16 copy), so
another nvngx_dlss.dll read in place is compared with it frame by frame.
"""
import os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out")
STAGE = os.path.join(OUT, "rt", "build", "stage") if os.path.isdir(os.path.join(OUT, "rt", "build", "stage")) else None
DLL = os.path.join(OUT, "dll", "nvngx_dlss_310.9.16.dll")
SIZES = {"quality": (1280, 720), "performance": (960, 540), "dlaa": (1920, 1080)}

INI = """[General]
Enabled=true
[OpenSR]
Preset={preset}
Fast={fast}
HistoryFilter={filt}
{tex}AutoExposure=auto
ToggleKey=
DlssPath={dlss}
[Log]
Enabled=true
"""

# name, mode, preset hint, ini preset, fast, filter0, extra smoke args, expected side[, history textures]
# Without the last field the ini says HistoryTexture=false and the reference passes the same options (history in
# buffers). With it: "default" leaves the key out of the ini (the plugin's default, on) and "off" writes false; the
# reference then gives the runtime no options (--noopts), the environment set to the same profile, with OSR_RRL_TEX=0
# for "off": the runtime's own default path.
CASES = [
    ("K", "quality", "K", "auto", False, False, [], "osr"),
    ("L", "quality", "L", "auto", False, False, [], "osr"),
    ("M", "quality", "M", "auto", False, False, [], "osr"),
    ("K-perf", "performance", "K", "auto", False, False, [], "osr"),
    ("M-dlaa", "dlaa", "M", "auto", False, False, [], "osr"),
    ("M-ini", "quality", "K", "M", False, False, [], "osr"),        # the ini's preset over the game's hint
    ("L-fast", "quality", "L", "auto", True, False, [], "osr"),
    ("M-filter0", "quality", "M", "auto", False, True, [], "osr"),
    ("L-def", "quality", "L", "auto", True, True, [], "osr"),        # the defaults (as the OpenNR build): fast, earlier filter
    ("M-def", "quality", "M", "auto", True, True, [], "osr"),
    ("K-ldr", "quality", "K", "auto", False, False, ["--ldr"], "osr"),
    ("K-mvhi", "quality", "K", "auto", False, False, ["--mvhi"], "osr"),
    ("M-ldr", "quality", "M", "auto", False, False, ["--ldr"], "osr"),
    ("M-mvhi", "quality", "M", "auto", False, False, ["--mvhi"], "osr"),
    ("K-tex", "quality", "K", "auto", True, True, [], "osr", "default"),
    ("L-tex", "quality", "L", "auto", True, True, [], "osr", "default"),
    ("M-tex", "quality", "M", "auto", True, True, [], "osr", "default"),
    ("L-tex-perf", "performance", "L", "auto", True, True, [], "osr", "default"),
    ("M-tex-dlaa", "dlaa", "M", "auto", True, True, [], "osr", "default"),
    ("M-tex-ldr", "quality", "M", "auto", True, True, ["--ldr"], "osr", "default"),
    ("L-texoff", "quality", "L", "auto", True, True, [], "osr", "off"),
    ("M-texoff", "quality", "M", "auto", True, True, [], "osr", "off"),
]


def run(args, cwd=None, env=None):
    r = subprocess.run(args, capture_output=True, text=True, cwd=cwd, env=env)
    return r.returncode, (r.stdout + r.stderr).strip()


def same(a, b, n):
    bad = [f for f in range(n) if open(os.path.join(a, "f%04d.rgba16f" % f), "rb").read() != open(os.path.join(b, "f%04d.rgba16f" % f), "rb").read()]
    return bad


def main():
    host = os.path.abspath(sys.argv[1])
    fake = "--fake" in sys.argv
    n = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 8
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    dlss = sys.argv[sys.argv.index("--dlss-path") + 1] if "--dlss-path" in sys.argv else ""
    ref_data = ["--data", sys.argv[sys.argv.index("--ref-data") + 1]] if "--ref-data" in sys.argv else []
    stage = STAGE or sys.exit("no build at out/rt/build")
    smoke = os.path.join(stage, "osr_asi_smoke.exe")
    runs = os.path.join(OUT, "rt", "asi-runs", os.path.basename(host))
    os.makedirs(runs, exist_ok=True)
    if fake:
        drive = [smoke, "ngx"]
        tail = ["--host", os.path.join(host, "fake_host.dll"), "--asi", os.path.join(host, "plugins", "OpenSR.asi")]
        cwd = None
    else:
        shutil.copy2(smoke, os.path.join(host, "osr_asi_smoke.exe"))
        drive = [os.path.join(host, "osr_asi_smoke.exe"), "ngx"]
        tail = []
        cwd = host   # OptiScaler's plugins path is relative to the working folder
    fails = 0
    for name, mode, hint, ip, fast, f0, extra, side, *tex in CASES:
        tex = tex[0] if tex else None
        if only and name not in only:
            continue
        rw, rh = SIZES[mode]
        kit = os.path.join(OUT, "inputs", "sr_city_%s" % mode)
        jf = os.path.join(OUT, "rt", "j", "%s.txt" % mode)
        ref = os.path.join(runs, "ref_" + name)
        got = os.path.join(runs, "asi_" + name)
        os.makedirs(ref, exist_ok=True), os.makedirs(got, exist_ok=True)
        rp = ip if ip != "auto" else hint
        common = [kit, str(rw), str(rh), "1920", "1080", str(n), jf]
        env = None
        opts = (["--fast"] if fast else []) + (["--filter0"] if f0 else [])
        if tex:
            env = {k: v for k, v in os.environ.items() if k not in ("OSR_RRL_FAST", "OSR_RRL_FILTER", "OSR_RRL_TEX")}
            env.update(OSR_RRL_FAST="1" if fast else "0", OSR_RRL_FILTER="0" if f0 else "1")
            if tex == "off":
                env["OSR_RRL_TEX"] = "0"
            opts = ["--noopts"]
        rc1, o1 = run([smoke, "direct"] + common + [ref, "--runtime", os.path.join(stage, "OpenSrRuntime.dll"), "--dlss", DLL,
                                                     "--preset", rp] + ref_data + opts + extra, env=env)
        with open(os.path.join(host, "OpenSR.ini"), "w") as f:
            f.write(INI.format(preset=ip, fast=str(fast).lower(), filt=str(not f0).lower(), dlss=dlss,
                               tex="" if tex == "default" else "HistoryTexture=false\n"))
        log = os.path.join(host, "opensr.log")
        if os.path.exists(log):
            os.remove(log)
        want = side if rc1 == 0 else "host"   # a Create the runtime refuses goes to OptiScaler
        rc2, o2 = run(drive + common + [got, "--preset", hint, "--expect", want] + extra + tail, cwd=cwd)
        if rc2:
            print("%-10s FAIL plugin run: %s" % (name, o2.splitlines()[-1] if o2 else rc2), flush=True)
            fails += 1
            continue
        if rc1:
            print("%-10s runtime refuses (%s); plugin handed it to the host: ok" % (name, o1.splitlines()[-1]), flush=True)
            continue
        bad = same(ref, got, n)
        hist, wrong = "", False
        if tex and hint != "K":   # the runtime's log line of this Create
            text = open(log, encoding="utf-8", errors="replace").read() if os.path.exists(log) else ""
            hist = "textures" if "history in textures" in text else "buffers" if "history in buffers" in text else "?"
            wrong = (hist == "textures") != (tex == "default")
        print("%-10s %s%s%s" % (name, "bit-exact, %d frames" % n if not bad else "DIFFERENT frames %s" % bad,
                                ", history in " + hist if hist else "", " (NOT THE EXPECTED HISTORY)" if wrong else ""), flush=True)
        fails += bool(bad) or wrong

    if not only or "other" in only:   # another feature (RR) is the host's
        rc, o = run(drive + [os.path.join(OUT, "inputs", "sr_city_quality"), "1280", "720", "1920", "1080", "2",
                             os.path.join(OUT, "rt", "j", "quality.txt"), os.path.join(runs, "other"), "--feature", "13", "--expect", "host"] + tail,
                    cwd=cwd)
        os.makedirs(os.path.join(runs, "other"), exist_ok=True)
        print("%-10s %s" % ("other", "ok: the host's handle" if rc == 0 else "FAIL " + o.splitlines()[-1]), flush=True)
        fails += rc != 0
    if not only or "fail" in only:   # a frame without colour: handed to the host, the run goes on
        d = os.path.join(runs, "fail")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(host, "OpenSR.ini"), "w") as f:
            f.write(INI.format(preset="auto", fast="false", filt="true", dlss=dlss, tex=""))
        rc, o = run(drive + [os.path.join(OUT, "inputs", "sr_city_quality"), "1280", "720", "1920", "1080", "6",
                             os.path.join(OUT, "rt", "j", "quality.txt"), d, "--preset", "K", "--expect", "osr", "--fail-at", "3"] + tail, cwd=cwd)
        log = open(os.path.join(host, "OpenSR-plugin.log"), encoding="utf-8", errors="replace").read()
        ok = rc == 0 and "handed to the host" in log
        print("%-10s %s" % ("fail", "ok: handed to the host, run went on" if ok else "FAIL " + (o.splitlines()[-1] if o else "")), flush=True)
        fails += not ok
    print("failures: %d" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
