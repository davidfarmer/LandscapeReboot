#!/usr/bin/env python3
"""campaign.py -- manage a search of an L-function landscape on a Slurm cluster.

A campaign is one directory holding everything about one search: the settings, the grid of
start points, the Slurm job files, the candidates found, and the two rounds of refinement.
campaign.py does the bookkeeping only (it runs in seconds on the login node); the
computing is done by lsearch.py and refine_step.py in one-core Slurm jobs.  It never
submits anything: it writes job files and lists of 'sbatch' lines, and you decide how many
to submit, so the number of jobs stays under the cluster's limits.

    campaign.py init DIR --rect L1MIN,L1MAX,L2MIN,L2MAX --step 0.1 --known FILE
    campaign.py search-jobs DIR --next 1000         write jobs for the next 1000 start points
    campaign.py status DIR                          what is done, queued, unfinished, found
    campaign.py search-jobs DIR --retry             again, on medium, those that did not finish
    campaign.py collect DIR                         new L-points, duplicates removed
    campaign.py refine-jobs DIR A                   round A: refine each new point to 1e-10
                                                    (on the medium queue)
    campaign.py refine-jobs DIR B                   round B: one more refine_step.py step
    campaign.py merge DIR                           final.jsonl: each new point, most refined

Every command looks at what is already on disk, so it can be rerun at any time and only does
what is missing.  Each 'search-jobs' or 'refine-jobs' prints one command to submit what it
wrote ('source DIR/.../submit-NNN'); that file sources lists of at most 100 sbatch lines.

The bookkeeping commands (everything but the jobs) need no mpmath, so they run with the
login node's plain python3; only the jobs load the Python module (python_setup).

Landscape: R0R0R0N1 for now.  The grid keeps only points with lambda1 >= lambda2 >= 0 (the
region the old data uses: every other point is a reordering or the dual of one there).

Files in DIR:
  campaign.json        the settings (written by init; may be edited by hand)
  grid.txt             the start points: number, lambda1, lambda2
  search/jobs/sNNNNN   one Slurm job per start point; search/lists, search/submit-NNN
  search/finds/        new L-points found by each search job (data format)
  search/logs/         one JSON line per candidate, per search job
  newpoints.jsonl      the distinct new L-points (written by collect), P0001, P0002, ...
  refineA/, refineB/   jobs, lists, outputs (out/P0001.jsonl), and logs of the two rounds
  final.jsonl          each new L-point at its most refined (written by merge); it can be
                       given to --known in the next campaign
  slurm/               the Slurm stdout and stderr of every job
"""

import argparse
import getpass
import glob
import json
import os
import re
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEFAULTS = {
    "landscape": "R0R0R0N1",
    "python_setup": "module load python/3.13-farmer",
    "mail": "davidwfarmer@gmail.com",
    "mem_per_cpu": 8192,
    "queues": ["short", "short", "medium"],      # by list of jobs: 2/3 short, 1/3 medium
    "retry_queue": "medium",
    "round_a_queue": "medium",                   # round A refines to 1e-10: long jobs
    "batch_size": 100,
    "search_args": "--conductor 1 --boxsize 1e-3 --accuracy 8 --working-precision 30 "
                   "--target 1e-6 --epsilon 1 --max-iter 12 --wander-dist 0.25",
    "round_a_target": "1e-10",
    "round_a_max_iter": 20,
}

# The last line a search prints when it finishes (lsearch._search_cli).
FINISHED = re.compile(r"^(FOUND \d+ candidate|No candidate solutions found)", re.M)


# ---------------------------------------------------------------------------
# Settings, grid, and small helpers
# ---------------------------------------------------------------------------

def load_cfg(d):
    path = os.path.join(d, "campaign.json")
    if not os.path.exists(path):
        raise SystemExit("%s is not a campaign directory (no campaign.json); run init first" % d)
    with open(path) as fh:
        cfg = json.load(fh)
    cfg["dir"] = os.path.abspath(d)
    return cfg


def save_cfg(cfg):
    out = {k: v for k, v in cfg.items() if k != "dir"}
    with open(os.path.join(cfg["dir"], "campaign.json"), "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


def read_grid(cfg):
    pts = []
    with open(os.path.join(cfg["dir"], "grid.txt")) as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                n, l1, l2 = line.split()
                pts.append((n, l1, l2))
    return pts


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:            # a line another job is still writing
                pass
    return out


def write_jsonl(path, entries):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for e in entries:
            fh.write(json.dumps(e, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def tail(path, nbytes=4096):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - nbytes))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return None


def queued_job_names():
    """Names of this user's jobs in the queue (pending or running), or None when squeue
    cannot be run (then queued jobs cannot be told from killed ones)."""
    try:
        r = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%j"],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return set(r.stdout.split())


def num_text(x):
    """A data-format number -> its text."""
    return x if isinstance(x, str) else x[0]


def decimal_text(fraction_text):
    """'1411/2500000000' -> '5.644e-7' (for a command line)."""
    if "/" in fraction_text:
        a, b = fraction_text.split("/")
        q = Fraction(int(a), int(b))
    else:
        q = Fraction(Decimal(fraction_text))
    return "%.6g" % float(q)


# ---------------------------------------------------------------------------
# Slurm job files and lists
# ---------------------------------------------------------------------------

def job_text(cfg, queue, name, out, err, body):
    return """#!/bin/bash
#SBATCH -p {queue} # partition (queue)
#SBATCH -N 1 # (leave at 1 unless using multi-node specific code)
#SBATCH -n 1 # number of cores
#SBATCH --mem-per-cpu={mem} # memory per core
#SBATCH --job-name="{name}" # job name
#SBATCH -o {out} # STDOUT
#SBATCH -e {err} # STDERR
#SBATCH --mail-user={mail} # address to email
#SBATCH --mail-type=FAIL # mail events (NONE, BEGIN, END, FAIL, ALL)

{setup}
cd {dir}

{body}
""".format(queue=queue, mem=cfg["mem_per_cpu"], name=name, out=out, err=err,
           mail=cfg["mail"].replace("@", "\\@"), setup=cfg["python_setup"], dir=cfg["dir"],
           body=body)


def write_lists(cfg, stage, jobs, queue=None):
    """jobs: [(job file path, job file text-without-queue function)].  Writes the job
    files (queue by list of batch_size, cycling through cfg['queues'] unless `queue` is
    given), the lists of sbatch lines, and one submit file; returns the submit file."""
    base = os.path.join(cfg["dir"], stage)
    os.makedirs(os.path.join(base, "lists"), exist_ok=True)
    done_lists = len(glob.glob(os.path.join(base, "lists", "list-*")))
    done_submits = len(glob.glob(os.path.join(base, "submit-*")))
    size = int(cfg["batch_size"])
    lists = []
    for k in range(0, len(jobs), size):
        li = done_lists + len(lists)
        q = queue or cfg["queues"][li % len(cfg["queues"])]
        lines = []
        for path, make in jobs[k:k + size]:
            with open(path, "w") as fh:
                fh.write(make(q))
            lines.append("sbatch " + path)
        lpath = os.path.join(base, "lists", "list-%04d" % (li + 1))
        with open(lpath, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        lists.append((lpath, q, len(lines)))
    spath = os.path.join(base, "submit-%03d" % (done_submits + 1))
    with open(spath, "w") as fh:
        fh.write("".join("source %s    # %d jobs, %s\n" % (lp, n, q) for lp, q, n in lists))
    return spath, lists


def report_lists(spath, lists):
    by_q = {}
    for _lp, q, n in lists:
        by_q[q] = by_q.get(q, 0) + n
    print("wrote %d jobs in %d list(s) of at most 100 (%s)" % (
        sum(by_q.values()), len(lists), ", ".join("%d %s" % (n, q) for q, n in sorted(by_q.items()))))
    print("submit them all with:   source %s" % spath)
    print("or one list at a time:  source %s" % lists[0][0])


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

def cmd_init(a):
    d = os.path.abspath(a.dir)
    if os.path.exists(os.path.join(d, "campaign.json")):
        raise SystemExit("%s already has a campaign.json" % d)
    l1min, l1max, l2min, l2max = (Decimal(x) for x in a.rect.split(","))
    step = Decimal(a.step)
    if step <= 0 or l1min > l1max or l2min > l2max:
        raise SystemExit("--rect must be L1MIN,L1MAX,L2MIN,L2MAX with MIN <= MAX, --step > 0")
    exp = step.as_tuple().exponent
    q = Decimal(1).scaleb(min(exp, 0))
    pts = []
    i = 0
    while l1min + i * step <= l1max:
        l1 = (l1min + i * step).quantize(q)
        j = 0
        while l2min + j * step <= l2max:
            l2 = (l2min + j * step).quantize(q)
            if a.all_orders or (l1 >= l2 >= 0):
                pts.append((l1, l2))
            j += 1
        i += 1
    if not pts:
        raise SystemExit("the rectangle has no grid points with lambda1 >= lambda2 >= 0")
    known = [os.path.abspath(os.path.expanduser(k)) for k in a.known]
    for k in known:
        if not os.path.exists(k):
            raise SystemExit("--known %s does not exist" % k)
    name = a.name or os.path.basename(d.rstrip("/"))
    cfg = dict(DEFAULTS)
    cfg.update({"name": name, "rect": a.rect, "step": a.step, "known": known,
                "code_dir": os.path.abspath(os.path.expanduser(a.code_dir or HERE)),
                "imported": {"finds": [os.path.abspath(os.path.expanduser(x)) for x in a.import_finds],
                             "stdout": a.import_stdout, "job_name": a.import_job_name}})
    for sub in ("search/jobs", "search/finds", "search/logs", "slurm",
                "refineA/jobs", "refineA/out", "refineA/logs", "refineB/jobs", "refineB/out"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    cfg["dir"] = d
    save_cfg(cfg)
    with open(os.path.join(d, "grid.txt"), "w") as fh:
        fh.write("# campaign %s: lambda1 in [%s, %s], lambda2 in [%s, %s], step %s%s\n" % (
            name, l1min, l1max, l2min, l2max, step,
            "" if a.all_orders else ", lambda1 >= lambda2 >= 0"))
        for n, (l1, l2) in enumerate(pts, 1):
            fh.write("%05d %s %s\n" % (n, l1, l2))
    print("campaign %s in %s: %d start points (%s ... %s)" % (
        name, d, len(pts), "(%s, %s)" % pts[0], "(%s, %s)" % pts[-1]))
    print("known L-points from: %s" % ", ".join(known))
    print("code: %s   (edit campaign.json to change settings)" % cfg["code_dir"])
    if a.import_finds or a.import_stdout:
        print("imported from an earlier run: finds %s; stdout %s" % (
            ", ".join(cfg["imported"]["finds"]) or "-", a.import_stdout or "-"))


# ---------------------------------------------------------------------------
# Search jobs and their state
# ---------------------------------------------------------------------------

def search_job_name(cfg, n):
    return "%s.s%s" % (cfg["name"], n)


def search_state(cfg, queued):
    """{n: state} for every grid point, the state being
      finished    its Slurm stdout ends with the search's summary line;
      queued      its job is in the queue, pending or running (needs squeue);
      unfinished  it started (Slurm wrote its stdout) but did not finish and is not in the
                  queue: killed at the time limit, or failed;
      written     a job file was written but it has not started (not submitted, or pending
                  when squeue is not available);
      new         no job written yet."""
    imp = cfg.get("imported") or {}
    state = {}
    for n, _l1, _l2 in read_grid(cfg):
        outs = [os.path.join(cfg["dir"], "slurm", "search-%s.out" % n)]
        if imp.get("stdout"):
            outs.append(imp["stdout"].format(n=n))
        names = [search_job_name(cfg, n)]
        if imp.get("job_name"):
            names.append(imp["job_name"].format(n=n))
        written = os.path.exists(os.path.join(cfg["dir"], "search", "jobs", "s" + n))
        texts = [t for t in (tail(p) for p in outs) if t is not None]
        if any(FINISHED.search(t) for t in texts):
            state[n] = "finished"
        elif queued is not None and any(nm in queued for nm in names):
            state[n] = "queued"
        elif texts:
            state[n] = "unfinished"
        elif written:
            state[n] = "written"
        else:
            state[n] = "new"
    return state


def cmd_search_jobs(a):
    cfg = load_cfg(a.dir)
    queued = queued_job_names()
    state = search_state(cfg, queued)
    want = "unfinished" if a.retry else "new"
    pts = [(n, l1, l2) for n, l1, l2 in read_grid(cfg) if state[n] == want]
    if a.retry and queued is None:
        print("note: squeue could not be run, so running jobs cannot be told from killed "
              "ones; --retry includes them")
    if a.next:
        pts = pts[:a.next]
    if not pts:
        print("no %s start points" % want)
        return
    known = list(cfg["known"]) + [os.path.join(cfg["dir"], "search", "finds")] \
        + list((cfg.get("imported") or {}).get("finds") or [])
    final = os.path.join(cfg["dir"], "final.jsonl")
    if os.path.exists(final):
        known.append(final)
    jobs = []
    for n, l1, l2 in pts:
        body = ("python3 -u {code}/lsearch.py search --landscape {land} --point={l1},{l2} \\\n"
                "    {args} \\\n"
                "{known}"
                "    --new-finds {d}/search/finds/{n}.jsonl \\\n"
                "    --results-log {d}/search/logs/{n}.jsonl\n").format(
            code=cfg["code_dir"], land=cfg["landscape"], l1=l1, l2=l2, args=cfg["search_args"],
            known="".join("    --known %s \\\n" % k for k in known), d=cfg["dir"], n=n)
        path = os.path.join(cfg["dir"], "search", "jobs", "s" + n)
        name = search_job_name(cfg, n)
        out = os.path.join(cfg["dir"], "slurm", "search-%s.out" % n)
        err = os.path.join(cfg["dir"], "slurm", "search-%s.err" % n)
        jobs.append((path, lambda q, name=name, out=out, err=err, body=body:
                     job_text(cfg, q, name, out, err, body)))
    queue = a.queue or (cfg["retry_queue"] if a.retry else None)
    spath, lists = write_lists(cfg, "search", jobs, queue)
    print("%s: %d start points (%s to %s)" % ("retry" if a.retry else "search",
                                             len(pts), pts[0][0], pts[-1][0]))
    report_lists(spath, lists)


# ---------------------------------------------------------------------------
# collect: the distinct new L-points
# ---------------------------------------------------------------------------

def _known_points(cfg, paths):
    import known as known_mod        # (light_family: no mpmath needed on the login node)
    fam = known_mod.light_family(cfg["landscape"])
    return known_mod.KnownPoints(fam).load(paths) if paths else known_mod.KnownPoints(fam)


def _point_ap(kp, entry):
    point = tuple(float(num_text(x)) for x in entry["point"])
    return point, kp._entry_ap(entry)


def _det(entry):
    try:
        return float((entry.get("search") or {}).get("determination") or "inf")
    except ValueError:
        return float("inf")


def find_files(cfg):
    """(grid number, path) of every file of new finds, this campaign's and imported."""
    out = []
    dirs = [os.path.join(cfg["dir"], "search", "finds")] + \
        list((cfg.get("imported") or {}).get("finds") or [])
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            m = re.search(r"(\d{5})\.jsonl$", path)
            out.append((m.group(1) if m else os.path.basename(path), path))
    return out


def cmd_collect(a):
    cfg = load_cfg(a.dir)
    base = _known_points(cfg, cfg["known"])
    npath = os.path.join(cfg["dir"], "newpoints.jsonl")
    newpoints = read_jsonl(npath)
    # the new points so far, to match finds against
    have = _known_points(cfg, [])
    for e in newpoints:
        pt, ap = _point_ap(have, e)
        have.add(pt, {p: c for p, c in ap.items()}, e["campaign"]["id"])
    by_id = {e["campaign"]["id"]: e for e in newpoints}

    n_finds = n_known = n_dup = 0
    groups = []        # new L-points in this collect: [best entry, [grid numbers], [find ids]]
    fresh = _known_points(cfg, [])
    for n, path in find_files(cfg):
        for entry in read_jsonl(path):
            if entry.get("status") == "failed" or not entry.get("point"):
                continue
            n_finds += 1
            tag = "%s:%s" % (n, entry["id"])        # a find: its grid point and its id
            pt, ap = _point_ap(base, entry)
            if base.match(pt, ap) is not None:      # known after all (found by a later job)
                n_known += 1
                continue
            m = have.match(pt, ap)
            if m is not None:                       # an L-point collected before
                c = by_id[m.known.id]["campaign"]
                if tag not in c["find_ids"]:
                    c["find_ids"].append(tag)
                    if n not in c["found_from"]:
                        c["found_from"].append(n)
                    n_dup += 1
                continue
            m = fresh.match(pt, ap)
            if m is not None:                       # another find of a point new this time
                g = groups[int(m.known.id)]
                if tag not in g[2]:
                    g[2].append(tag)
                    if n not in g[1]:
                        g[1].append(n)
                    n_dup += 1
                    if _det(entry) < _det(g[0]):
                        g[0] = entry
                continue
            fresh.add(pt, ap, str(len(groups)))
            groups.append([entry, [n], [tag]])

    start = len(newpoints)
    for k, (entry, ns, ids) in enumerate(groups, start + 1):
        pid = "P%04d" % k
        e = dict(entry)
        e["id"] = "%s-%s" % (cfg["name"], pid)
        e["campaign"] = {"name": cfg["name"], "id": pid, "found_from": ns, "find_ids": ids}
        newpoints.append(e)
    write_jsonl(npath, newpoints)
    print("read %d finds from %d files: %d were known L-points, %d were duplicates" % (
        n_finds, len(find_files(cfg)), n_known, n_dup))
    print("%d new L-points in all (%d added now) -> %s" % (len(newpoints), len(groups), npath))
    for e in newpoints[start:]:
        c = e["campaign"]
        print("  %s  (%s, %s)  found from grid point(s) %s" % (
            c["id"], num_text(e["point"][0])[:12], num_text(e["point"][1])[:12],
            ", ".join(c["found_from"])))


# ---------------------------------------------------------------------------
# Refinement rounds
# ---------------------------------------------------------------------------

def refine_paths(cfg, rnd, pid):
    d = cfg["dir"]
    return {"job": os.path.join(d, "refine" + rnd, "jobs", pid),
            "out": os.path.join(d, "refine" + rnd, "out", pid + ".jsonl"),
            "stdout": os.path.join(d, "slurm", "refine%s-%s.out" % (rnd, pid)),
            "stderr": os.path.join(d, "slurm", "refine%s-%s.err" % (rnd, pid)),
            "name": "%s.%s%s" % (cfg["name"], rnd, pid)}


def matching_index(cfg, entry, path):
    """Index of the entry of `path` that is the L-point `entry` (round A may also write
    other L-points it met), or None.  Failure records are not matches."""
    entries = read_jsonl(path)
    if not entries:
        return None
    kp = _known_points(cfg, [])
    pt, ap = _point_ap(kp, entry)
    best = None
    for i, e in enumerate(entries):
        if e.get("status") == "failed" or not e.get("point"):
            continue
        q, bp = _point_ap(kp, e)
        one = _known_points(cfg, [])
        one.add(q, bp, str(i))
        m = one.match(pt, ap)
        if m is not None and (best is None or (m.coeff, m.spectral) < best[0]):
            best = ((m.coeff, m.spectral), i)
    return best[1] if best else None


def refine_state(cfg, rnd, entry, queued):
    """'new' (no job written), 'done', 'failed' (finished without a refined entry),
    'queued', 'unfinished' (started, not finished, not in the queue), or 'written' (not
    started)."""
    p = refine_paths(cfg, rnd, entry["campaign"]["id"])
    if not os.path.exists(p["job"]):
        return "new"
    entries = read_jsonl(p["out"])
    if rnd == "A":
        if entries:
            return "done" if matching_index(cfg, entry, p["out"]) is not None else "failed"
        t = tail(p["stdout"])
        finished = t is not None and FINISHED.search(t)
    else:
        if any(e.get("status") != "failed" for e in entries):
            return "done"
        if entries:
            return "failed"
        t = tail(p["stderr"]) or ""
        finished = "FAILED" in t or "Error" in t or "Traceback" in t
    if finished:
        return "failed"
    if queued is not None and p["name"] in queued:
        return "queued"
    return "unfinished" if os.path.exists(p["stdout"]) else "written"


def coeffs_arg(entry):
    toks = []
    for n in sorted(entry["coefficients"], key=int):
        if not all(int(n) % q for q in range(2, int(int(n) ** 0.5) + 1)):
            continue                              # prime powers follow from the primes
        z = entry["coefficients"][n]
        re_, im = float(num_text(z["re"])), float(num_text(z["im"]))
        toks.append("%s:%s" % (n, complex_text(re_, im)))
    return ",".join(toks)


def sign_arg(entry):
    s = entry.get("sign")
    if isinstance(s, str):
        return s
    return complex_text(float(num_text(s["re"])), float(num_text(s["im"])))


def complex_text(re_, im):
    """'re+imj' with full double precision, as lsearch's --coeffs and --epsilon read it."""
    return "%r%s%rj" % (re_, "+" if im >= 0 else "-", abs(im))


def cmd_refine_jobs(a):
    cfg = load_cfg(a.dir)
    rnd = a.round.upper()
    newpoints = read_jsonl(os.path.join(cfg["dir"], "newpoints.jsonl"))
    if not newpoints:
        raise SystemExit("no new L-points yet: run collect first")
    queued = queued_job_names()
    want = ("unfinished", "failed") if a.retry else ("new",)
    todo, waiting = [], 0
    for e in newpoints:
        if refine_state(cfg, rnd, e, queued) not in want:
            continue
        if rnd == "B":
            pa = refine_paths(cfg, "A", e["campaign"]["id"])
            idx = matching_index(cfg, e, pa["out"])
            if idx is None:                    # round A not done (yet) for this point
                waiting += 1
                continue
            todo.append((e, idx))
        else:
            todo.append((e, None))
    if a.next:
        todo = todo[:a.next]
    if waiting:
        print("%d new L-points have no round-A result yet (see status)" % waiting)
    if not todo:
        print("nothing to write for round %s" % rnd)
        return
    jobs = []
    for e, idx in todo:
        pid = e["campaign"]["id"]
        p = refine_paths(cfg, rnd, pid)
        if rnd == "A":
            s = e["search"]
            body = ("python3 -u {code}/lsearch.py search --landscape {land} "
                    "--point={l1},{l2} --conductor 1 \\\n"
                    "    --boxsize {box} --accuracy {acc} --working-precision {wp} \\\n"
                    "    --target {target} --epsilon {eps} --max-iter {mi} --resume \\\n"
                    "    --coeffs=\"{coeffs}\" \\\n"
                    "    --new-finds {out} \\\n"
                    "    --results-log {d}/refineA/logs/{pid}.jsonl\n").format(
                code=cfg["code_dir"], land=cfg["landscape"],
                l1=num_text(e["point"][0]), l2=num_text(e["point"][1]),
                box=decimal_text(s["box_size"]), acc=s.get("accuracy_digits") or 8,
                wp=s["working_precision"], target=cfg["round_a_target"], eps=sign_arg(e),
                mi=cfg["round_a_max_iter"], coeffs=coeffs_arg(e), out=p["out"],
                d=cfg["dir"], pid=pid)
        else:
            pa = refine_paths(cfg, "A", pid)
            body = ("python3 -u {code}/refine_step.py --data {data} --index {idx} \\\n"
                    "    --output {out}\n").format(code=cfg["code_dir"], data=pa["out"],
                                                  idx=idx, out=p["out"])
        jobs.append((p["job"], lambda q, p=p, body=body:
                     job_text(cfg, q, p["name"], p["stdout"], p["stderr"], body)))
    if a.queue:
        queue = a.queue
    elif a.retry:
        queue = cfg["retry_queue"]
    elif rnd == "A":
        queue = cfg.get("round_a_queue", "medium")
    else:
        queue = None                     # round B: split like the search
    spath, lists = write_lists(cfg, "refine" + rnd, jobs, queue)
    print("round %s%s: %d new L-points (%s to %s)" % (
        rnd, " retry" if a.retry else "", len(todo), todo[0][0]["campaign"]["id"],
        todo[-1][0]["campaign"]["id"]))
    report_lists(spath, lists)


# ---------------------------------------------------------------------------
# status and merge
# ---------------------------------------------------------------------------

def cmd_status(a):
    cfg = load_cfg(a.dir)
    queued = queued_job_names()
    state = search_state(cfg, queued)
    count = {}
    for s in state.values():
        count[s] = count.get(s, 0) + 1
    print("campaign %s: %d start points" % (cfg["name"], len(state)))
    print("  search:  finished %d, queued %d, unfinished %d, written but not started %d, "
          "not yet written %d" % (
              count.get("finished", 0), count.get("queued", 0), count.get("unfinished", 0),
              count.get("written", 0), count.get("new", 0)))
    if queued is None:
        print("           (squeue could not be run: running jobs are counted as unfinished, "
              "pending ones as written)")
    if count.get("unfinished"):
        print("           unfinished = started but did not finish (killed or failed); "
              "'search-jobs --retry' writes them again (on %s)" % cfg["retry_queue"])
    # candidates, from the results logs
    outcome = {}
    for path in glob.glob(os.path.join(cfg["dir"], "search", "logs", "*.jsonl")):
        for line in read_jsonl(path):
            outcome[line.get("status")] = outcome.get(line.get("status"), 0) + 1
    nfinds = sum(len(read_jsonl(p)) for _n, p in find_files(cfg))
    print("  candidates: %s;  finds written: %d" % (
        ", ".join("%s %d" % (k, v) for k, v in sorted(outcome.items(), key=lambda kv: str(kv[0])))
        or "none yet", nfinds))
    newpoints = read_jsonl(os.path.join(cfg["dir"], "newpoints.jsonl"))
    print("  new L-points collected: %d%s" % (len(newpoints),
          "" if newpoints or not nfinds else "  (run collect)"))
    for rnd in ("A", "B"):
        rc = {}
        for e in newpoints:
            s = refine_state(cfg, rnd, e, queued)
            rc[s] = rc.get(s, 0) + 1
        if newpoints:
            print("  round %s: done %d, queued %d, failed %d, unfinished %d, written but not "
                  "started %d, not yet written %d" % (
                      rnd, rc.get("done", 0), rc.get("queued", 0), rc.get("failed", 0),
                      rc.get("unfinished", 0), rc.get("written", 0), rc.get("new", 0)))
    if a.list:
        for e in newpoints:
            pid = e["campaign"]["id"]
            print("    %s (%s, %s)  A: %s  B: %s" % (
                pid, num_text(e["point"][0])[:12], num_text(e["point"][1])[:12],
                refine_state(cfg, "A", e, queued), refine_state(cfg, "B", e, queued)))


def cmd_merge(a):
    cfg = load_cfg(a.dir)
    newpoints = read_jsonl(os.path.join(cfg["dir"], "newpoints.jsonl"))
    out, stages = [], {"B": 0, "A": 0, "search": 0}
    for e in newpoints:
        pid = e["campaign"]["id"]
        best, stage = e, "search"
        pa = refine_paths(cfg, "A", pid)
        ia = matching_index(cfg, e, pa["out"])
        if ia is not None:
            best, stage = read_jsonl(pa["out"])[ia], "A"
            refined_b = [x for x in read_jsonl(refine_paths(cfg, "B", pid)["out"])
                         if x.get("status") != "failed" and x.get("point")]
            if refined_b:
                best, stage = refined_b[-1], "B"
        best = dict(best)
        best["campaign"] = dict(e["campaign"], stage=stage, entry_id=best.get("id"))
        best["id"] = "%s-%s" % (cfg["name"], pid)
        out.append(best)
        stages[stage] += 1
    path = os.path.join(cfg["dir"], "final.jsonl")
    write_jsonl(path, out)
    print("%d new L-points -> %s  (after round B: %d, after round A: %d, search only: %d)" % (
        len(out), path, stages["B"], stages["A"], stages["search"]))


# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the top of campaign.py for the files a campaign holds.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a campaign: settings and the grid of start points")
    s.add_argument("dir")
    s.add_argument("--rect", required=True, metavar="L1MIN,L1MAX,L2MIN,L2MAX")
    s.add_argument("--step", required=True, help="grid spacing, e.g. 0.1")
    s.add_argument("--known", action="append", required=True, metavar="FILE_OR_DIR",
                   help="L-points already known (data format); may be repeated")
    s.add_argument("--name", help="campaign name (default: the directory's name); used in job names")
    s.add_argument("--code-dir", help="directory with lsearch.py etc. on the cluster "
                                      "(default: the directory of campaign.py)")
    s.add_argument("--all-orders", action="store_true",
                   help="keep grid points with lambda2 > lambda1 or lambda2 < 0 too")
    s.add_argument("--import-finds", action="append", default=[], metavar="DIR",
                   help="new finds of an earlier run of the same grid (files ending in the "
                        "5-digit grid number, e.g. NewFinds/R0R0R0N1.R0R0R0a.00001.jsonl)")
    s.add_argument("--import-stdout", metavar="PATTERN",
                   help="Slurm stdout of that run, with {n} for the grid number, e.g. "
                        "/home/farmer/Testing/Tmp/slurm.R0R0R0a.{n}.stdout.txt")
    s.add_argument("--import-job-name", metavar="PATTERN",
                   help="its job names, with {n}, e.g. R0R0R0a.{n} (to see them in squeue)")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("search-jobs", help="write search jobs for start points not yet searched")
    s.add_argument("dir")
    s.add_argument("--next", type=int, metavar="N", help="only the next N start points")
    s.add_argument("--retry", action="store_true",
                   help="write jobs again for the unfinished start points (default queue: medium)")
    s.add_argument("--queue", help="put all of these jobs on this queue")
    s.set_defaults(func=cmd_search_jobs)

    s = sub.add_parser("status", help="progress of the search and of the refinement rounds")
    s.add_argument("dir")
    s.add_argument("--list", action="store_true", help="also list each new L-point")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("collect", help="gather the new finds into newpoints.jsonl, without duplicates")
    s.add_argument("dir")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("refine-jobs", help="write refinement jobs for round A or B")
    s.add_argument("dir")
    s.add_argument("round", choices=("A", "B", "a", "b"))
    s.add_argument("--next", type=int, metavar="N", help="only the next N new L-points")
    s.add_argument("--retry", action="store_true",
                   help="write jobs again for points whose round failed or did not finish")
    s.add_argument("--queue", help="put all of these jobs on this queue")
    s.set_defaults(func=cmd_refine_jobs)

    s = sub.add_parser("merge", help="write final.jsonl: each new L-point at its most refined")
    s.add_argument("dir")
    s.set_defaults(func=cmd_merge)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
