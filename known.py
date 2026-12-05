"""known.py -- the L-points already found in a landscape, so that a search does not spend
time refining a candidate that is already known.

The known L-points are read from data files in the JSON Lines format of
~/Research/RebootOfNothing/Data/FORMAT.md (one entry per line).  A candidate from the search
matches a known L-point when BOTH

  * its Gamma factors agree with the known ones to within `spectral_tol`, and
  * its low coefficients a_2, a_3, a_5 agree to within `coeff_tol`
    (the distance of lsearch._coeff_distance, which also de-duplicates candidates).

The spectral test alone is not enough: in R0R0R0N1 the closest two known points are only
0.012 apart, and in degree 4 there are distinct L-functions with the same spectral
parameters (4-1-1.1-c2c10-m13.78p13.78-0 and -1).

Equivalent spellings.  A search can converge to any of the points of the landscape that
describe the same L-function: permuting Gamma factors of the same kind and shift gives the
same L-function, and the dual (shifts conjugated, coefficients conjugated) is also an
L-function.  For R0R0R0N1 that is 6 orderings of (lambda1, lambda2, lambda3) times duality,
12 points.  Rather than listing these per landscape, a point is compared by its Gamma
factors themselves: the sorted list of the shifts mu_j (Gamma_R) and nu_j (Gamma_C).  Two
points with the same sorted shifts are the same Gamma factors, whatever the landscape.
Duality is used only when the character is real (it conjugates the character; only the
trivial character exists so far).

Distances.  The spectral distance is the largest difference between corresponding shifts
(for R0R0R0, between corresponding lambda's, including lambda3 = -(lambda1+lambda2)).
The comparison is done in ordinary floating point: the tolerances are far coarser than 16
digits, and checking every candidate against 1050 entries must cost nothing.

This module needs mpmath only for new_entry (writing a new find).  To compare points it
needs no high precision, so a landscape can be read with light_family(name) instead of
families.get_family(name), which imports mpmath: campaign.py does this, so that its
bookkeeping commands run on a login node without loading the Python module the jobs use.

Usage:
    known = KnownPoints(family, spectral_tol=0.05, coeff_tol=0.4)
    known.load(["Data/R0R0R0N1.jsonl"])           # files or directories
    m = known.match(point, ap)                    # a Match, or None
    known.near_misses(point, ap)                  # spectrally close, other coefficients
"""

import datetime
import glob
import json
import math
import os
import re

DEDUP_PRIMES = 3          # as lsearch.DEDUP_PRIMES: compare a_2, a_3, a_5


def _num(x):
    """A data-format number ([text, accuracy] or exact text) -> float."""
    text = x if isinstance(x, str) else x[0]
    if "/" in text:
        a, b = text.split("/")
        return int(a) / int(b)
    return float(text)


def _cnum(z):
    """A data-format complex number ({"re", "im"}, or an exact real) -> complex."""
    if isinstance(z, dict):
        return complex(_num(z["re"]), _num(z["im"]))
    return complex(_num(z), 0.0)


def coeff_distance(apA, apB, n_primes=DEDUP_PRIMES):
    """lsearch._coeff_distance in floating point: the weighted mean over the smallest
    common primes p of sum_j |c_j(A) - c_j(B)|, with weight 1/p."""
    common = sorted(set(apA) & set(apB))[:n_primes]
    if not common:
        return math.inf
    num = sum(sum(abs(a - b) for a, b in zip(apA[p], apB[p])) / p for p in common)
    den = sum(1.0 / p for p in common)
    return num / den


def gamma_key(landscape, point):
    """The Gamma factors at `point`, as a canonical (order-free) tuple: the Gamma_R
    shifts sorted, then the Gamma_C shifts sorted, each as a complex number."""
    mu = sorted((complex(m) for m in landscape.mu_from_point(point)),
                key=lambda z: (round(z.real, 9), z.imag))
    nu = sorted((complex(n) for n in landscape.nu_from_point(point)),
                key=lambda z: (round(z.real, 9), z.imag))
    return (tuple(mu), tuple(nu))


def dual_key(key):
    mu, nu = key
    srt = lambda zs: tuple(sorted((z.conjugate() for z in zs),
                                  key=lambda z: (round(z.real, 9), z.imag)))
    return (srt(mu), srt(nu))


def spectral_distance(keyA, keyB):
    if len(keyA[0]) != len(keyB[0]) or len(keyA[1]) != len(keyB[1]):
        return math.inf
    pairs = list(zip(keyA[0], keyB[0])) + list(zip(keyA[1], keyB[1]))
    if any(abs(a.real - b.real) > 1e-9 for a, b in pairs):     # different shifts: never equal
        return math.inf
    return max((abs(a.imag - b.imag) for a, b in pairs), default=0.0)


# ---------------------------------------------------------------------------
# A landscape read without mpmath (enough for comparing points)
# ---------------------------------------------------------------------------

_GAMMA_RE = re.compile(r"^\s*([RC])\s*\(\s*([^|]+?)\s*\|\s*(.*?)\s*\)\s*$")


def _real(tok):
    tok = tok.strip()
    if "/" in tok:
        a, b = tok.split("/")
        return float(a) / float(b)
    return float(tok)


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def light_family(name, path=None):
    """The landscape `name` from landscapes.txt (next to this file, or `path`), with just
    what KnownPoints uses: name, landscape.mu_from_point / nu_from_point (the Gamma
    shifts as Python complex numbers), euler.complex_unknowns_per_prime, and
    character.label.  Reads the same registry format as families.py, without mpmath."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "landscapes.txt")
    blocks, cur = {}, None
    with open(path) as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            head = re.match(r"^\s*\[\s*landscape\s+([^\]]+?)\s*\]\s*$", line)
            if head:
                cur = blocks.setdefault(head.group(1).strip(), {"gamma": []})
                continue
            if cur is None or "=" not in line:
                continue
            key, val = (t.strip() for t in line.split("=", 1))
            if key == "gamma":
                cur["gamma"].append(val)
            else:
                cur[key] = val
    if name not in blocks:
        raise KeyError("no landscape %r in %s (available: %s)" % (name, path, ", ".join(sorted(blocks))))
    blk = blocks[name]
    factors = []
    for g in blk["gamma"]:
        m = _GAMMA_RE.match(g)
        if not m:
            raise ValueError("bad gamma factor %r" % g)
        factors.append((m.group(1), _real(m.group(2)),
                        [_real(t) for t in m.group(3).split(",") if t.strip()]))

    def shifts(kind, pt):
        return [complex(s, sum(c * float(x) for c, x in zip(cs, pt)))
                for k, s, cs in factors if k == kind]

    degree = int(blk["degree"])
    character = (blk.get("character") or "trivial").strip()
    conductor = int(blk.get("conductor", "1"))
    if character in ("", "1", "%d.1" % conductor):
        character = "trivial"
    return _Obj(name=name,
                landscape=_Obj(mu_from_point=lambda pt: shifts("R", pt),
                               nu_from_point=lambda pt: shifts("C", pt)),
                euler=_Obj(complex_unknowns_per_prime=(degree - 1) // 2),
                character=_Obj(label=character))


def _float_ap(ap):
    """lsearch coefficients {p: [mpc, ...]} -> {p: [complex, ...]}."""
    return {int(p): [complex(c) for c in comps] for p, comps in ap.items()}


def _root_id(entry_id):
    """'old-0100.r2' -> 'old-0100'; 'old-0100.r1-failed' -> 'old-0100'."""
    return entry_id.split(".r")[0].replace("-failed", "")


class Known:
    """One known L-point: its id, label, Gamma factors, and low coefficients (and those of
    its dual)."""

    def __init__(self, entry_id, label, point, key, ap, source_file, refinements):
        self.id = entry_id
        self.label = label
        self.point = point
        self.key = key
        self.ap = ap
        self.dual = dual_key(key)
        self.dual_ap = {p: [c.conjugate() for c in cs] for p, cs in ap.items()}
        self.source_file = source_file
        self.refinements = refinements

    def name(self):
        return self.label or self.id


class Match:
    def __init__(self, known, dual, spectral, coeff):
        self.known = known
        self.dual = dual            # True: the candidate is the dual spelling of the entry
        self.spectral = spectral
        self.coeff = coeff

    def describe(self):
        return "%s (%s%s) at spectral distance %.2g, coefficient distance %.2g" % (
            self.known.name(), self.known.id, ", as its dual" if self.dual else "",
            self.spectral, self.coeff)

    def as_dict(self):
        return {"id": self.known.id, "lmfdb_label": self.known.label, "dual": self.dual,
                "spectral_distance": float("%.3g" % self.spectral),
                "coefficient_distance": float("%.3g" % self.coeff),
                "file": self.known.source_file}


class KnownPoints:
    def __init__(self, family, spectral_tol=0.05, coeff_tol=0.4):
        self.family = family
        self.landscape = family.landscape
        self.n_loc = family.euler.complex_unknowns_per_prime
        self.use_dual = family.character.label == "trivial"
        self.spectral_tol = float(spectral_tol)
        self.coeff_tol = float(coeff_tol)
        self.points = []
        self.files = []
        self.skipped_failed = 0
        self.skipped_unreadable = 0

    # ---- loading ---------------------------------------------------------------
    def _entry_ap(self, entry):
        """The per-prime unknowns {p: [b(p), b(p^2), ...]} of a data entry, for the
        smallest primes (b(p^k) is stored under the key p^k)."""
        coeffs = entry.get("coefficients") or {}
        primes = sorted(int(n) for n in coeffs if _is_prime(int(n)))
        ap = {}
        for p in primes[:DEDUP_PRIMES + 2]:
            comps = []
            for j in range(1, self.n_loc + 1):
                z = coeffs.get(str(p ** j))
                if z is None:
                    break
                comps.append(_cnum(z))
            if len(comps) == self.n_loc:
                ap[p] = comps
        return ap

    def load(self, paths):
        """Read every entry of this landscape from the given files and directories (all
        *.jsonl files below a directory).  Failure records are skipped.  When an L-function
        appears more than once (an old entry and its refinements), the most refined
        version is kept: the one with the longest history, the later one on a tie.  A line
        that is not valid JSON (the last line of a file that another job is still writing)
        is skipped and counted."""
        files = []
        for path in paths:
            path = os.path.expanduser(path)
            if os.path.isdir(path):
                files += sorted(glob.glob(os.path.join(path, "**", "*.jsonl"), recursive=True))
            else:
                files.append(path)
        best = {}
        order = []
        for path in files:
            self.files.append(path)
            with open(path) as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        # e.g. the last line of a file another job is still writing
                        self.skipped_unreadable += 1
                        continue
                    if entry.get("landscape") != self.family.name:
                        continue
                    if entry.get("status") == "failed":
                        self.skipped_failed += 1
                        continue
                    group = entry.get("lmfdb_label") or _root_id(entry["id"])
                    depth = len(entry.get("history") or [])
                    if group not in best:
                        order.append(group)
                    if group not in best or depth >= best[group][0]:
                        best[group] = (depth, entry, os.path.basename(path))
        for group in order:
            depth, entry, fname = best[group]
            self._add_entry(entry, fname, depth)
        return self

    def _add_entry(self, entry, fname, depth):
        point = tuple(_num(x) for x in entry["point"])
        key = gamma_key(self.landscape, point)
        self.points.append(Known(entry["id"], entry.get("lmfdb_label"), point, key,
                                 self._entry_ap(entry), fname, depth))

    def add(self, point, ap, entry_id, label=None, source="this run"):
        """Add an L-point found during this run, so later candidates are checked against it."""
        point = tuple(float(x) for x in point)
        self.points.append(Known(entry_id, label, point, gamma_key(self.landscape, point),
                                 _float_ap(ap), source, 0))

    # ---- matching --------------------------------------------------------------
    def _compare(self, point, ap):
        """(known, dual?, spectral distance, coefficient distance) for each known point
        within spectral_tol of `point`, in either spelling."""
        key = gamma_key(self.landscape, tuple(float(x) for x in point))
        fap = _float_ap(ap)
        out = []
        for k in self.points:
            spellings = [(False, k.key, k.ap)]
            if self.use_dual:
                spellings.append((True, k.dual, k.dual_ap))
            for dual, kkey, kap in spellings:
                ds = spectral_distance(key, kkey)
                if ds <= self.spectral_tol:
                    out.append((k, dual, ds, coeff_distance(fap, kap)))
        return out

    def match(self, point, ap):
        """The known L-point that the candidate (point, ap) is, or None."""
        hits = [Match(k, dual, ds, dc) for k, dual, ds, dc in self._compare(point, ap)
                if dc <= self.coeff_tol]
        return min(hits, key=lambda m: (m.coeff, m.spectral)) if hits else None

    def near_misses(self, point, ap):
        """Known L-points spectrally within the tolerance whose coefficients differ: the
        candidate may be a new neighbour of a known point."""
        return [Match(k, dual, ds, dc) for k, dual, ds, dc in self._compare(point, ap)
                if dc > self.coeff_tol]

    def summary(self):
        notes = []
        if self.skipped_failed:
            notes.append("%d failure records skipped" % self.skipped_failed)
        if self.skipped_unreadable:
            notes.append("%d unreadable lines skipped" % self.skipped_unreadable)
        return "%d known L-points of %s from %d file(s)%s" % (
            len(self.points), self.family.name, len(self.files),
            " (%s)" % "; ".join(notes) if notes else "")


def _is_prime(n):
    return n > 1 and all(n % q for q in range(2, int(n ** 0.5) + 1))


# ---------------------------------------------------------------------------
# A new find, as an entry of the data format
# ---------------------------------------------------------------------------

def _digits(x):
    """Correct digits after the decimal point for an uncertainty x."""
    import mpmath
    if not x or x <= 0:
        return -1
    return max(0, int(mpmath.floor(-mpmath.log10(x))))


def _round_text(x, decimals):
    import mpmath
    from decimal import Decimal, ROUND_HALF_EVEN, localcontext
    digits = int(mpmath.mp.dps) + 10
    s = mpmath.nstr(x, digits, strip_zeros=False, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)
    with localcontext() as ctx:
        ctx.prec = digits + decimals + 10
        text = format(Decimal(s).quantize(Decimal(1).scaleb(-decimals),
                                          rounding=ROUND_HALF_EVEN), "f")
    if text.startswith("-") and set(text[1:]) <= set("0."):
        text = text[1:]
    return text


def _fraction_text(x):
    """A positive mpf (box size) -> an exact rational string of its 4-digit rounding."""
    import mpmath
    from fractions import Fraction
    from decimal import Decimal
    q = Fraction(Decimal(mpmath.nstr(x, 4, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)))
    return str(q.numerator) if q.denominator == 1 else "%d/%d" % (q.numerator, q.denominator)


def new_entry(family, res, command, start_point):
    """The data-format entry for an L-point found and refined by lsearch (a result dict
    with status 'success' or 'converged').  It can be refined further by refine_step.py
    and is read by KnownPoints.load.  The point is stored as found (not moved to a
    canonical spelling); the accuracy of the point is the digits of its determination, and
    that of the coefficients is unknown (-1).  As in refine_step.py, numbers are written
    with the digits left when the detectors were computed (working precision minus
    log10 of the condition number)."""
    import mpmath
    point = res["point"]
    det = res.get("determination") or res.get("box")
    box = res.get("box")
    acc = _digits(det)
    wp = int(res.get("wp") or mpmath.mp.dps)
    cond = res.get("cond")
    left = (wp - float(mpmath.log10(cond))) if cond else wp
    # as refine_step.py: keep the digits that were left when the detectors were computed
    decimals = max(acc + 3, int(math.floor(left)), 6)
    sol = res["sol"]
    landscape = family.landscape
    if landscape.sign is not None:
        s = landscape.sign
        sign = str(int(mpmath.re(s))) if mpmath.im(s) == 0 and mpmath.re(s) in (1, -1) else \
            {"re": [mpmath.nstr(mpmath.re(s), 30), -1], "im": [mpmath.nstr(mpmath.im(s), 30), -1]}
    else:
        e = sol["epsilon"]
        sign = {"re": [_round_text(mpmath.re(e), decimals), -1],
                "im": [_round_text(mpmath.im(e), decimals), -1]}
    coefficients = {}
    for p in sol["primes"]:
        for j, c in enumerate(sol["ap"][p], 1):
            coefficients[str(p ** j)] = {"re": [_round_text(mpmath.re(c), decimals), -1],
                                         "im": [_round_text(mpmath.im(c), decimals), -1]}
    stamp = datetime.datetime.now()
    return {
        "id": "new-%s-%s" % (stamp.strftime("%Y%m%dT%H%M%S"),
                             "_".join(mpmath.nstr(x, 8) for x in point)),
        "landscape": family.name,
        "lmfdb_label": None,
        "lmfdb_dual_label": None,
        "self_dual": None,
        "point": [[_round_text(x, decimals), acc] for x in point],
        "sign": sign,
        "coefficients": coefficients,
        "search": {
            "box_size": _fraction_text(box),
            "truncation_error": "1/1%s" % ("0" * int(res.get("accuracy", 8))),
            "working_precision": str(wp),
            "detector_precision": ["%.4f" % left, -1],
            "accuracy_digits": str(res.get("accuracy")),
            "determination": mpmath.nstr(det, 3) if det else None,
            "detector_residual": mpmath.nstr(res["det_res"], 3) if res.get("det_res") is not None else None,
            "coefficient_fit_residual": mpmath.nstr(res["coeff_fit_res"], 3)
            if res.get("coeff_fit_res") is not None else None,
            "status": res.get("status"),
            "reason": res.get("reason"),
        },
        "source": {"program": "lsearch.py", "method": "L-functions out of nothing",
                   "start_point": [mpmath.nstr(x, 12) for x in start_point],
                   "date": stamp.isoformat(timespec="seconds"), "command": command},
        "history": [],
    }
