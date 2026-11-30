"""Rows of the C.4 table on the two-community instances, from the run folders.

sPDLP+snap: geometric mean over seeds 11, 22, 33 of iterations and time.
sPDLP, PDLP: iterations, time, and the smallest w_l in brackets when it is
below 1 - 1e-3 (dagger).  MOSEK: single-threaded time if present, else the
multithreaded one; HiGHS: time.  "t.l." = time limit, "o.o.m." = out of
memory, "--" = not run.  Usage: python table_rows.py
"""
import csv
import json
import math
from pathlib import Path

C4 = Path(__file__).resolve().parent.parent
RUNS = C4 / "runs"
SIZES = [10000, 30000, 100000, 300000, 500000, 700000]


def run(name, label):
    """(reason, iterations, time, min w) of a PDLP run, or None."""
    out = RUNS / f"o_{name}_{label}"
    files = list(out.glob("*_summary.json"))
    if not files:
        return None
    d = json.loads(files[0].read_text())
    k = int(name.rsplit("_w", 1)[1])
    w = [float(v) for v in (out / f"{name}_primal.txt").read_text().split()[-k:]]
    return (d["termination_reason"].replace("TERMINATION_REASON_", ""),
            d["iteration_count"], d["solve_time_sec"], min(w))


def commercial(path):
    out = {}
    if path.exists():
        with open(path) as fh:
            for r in csv.DictReader(fh):
                out[r["instance"], r["solver"]] = (r["status"], float(r["solve_time_sec"]))
    return out


def gm(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def num(v):
    return f"{v:,.0f}".replace(",", "{,}")


def pdlp_cells(r):
    if r is None:
        return "--", "--"
    reason, it, t, w = r
    if reason == "TIME_LIMIT":
        return num(it) + f" {{\\scriptsize[{w:.3f}]}}", "t.l."
    mark = f"$^\\dagger$ {{\\scriptsize[{w:.3f}]}}" if w < 1 - 1e-3 else ""
    return num(it) + mark, f"{t:.1f}"


def commercial_cell(c, name, solver, log_dir):
    if (name, solver) in c:
        status, t = c[name, solver]
        return f"{t:.1f}" if status == "OPTIMAL" else "t.l."
    err = log_dir / f"{name}_{solver}.log.err"
    if err.exists() and "memory allocation has failed" in err.read_text():
        return "o.o.m."
    return "--"


def size_label(n):
    e = int(math.log10(n))
    m = n // 10**e
    return f"$10^{e}$" if m == 1 else f"${m}\\cdot 10^{e}$"


def main():
    multi = commercial(RUNS / "wall_results_huge" / "wall_commercial.csv")
    one = commercial(C4 / "mosek_1thread" / "wall_results_huge" / "wall_commercial.csv")
    groups = []
    for n in SIZES:
        rows = []
        for k in (1, 8, 32):
            name = f"pagerank_n{n}_l1one_free_com50_bal_w{k}"
            snaps = [run(name, f"snap_s{s}") for s in (11, 22, 33)]
            if any(s is None for s in snaps):
                continue
            assert all(s[0] == "OPTIMAL" and s[3] > 1 - 1e-3 for s in snaps), name
            snap = (num(gm([s[1] for s in snaps])), f"{gm([s[2] for s in snaps]):.1f}")
            # MOSEK on a single thread, then multithreaded.
            mosek = commercial_cell(one, name, "mosek_presolve", C4 / "mosek_1thread")
            mosek_mt = commercial_cell(multi, name, "mosek_presolve", RUNS)
            cells = [*snap, *pdlp_cells(run(name, "spdlp_s11")), *pdlp_cells(run(name, "pdlp")),
                     mosek, mosek_mt, commercial_cell(multi, name, "highs", RUNS)]
            # Bold the best time among the runs that reached the optimum
            # (columns 1, 3, 5, 6, 7, 8; a dagger in the iteration cell marks
            # a wrong answer).
            valid = [i for i in (1, 3, 5, 6, 7, 8)
                     if cells[i].replace(".", "").isdigit()
                     and not (i in (3, 5) and "dagger" in cells[i - 1])]
            best = min(valid, key=lambda i: float(cells[i]))
            cells[best] = f"\\textbf{{{cells[best]}}}"
            label = size_label(n) if k == 1 else ""
            rows.append(f"{label} & {k} & " + " & ".join(cells) + r" \\")
        if rows:
            groups.append("\n".join(rows))
    body = "\n\\midrule\n".join(groups)
    print(body)
    # Put the rows between the marker lines of c4_communities.tex, if present.
    tex = C4 / "c4_communities.tex"
    if not tex.exists():
        return
    begin, end = "%% BEGIN TABLE BODY", "%% END TABLE BODY"
    text = tex.read_text()
    head, rest = text.split(begin, 1)
    marker_line, rest = rest.split("\n", 1)
    _, tail = rest.split(end, 1)
    tex.write_text(f"{head}{begin}{marker_line}\n{body}\n{end}{tail}")


if __name__ == "__main__":
    main()
