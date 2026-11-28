# -*- coding: utf-8 -*-
"""
NIST conformance checker for HBT photon-timing runs.

This is the "second process" that sits behind the acquisition script. It reads a
saved run folder (acquisition.json, sampling_plan.json, nist_analysis_*/,
hbt_g2_*/, measurements.json) and compares it, requirement by requirement,
against the NIST documents the research is assessed against:

  * SP 800-90B  (entropy sources; non-IID track, health tests)
  * SP 800-22r1a (statistical tests; the three implemented here)

It has NO hardware, plotting or Time Tagger dependency, so it also runs on a
laptop away from the bench:

    python nist_conformance.py "D:\\measurements\\RUN"

Outputs, written into the run folder:
    nist_conformance.json   machine-readable checklist
    NIST_SUMMARY.md         the same checklist, readable, with next steps

Status vocabulary (deliberately conservative):
    PASS        an objective requirement was checked and met
    FAIL        an objective requirement was checked and NOT met
    WARN        advisory (script-defined threshold or missing documentation)
    NOT_RUN     the check could not run yet (e.g. estimator not configured)
    UNASSESSED  needs evidence this bench cannot produce from one recording
    INFO        a reported number with no NIST pass/fail threshold

Nothing here certifies a source. "ELIGIBLE" means the recording satisfies the
input requirements for the estimators that were run, not that it is compliant.
Section numbers are given as pointers for the write-up; verify them against the
current published documents before citing them in a manuscript.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binom

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
NOT_RUN, UNASSESSED, INFO = "NOT_RUN", "UNASSESSED", "INFO"

NIST_MIN_SAMPLES = 1_000_000          # SP 800-90B: sequential dataset size
SP22_MIN_SEQUENCES = 55               # SP 800-22 r1a: meaningful uniformity analysis
HEALTH_ALPHA_EXP = 20                 # SP 800-90B 4.4: alpha = 2**-20
SATURATION_WARN_FRACTION = 0.01       # script-defined advisory, NOT a NIST threshold
G2_MIN_EXPECTED_ACCIDENTALS = 25      # script-defined advisory, same as the HBT code
MEMORY_BYTES_PER_EVENT = 8


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquisition_problems(info):
    """Single source of truth for 'is this recording usable at all'."""
    problems = []
    if info.get("valid") is not True or info.get("status") not in {"complete", "stopped_by_user"}:
        problems.append("Acquisition is not marked complete or normally stopped")
    for key in ("missed_events", "non_photon_tags", "hardware_overflows"):
        if type(info.get(key)) is not int or info[key] != 0:
            problems.append(f"{key} must be explicitly recorded as zero")
    return problems


def check(cid, standard, requirement, status, detail, fix=None):
    return {"id": cid, "standard": standard, "requirement": requirement,
            "status": status, "detail": detail, **({"fix": fix} if fix else {})}


# ============================================================
# SP 800-90B CONTINUOUS HEALTH TESTS (section 4.4)
# ============================================================

def repetition_count_cutoff(h_bits):
    """C = 1 + ceil(-log2(alpha) / H), alpha = 2**-20."""
    if not h_bits > 0:
        raise ValueError("Entropy estimate must be positive")
    return 1 + math.ceil(HEALTH_ALPHA_EXP / h_bits)


def adaptive_proportion_params(h_bits, binary):
    """Window and cutoff: W=1024 for binary data else 512; C = 1 + CRITBINOM(W, 2**-H, 1-alpha)."""
    if not h_bits > 0:
        raise ValueError("Entropy estimate must be positive")
    window = 1024 if binary else 512
    cutoff = 1 + int(binom.ppf(1 - 2.0 ** -HEALTH_ALPHA_EXP, window, 2.0 ** -min(h_bits, 64)))
    return window, min(cutoff, window)


def repetition_count_test(symbols, cutoff):
    """Longest run of identical symbols, and the number of runs reaching the cutoff."""
    s = np.asarray(symbols)
    if s.size == 0:
        return {"longest_run": 0, "alarms": 0, "cutoff": cutoff}
    edges = np.flatnonzero(s[1:] != s[:-1]) + 1
    bounds = np.concatenate(([0], edges, [s.size]))
    runs = np.diff(bounds)
    return {"longest_run": int(runs.max()), "alarms": int(np.count_nonzero(runs >= cutoff)),
            "cutoff": cutoff}


def adaptive_proportion_test(symbols, window, cutoff):
    """Non-overlapping windows; count of the first symbol within its window >= cutoff alarms."""
    s = np.asarray(symbols)
    windows = s.size // window
    if windows == 0:
        return {"windows": 0, "alarms": 0, "max_count": 0, "cutoff": cutoff, "window": window}
    block = s[:windows * window].reshape(windows, window)
    counts = np.count_nonzero(block == block[:, :1], axis=1)
    return {"windows": windows, "alarms": int(np.count_nonzero(counts >= cutoff)),
            "max_count": int(counts.max()), "cutoff": cutoff, "window": window}


def health_tests(symbol_file, h_bits):
    symbols = np.fromfile(symbol_file, dtype=np.uint8)
    binary = len(np.unique(symbols)) <= 2
    rct = repetition_count_test(symbols, repetition_count_cutoff(h_bits))
    window, cutoff = adaptive_proportion_params(h_bits, binary)
    apt = adaptive_proportion_test(symbols, window, cutoff)
    return {"H_used_bits_per_symbol": h_bits, "samples": int(symbols.size),
            "repetition_count": rct, "adaptive_proportion": apt,
            "note": "Cutoffs use the assessed H; a real device needs these running continuously "
                    "with the entropy claim made before deployment."}


# ============================================================
# PRE-FLIGHT: will this plan be able to satisfy the standards?
# ============================================================

def find_estimator(configured=None):
    """Locate the official ea_non_iid executable. Returns (path or None, detail)."""
    if configured:
        resolved = shutil.which(str(configured))
        if resolved:
            return str(Path(resolved).resolve()), "configured"
        return None, f"configured path not found: {configured}"
    resolved = shutil.which("ea_non_iid")
    if resolved:
        return str(Path(resolved).resolve()), "found on PATH"
    return None, "not configured"


def preflight(plan, target_a, timeout_s, estimator=None, metadata=None, rate_guardrail_cps=100_000):
    """Checks that can be made BEFORE the hardware is opened. Never raises on shortfalls."""
    need = plan["sample_count"] + 1            # N intervals need N+1 timestamps
    items = []
    if target_a is None:
        items.append(check("PRE-TARGET", "SP 800-90B 3.1", "Enough events per detector",
                           INFO, f"Continuous run: stop only after BOTH detectors have >= {need:,} events.",
                           "Press Ctrl+C once when the live readout shows both channels at 100%."))
        eligible_target = True
    elif target_a >= need:
        eligible_target = True
        items.append(check("PRE-TARGET", "SP 800-90B 3.1", "Enough events per detector", PASS,
                           f"Target {target_a:,} A events >= {need:,}. Run continues until detector B "
                           f"also reaches {need:,}."))
    else:
        eligible_target = False
        items.append(check("PRE-TARGET", "SP 800-90B 3.1", "Enough events per detector", WARN,
                           f"Target {target_a:,} < {need:,}: this will be a DIAGNOSTIC run. "
                           "Useful for alignment and rates; it cannot meet the 90B input size.",
                           "Use the Full run or Continuous mode for an assessment recording."))
    if timeout_s and eligible_target and target_a is not None:
        items.append(check("PRE-RATE", "bench", "Detector rate high enough to finish before the timeout",
                           INFO, f"Each detector must average >= {max(target_a, need) / timeout_s:,.0f} cps "
                                 f"to reach its target in {timeout_s} s (guardrail: <= {rate_guardrail_cps:,} cps)."))
    n_bits = plan["sp22_sequence_bits"]
    interval_target = 2 * SP22_MIN_SEQUENCES * n_bits
    have = plan["sample_count"] // 2
    seqs = have // n_bits
    status = PASS if plan["sample_count"] >= interval_target else INFO
    items.append(check("PRE-22", "SP 800-22 4.2", f">= {SP22_MIN_SEQUENCES} sequences for aggregate analysis", status,
                       f"{plan['sample_count']:,} intervals give at most {seqs} sequences of {n_bits:,} bits "
                       f"(before ties). Aggregate analysis needs ~{interval_target:,}+ intervals.",
                       None if status == PASS else "Raise RAW_SAMPLE_COUNT (and FULL_A_EVENTS/FULL_TIMEOUT_S) if you "
                       "want the SP 800-22 uniformity analysis."))
    path, how = find_estimator(estimator)
    items.append(check("PRE-90B-TOOL", "SP 800-90B 6.3", "Official ea_non_iid executable available",
                       PASS if path else WARN, f"{path} ({how})" if path else f"Estimator {how}.",
                       None if path else "Menu 'Set 90B estimator'. On Windows run the analysis in WSL/Linux, "
                       "or the entropy step stays NOT_RUN."))
    if plan.get("provenance") != "before_acquisition":
        items.append(check("PRE-PLAN", "SP 800-90B 3.1", "Sampling plan fixed before data collection",
                           WARN, f"Plan provenance is '{plan.get('provenance')}'."))
    meta = metadata or {}
    missing = [k for k, v in meta.items() if v in (None, "")]
    items.append(check("PRE-META", "bench", "Run documentation (operator, sample, TEC, bias current)",
                       PASS if not missing else WARN,
                       "Complete." if not missing else "Missing: " + ", ".join(missing),
                       None if not missing else "Menu 'Edit metadata' - these end up in the run record."))
    memory_mb = 2 * max(target_a or 0, need) * MEMORY_BYTES_PER_EVENT / 1e6
    items.append(check("PRE-MEM", "bench", "Memory for in-RAM timestamp arrays", INFO,
                       f"~{memory_mb:,.0f} MB for both channels at the target size."))
    return items


# ============================================================
# EVALUATE A SAVED RUN
# ============================================================

def _latest(folder, pattern):
    found = sorted(Path(folder).glob(pattern), key=lambda p: p.name)
    return found[-1] if found else None


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _channel_checks(label, ch, plan, folder, nist_dir):
    items = []
    n = plan["sample_count"]
    # --- SP 800-90B ---
    ok = ch.get("selection_complete") is True and ch.get("selected_intervals", 0) >= NIST_MIN_SAMPLES
    have, want = ch.get("available_intervals", 0), max(n, NIST_MIN_SAMPLES)
    items.append(check(f"90B-DATA-{label}", "SP 800-90B 3.1", f"{NIST_MIN_SAMPLES:,} consecutive samples (SPAD {label})",
                       PASS if ok else FAIL,
                       f"{have:,} intervals available, {ch.get('selected_intervals', 0):,} selected of {n:,} planned.",
                       None if ok else f"Record at least {max(0, want - have):,} more events on SPAD {label} "
                       "(a targeted run now waits for both detectors)."))
    sat = ch.get("top_bin_samples", 0) / max(ch.get("selected_intervals", 0), 1)
    occupied = ch.get("occupied_symbols", 0)
    if occupied <= 1:
        s, d = FAIL, f"Only {occupied} occupied symbol: the digitizer carries no information."
    elif sat > SATURATION_WARN_FRACTION:
        s, d = WARN, f"{100 * sat:.1f}% of samples in the saturation bin (script advisory > {100 * SATURATION_WARN_FRACTION:.0f}%)."
    else:
        s, d = PASS, f"{occupied} occupied symbols; {100 * sat:.2f}% in the saturation bin."
    items.append(check(f"90B-DIGITIZER-{label}", "script advisory", "Digitizer informative, saturation bin small", s, d,
                       "Re-pick RAW_BIN_WIDTH_PS from pilot data before the assessment run." if s != PASS else None))
    est = ch.get("sp800_90b", {})
    status = est.get("status", "not_run")
    if status == "completed":
        h = est["initial_estimate_bits_per_symbol"]
        items.append(check(f"90B-EST-{label}", "SP 800-90B 6.3", "Non-IID min-entropy estimate (official tool)", INFO,
                           f"{h:.4f} bits/symbol of {plan['bits_per_symbol']} (initial estimate on this digitized sequence)."))
        symbol_file = nist_dir / ch.get("raw_symbol_file", "")
        if symbol_file.is_file() and h > 0:
            ht = health_tests(symbol_file, h)
            rct, apt = ht["repetition_count"], ht["adaptive_proportion"]
            alarms = rct["alarms"] + apt["alarms"]
            items.append(check(f"90B-HEALTH-{label}", "SP 800-90B 4.4", "Repetition-count and adaptive-proportion tests", PASS if not alarms else FAIL,
                               f"RCT longest run {rct['longest_run']} (cutoff {rct['cutoff']}); APT max {apt['max_count']}/{apt['window']} "
                               f"(cutoff {apt['cutoff']}) over {apt['windows']} windows; {alarms} alarms.",
                               None if not alarms else "Alarms in a stationary recording mean drift, afterpulsing or a bad entropy claim."))
            items[-1]["measurements"] = ht
        else:
            items.append(check(f"90B-HEALTH-{label}", "SP 800-90B 4.4", "Repetition-count and adaptive-proportion tests",
                               NOT_RUN, "Needs the raw symbol file and a positive entropy estimate."))
    else:
        fixes = {"not_run": "Set the estimator path (menu) and re-run Analyze.",
                 "tool_unavailable": "The configured estimator was not found or is not executable on this OS.",
                 "insufficient_samples": f"Need >= {NIST_MIN_SAMPLES:,} symbols.",
                 "incomplete_sampling_plan": "Acquire the full planned prefix.",
                 "timeout": "Raise EA_TIMEOUT_S; the estimator is slow on large inputs.",
                 "tool_error": "See raw_timing_*.ea_stderr.txt in the analysis folder.",
                 "unparsed_output": "The estimator output format was not recognized; see its stdout file."}
        items.append(check(f"90B-EST-{label}", "SP 800-90B 6.3", "Non-IID min-entropy estimate (official tool)",
                           NOT_RUN if status in ("not_run", "tool_unavailable", "insufficient_samples", "incomplete_sampling_plan")
                           else FAIL, f"Estimator status: {status}.", fixes.get(status)))
        items.append(check(f"90B-HEALTH-{label}", "SP 800-90B 4.4", "Repetition-count and adaptive-proportion tests",
                           NOT_RUN, "Cutoffs need the entropy estimate, which is not available yet."))
    # --- SP 800-22 ---
    sp = ch.get("sp800_22", {})
    seqs = sp.get("complete_sequences", 0)
    seq_bits = sp.get("sequence_bits", plan["sp22_sequence_bits"])
    if seqs == 0:
        items.append(check(f"22-SEQ-{label}", "SP 800-22 2.1-2.3", "At least one complete test sequence", NOT_RUN,
                           f"{ch.get('bits_generated', 0):,} bits extracted; one sequence needs {seq_bits:,}.",
                           f"Need ~{2 * seq_bits:,} intervals per sequence."))
    else:
        for name, title in (("frequency", "Frequency (monobit)"), ("block_frequency", "Block frequency"), ("runs", "Runs")):
            summ = sp["summary"][name]
            if summ["aggregate_status"] == "evaluated":
                good = summ.get("pass_fraction_in_interval") and summ.get("uniformity_pass")
                items.append(check(f"22-{name.upper()}-{label}", "SP 800-22 4.2", f"{title}: pass proportion and p-value uniformity",
                                   PASS if good else FAIL,
                                   f"{summ['passes']}/{summ['sequences']} sequences passed; uniformity p = {summ['uniformity_p']:.4g}."))
            else:
                short = SP22_MIN_SEQUENCES - seqs
                items.append(check(f"22-{name.upper()}-{label}", "SP 800-22 4.2", f"{title}: per-sequence results",
                                   INFO, f"{summ['passes']}/{summ['sequences']} sequences passed at alpha {sp['alpha']}; "
                                         f"aggregate analysis needs {short} more sequences ({short * seq_bits:,} more bits).",
                                   "Longer recording for the aggregate verdict."))
        if sp.get("runs_prerequisite_failures"):
            items[-1]["detail"] += f" Runs prerequisite failed in {sp['runs_prerequisite_failures']} sequence(s)."
    return items


def evaluate_run(folder):
    """Build, save and return the conformance report for one saved run folder."""
    folder = Path(folder)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "run_folder": str(folder.resolve()),
              "checks": [], "next_steps": []}
    checks = report["checks"]
    info_path = folder / "acquisition.json"
    if not info_path.is_file():
        checks.append(check("INT-FILES", "bench", "acquisition.json present", FAIL, "Not a saved run folder."))
        return _finish(folder, report)
    info = _load(info_path)
    problems = acquisition_problems(info)
    checks.append(check("INT-LOSS", "SP 800-90B 3.1 / bench", "No lost, invalid or overflowed events",
                        FAIL if problems else PASS, "; ".join(problems) if problems else
                        f"{info.get('raw_events')} events, 0 missed, 0 non-photon, 0 overflows.",
                        "Repeat the recording; lost tags break the consecutive-sample requirement." if problems else None))
    plan_path = folder / "sampling_plan.json"
    plan = _load(plan_path) if plan_path.is_file() else None
    if plan is None:
        checks.append(check("INT-PLAN", "SP 800-90B 3.1", "Sampling plan fixed before collection", WARN,
                            "No sampling_plan.json: this is a retrospective legacy run."))
    else:
        pre = plan.get("provenance") == "before_acquisition"
        checks.append(check("INT-PLAN", "SP 800-90B 3.1", "Sampling plan fixed before collection", PASS if pre else WARN,
                            f"Plan provenance: {plan.get('provenance')}."))
    nist_dir = _latest(folder, "nist_analysis_*")
    nist = _load(nist_dir / "nist_report.json") if nist_dir and (nist_dir / "nist_report.json").is_file() else None
    if nist is None:
        checks.append(check("INT-ANALYSIS", "bench", "NIST analysis has been run", NOT_RUN,
                            "No nist_analysis_* folder with a report.", "Run Analyze on this folder."))
        return _finish(folder, report)
    if nist.get("status") == "blocked":
        checks.append(check("INT-ANALYSIS", "bench", "NIST analysis ran on this data", FAIL,
                            "Analysis was blocked: " + "; ".join(nist.get("problems", [])),
                            "Fix the listed problem, or repeat the recording."))
        return _finish(folder, report)
    plan = nist["sampling_plan"]
    # Raw arrays must still match the hashes recorded when they were analysed.
    mismatches = []
    for label, ch in nist["channels"].items():
        raw = folder / f"raw_ch{info['channels'][0 if label == 'A' else 1]}.npy"
        if raw.is_file() and sha256_file(raw) != ch.get("raw_timestamps_sha256"):
            mismatches.append(label)
    checks.append(check("INT-HASH", "bench provenance", "Raw timestamps unchanged since analysis",
                        FAIL if mismatches else PASS,
                        f"Hash mismatch on SPAD {', '.join(mismatches)}." if mismatches else "SHA-256 of raw arrays matches the report."))
    for label in ("A", "B"):
        if label in nist["channels"]:
            checks += _channel_checks(label, nist["channels"][label], plan, folder, nist_dir)
    checks.append(check("90B-RESTART", "SP 800-90B 3.1", "1000 restarts x 1000 samples", UNASSESSED,
                        "One continuous recording is not restart data; needs power-cycle/restart acquisitions."))
    checks.append(check("90B-MODEL", "SP 800-90B 3.2-3.3, 4", "Noise-source model, entropy claim, operating-condition evidence",
                        UNASSESSED, "Physical argument and multi-condition data (temperature/current sweeps) are research work."))
    checks.append(check("22-REST", "SP 800-22 2.4-2.15", "Remaining 12 tests of the full suite", UNASSESSED,
                        "Run the official STS on interval_bits_*.txt for the full suite."))
    # Physical diagnostics.
    meas_path = folder / "measurements.json"
    if meas_path.is_file():
        meas = _load(meas_path)
        hot = [k for k in ("A_above_warning_cps", "B_above_warning_cps") if meas.get(k)]
        dead = {k: v for k, v in meas.get("dead_time_violations", {}).items() if v}
        s = WARN if hot or dead else PASS
        d = f"A {meas.get('A_cps', 0):,.0f} cps, B {meas.get('B_cps', 0):,.0f} cps."
        if hot:
            d += " Above the rate guardrail."
        if dead:
            d += f" Dead-time violations: {dead}."
        checks.append(check("BENCH-RATE", "bench guardrail", "Rates below guardrail, no dead-time violations", s, d,
                            "Add ND attenuation; high rates cause saturation and afterpulsing." if s != PASS else None))
    g2_dir = _latest(folder, "hbt_g2_*")
    if g2_dir and (g2_dir / "g2_report.json").is_file():
        g2 = _load(g2_dir / "g2_report.json")
        if g2.get("status") == "estimated":
            cb = g2["central_bin"]
            low = cb["expected_accidental_counts"] < G2_MIN_EXPECTED_ACCIDENTALS
            checks.append(check("HBT-STAT", "HBT diagnostic", "Central-bin statistics adequate", WARN if low else PASS,
                                f"g2(0) bin average {cb['g2_bin_average']:.3f}, 95% interval "
                                f"[{cb['approximate_poisson_95_interval'][0]:.3f}, {cb['approximate_poisson_95_interval'][1]:.3f}], "
                                f"{cb['expected_accidental_counts']:.0f} expected accidentals.",
                                "Record longer or raise the rate within the guardrail." if low else None))
        else:
            checks.append(check("HBT-STAT", "HBT diagnostic", "g2 estimated", WARN,
                                g2.get("problem") or f"status {g2.get('status')}"))
    return _finish(folder, report)


def _finish(folder, report):
    checks = report["checks"]
    counts = {}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    hard_fail = [c for c in checks if c["status"] == FAIL]
    not_run = [c for c in checks if c["status"] == NOT_RUN]
    if hard_fail:
        verdict = "NOT ELIGIBLE"
    elif not_run:
        verdict = "INCOMPLETE"
    else:
        verdict = "ELIGIBLE"
    report["verdict"] = verdict
    report["verdict_meaning"] = {
        "ELIGIBLE": "Input requirements for the estimators that ran are met. This is NOT certification.",
        "INCOMPLETE": "No failures, but some checks could not run yet; see NOT_RUN items.",
        "NOT ELIGIBLE": "At least one objective requirement failed; see FAIL items.",
    }[verdict]
    report["counts"] = counts
    seen = set()
    for c in hard_fail + not_run + [c for c in checks if c["status"] == WARN]:
        if c.get("fix") and c["fix"] not in seen:
            seen.add(c["fix"])
            report["next_steps"].append(f"[{c['id']}] {c['fix']}")
    path = Path(folder)
    if path.is_dir():
        (path / "nist_conformance.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (path / "NIST_SUMMARY.md").write_text(format_markdown(report), encoding="utf-8")
    return report


_ICON = {PASS: "PASS ", FAIL: "FAIL ", WARN: "WARN ", NOT_RUN: "n/run", UNASSESSED: "n/ass", INFO: "info "}


def format_scorecard(report, width=100):
    lines = ["", "=" * 70, f"NIST CONFORMANCE: {report['verdict']}   ({report['verdict_meaning']})", "=" * 70]
    for c in report["checks"]:
        lines.append(f"[{_ICON[c['status']]}] {c['id']:<22} {c['detail']}"[:width + 30])
    if report["next_steps"]:
        lines.append("-" * 70 + "\nNext steps:")
        lines += [f"  - {s}" for s in report["next_steps"]]
    lines.append("Saved: NIST_SUMMARY.md / nist_conformance.json in the run folder.")
    return "\n".join(lines)


def format_markdown(report):
    out = [f"# NIST conformance summary: {report['verdict']}", "", report["verdict_meaning"], "",
           f"Run: `{report['run_folder']}`  ", f"Generated: {report['created_utc']}", "",
           "| Status | Check | Standard | Detail |", "|---|---|---|---|"]
    for c in report["checks"]:
        out.append(f"| {c['status']} | `{c['id']}` {c['requirement']} | {c['standard']} | {c['detail']} |")
    if report["next_steps"]:
        out += ["", "## Next steps", *[f"- {s}" for s in report["next_steps"]]]
    out += ["", "_Not a certification. Section numbers are pointers; verify against the published documents._", ""]
    return "\n".join(out)


def format_preflight(items):
    lines = ["", "-" * 70, "PRE-FLIGHT (does this setup satisfy the NIST plan?)", "-" * 70]
    for c in items:
        lines.append(f"[{_ICON[c['status']]}] {c['detail']}")
        if c.get("fix") and c["status"] in (WARN, FAIL, NOT_RUN):
            lines.append(f"         -> {c['fix']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a saved HBT run against NIST requirements.")
    parser.add_argument("folder", nargs="?", type=Path, help="Saved run folder")
    args = parser.parse_args(argv)
    if args.folder is None:
        parser.error("give a run folder")
    report = evaluate_run(args.folder)
    print(format_scorecard(report))
    return 0 if report["verdict"] != "NOT ELIGIBLE" else 1


if __name__ == "__main__":
    sys.exit(main())
