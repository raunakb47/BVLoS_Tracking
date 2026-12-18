#!/usr/bin/env python3
"""
Module: dispatch.py
Stage 3. Select the estimators a bucket's data supports, run them, and append
the results to the log.

Selection is a capability match, not a quality judgement. Each entry in
aoa.ESTIMATORS declares what it requires -- uniform linear geometry, a minimum
report count, tolerance of coherent sources -- and those are compared against
facts decoded in Stage 2. An estimator is either applicable or not, and both
outcomes are recorded with the reason, so adding one is a single entry in
aoa.ESTIMATORS with no change here. The report count gated on is set per
deployment in config.env; see report_gates().

Geometry comes from site.json when present. Element positions are a property of
the hardware and no signal processing recovers them, so absent site.json a
nominal half-wavelength uniform linear array is used and every result names it
in geometry_source. A bearing against a nominal array carries an unknown
per-beamformer rotation; it is reproducible and stated, which is what makes a
later calibrated run able to test it.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

import aoa
import observe

# Subcarrier spacing by standard, from the OFDM numerology: 802.11ac inherits
# 312.5 kHz, 802.11ax uses a four-times-denser 78.125 kHz grid. Needed to turn
# a subcarrier index into the frequency whose wavelength the steering uses.
SUBCARRIER_SPACING_HZ = {"AC": 312500.0, "AX": 78125.0}

_C_LIGHT = 299792458.0

_GATE_PREFIX = "MIN_REPORTS_"
_LIVE_VARIABLE = "LIVE_ESTIMATORS"


def report_gates(environ=None):
    """
    Minimum report count per estimator, from MIN_REPORTS_<NAME> in config.env.

    How many reports a bearing needs before it stops moving is a property of
    the hardware and the room, so it is configured, not coded. Unset, the count
    the estimator declares in aoa.ESTIMATORS applies. A variable naming no
    estimator, not an integer, or below the declared count raises: each would
    otherwise leave a gate silently unapplied.
    """
    environ = os.environ if environ is None else environ
    gates = {name: spec["min_reports"] for name, spec in aoa.ESTIMATORS.items()}
    for key, value in environ.items():
        if not key.startswith(_GATE_PREFIX):
            continue
        name = key[len(_GATE_PREFIX):].lower()
        if name not in gates:
            raise ValueError(f"{key} names no estimator; expected one of "
                             + ", ".join(_GATE_PREFIX + n.upper() for n in gates))
        try:
            count = int(value)
        except ValueError:
            raise ValueError(f"{key}={value!r} is not an integer") from None
        declared = aoa.ESTIMATORS[name]["min_reports"]
        if count < declared:
            raise ValueError(f"{key}={count} is below the {declared} "
                             f"report(s) {name} requires")
        gates[name] = count
    return gates


def live_estimators(environ=None):
    """
    Estimators run in a pass, from LIVE_ESTIMATORS in config.env: names from
    aoa.ESTIMATORS separated by whitespace. Unset, every entry runs.

    Which estimators fit the chunk period is a property of the deployment's
    hardware and channel width, so it is configured, not coded. An unknown name
    raises rather than leaving an intended estimator silently off.
    """
    environ = os.environ if environ is None else environ
    value = environ.get(_LIVE_VARIABLE)
    if value is None:
        return set(aoa.ESTIMATORS)
    names = set(value.split())
    unknown = sorted(names - set(aoa.ESTIMATORS))
    if unknown:
        raise ValueError(f"{_LIVE_VARIABLE} names no estimator: {', '.join(unknown)}; "
                         "expected any of " + ", ".join(aoa.ESTIMATORS))
    return names


def load_site(path):
    """
    Optional per-beamformer geometry:

        {"aa:bb:cc:dd:ee:ff": {"positions_m": [[0,0],[0.028,0],...],
                               "orientation_deg": 0.0}}

    Missing or unreadable, the caller falls back to a nominal array.
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path) as handle:
        return json.load(handle)


def geometry_for(beamformer, n_antennas, wavelength_m, site):
    """
    (positions, source, orientation_deg) for one beamformer.

    The nominal fallback is a half-wavelength uniform linear array, the spacing
    the standard's beamforming design assumes. A stated default, not a
    measurement; the source string records which was used.
    """
    entry = site.get(beamformer) or site.get(beamformer.lower())
    if entry and "positions_m" in entry:
        return (np.asarray(entry["positions_m"], dtype=float),
                "site.json",
                float(entry.get("orientation_deg", 0.0)))
    return (aoa.uniform_linear(n_antennas, wavelength_m / 2.0),
            "nominal_half_wavelength_ula",
            0.0)


def subcarrier_frequencies(standard, bandwidth_mhz, centre_mhz, n_expected, ng=None):
    """
    Absolute frequency of each reported subcarrier, or None if the set cannot
    be reconstructed.

    Uses Wi-BFI's subcarrier index table so the two cannot disagree about which
    subcarriers a report covers; a count mismatch means they have. Positions
    exist only at the native grouping, so any other ng returns None rather than
    a set the standard does not define.
    """
    if centre_mhz is None:
        return None
    sys.path.insert(0, os.environ.get("WIBFI_DIR", "../Wi-BFI"))
    try:
        from main import NATIVE_NG, subcarrier_indices
    except ImportError:
        return None
    if ng is not None and ng != NATIVE_NG.get(standard):
        return None
    indices = subcarrier_indices(standard, int(bandwidth_mhz))
    if indices is None or len(indices) != n_expected:
        return None
    spacing = SUBCARRIER_SPACING_HZ.get(standard)
    if spacing is None:
        return None
    return float(centre_mhz) * 1e6 + np.asarray(indices, dtype=float) * spacing


def coherence(covariances):
    """
    Similarity of consecutive per-report covariances, two ways.

    A diagnostic, not a gate: averaging reports is sound only while they
    describe the same spatial state, and how long that lasts is a property of
    the deployment.

    "matrix" compares whole covariances and includes the diagonal, which is
    per-antenna power and drifts slowly whatever the bearing does. "principal"
    compares dominant eigenvectors, which is what a bearing estimate reads.
    """
    if len(covariances) < 2:
        return None

    def principal(matrix):
        _, vectors = np.linalg.eigh(matrix)
        return vectors[:, -1]

    matrix_scores, principal_scores = [], []
    for a, b in zip(covariances[:-1], covariances[1:]):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 0 and nb > 0:
            matrix_scores.append(abs(np.vdot(a, b)) / (na * nb))
            principal_scores.append(abs(np.vdot(principal(a), principal(b))))
    if not matrix_scores:
        return None
    return {"matrix": float(np.median(matrix_scores)),
            "principal": float(np.median(principal_scores))}


def _is_grouped(standard, ng):
    """
    Whether a report covers fewer subcarriers than the standard's full set.

    True when Ng is unknown: an undecoded grouping is not evidence of the
    native one, and the frequency-dependent estimators must not run on it.
    """
    sys.path.insert(0, os.environ.get("WIBFI_DIR", "../Wi-BFI"))
    try:
        from main import NATIVE_NG
    except ImportError:
        return True
    return ng != NATIVE_NG.get(standard)


def applicable(name, spec, facts, min_reports):
    """
    Whether an estimator can run on this bucket, and why not when it cannot.

    Every test compares a declared or configured requirement against a decoded
    fact; none consults a measurement's value.
    """
    if spec["needs_uniform_linear"] and not facts["uniform_linear"]:
        return False, "geometry is not a uniform linear array"
    if facts["n_reports"] < min_reports:
        return False, (f"needs {min_reports} reports, {facts['n_reports']} "
                       "pending since its last output")
    if spec["needs_geometry"] and facts["n_antennas"] < 2:
        return False, f"needs at least 2 elements, beamformer has {facts['n_antennas']}"
    if spec["uses_frequency_dimension"]:
        # Stated before the generic check below so a grouped bucket names
        # grouping rather than reporting an unreconstructable frequency set.
        if facts["grouped"]:
            return False, f"grouped feedback (Ng={facts['grouping_ng']}) defines no " \
                          "subcarrier positions"
        if facts["frequencies_hz"] is None:
            return False, "subcarrier frequencies could not be reconstructed"
    # MUSIC needs at least one noise eigenvector.
    if name == "music" and facts["n_antennas"] < 2:
        return False, "no noise subspace on a single element"
    return True, None


def rssi_summary(readings):
    """
    Median of the combined signal and of each chain, in dBm, over the readings
    that have one; None when none do.

    readings is a sequence of (combined dBm or None, [chain dBm, ...]). The
    median is taken in dB: it commutes with the dB conversion, unlike a mean.
    Chains are summarised only when every reading carries the same number.
    """
    combined = [c for c, _ in readings if c is not None]
    if not combined:
        return None
    chains = [ch for c, ch in readings if c is not None]
    widths = {len(ch) for ch in chains}
    return {
        "median_dbm": float(np.median(combined)),
        "n": len(combined),
        "chains_median_dbm": ([float(v) for v in np.median(np.array(chains), axis=0)]
                              if len(widths) == 1 and widths != {0} else None),
    }


def _slice_id(t_first, t_last, n_reports):
    """Identifies a report set within a bucket: first and last timestamp, count."""
    return f"{t_first!r}/{t_last!r}/{n_reports}"


def solve_bucket(records, log_prefix, site, max_reports=None, gates=None,
                 live=None, since=None):
    """
    Run every live, applicable estimator over one bucket, returning their
    results and the facts selection used. gates defaults to report_gates(),
    live to live_estimators().

    since maps an estimator to the t_last of its previous output for this
    bucket; it runs only on reports after that, once they meet its gate.
    Absent from since, an estimator runs on every record given. Each result
    that ran carries its own n_reports, t_first, t_last and slice_id; facts
    describe the union of the records given.

    role "primary" marks an estimator's own output. For each slice a primary
    used, every other live estimator whose gate the slice meets also runs on
    exactly that slice with role "companion", so outputs with one slice_id rest
    on identical reports.
    """
    since = since or {}
    gates = report_gates() if gates is None else gates
    live = live_estimators() if live is None else live
    records = sorted(records, key=lambda r: r["t"])
    if max_reports:
        records = records[-max_reports:]
    head = records[0]
    n_antennas = head["nr"]
    centre_mhz = head.get("freq_mhz")

    v_stack = np.stack([observe.read_v_matrix(r, log_prefix) for r in records])
    gains_db = np.array([r["stream_snr"] for r in records], dtype=float)

    wavelength = (_C_LIGHT / (centre_mhz * 1e6)) if centre_mhz else None
    positions, geometry_source, orientation = geometry_for(
        head["beamformer"], n_antennas,
        wavelength if wavelength else _C_LIGHT / 5.5e9, site)

    frequencies = subcarrier_frequencies(head["standard"], head["bw"],
                                         centre_mhz, head["nsubc"], head["ng"])

    per_report = np.array([aoa.bff_covariance(v_stack[i:i + 1], gains_db[i:i + 1])
                           for i in range(len(records))])
    times = np.array([r["t"] for r in records])
    readings = [(r.get("rssi"), r.get("chains") or []) for r in records]

    facts = {
        "bucket": head["bucket"],
        "transmitter": head["transmitter"],
        "beamformer": head["beamformer"],
        "standard": head["standard"],
        "feedback": head["feedback"],
        "n_antennas": n_antennas,
        "n_streams": head["nc"],
        "n_subcarriers": head["nsubc"],
        "bandwidth_mhz": head["bw"],
        "centre_freq_mhz": centre_mhz,
        "grouping_ng": head["ng"],
        "grouped": _is_grouped(head["standard"], head["ng"]),
        "codebook": head["codebook"],
        "n_reports": len(records),
        "time_span_s": records[-1]["t"] - records[0]["t"],
        "t_first": records[0]["t"],
        "t_last": records[-1]["t"],
        "coherence": coherence(per_report),
        "uniform_linear": bool(aoa.is_uniform_linear(positions)),
        "element_spacing_m": (float(np.linalg.norm(positions[1] - positions[0]))
                              if aoa.is_uniform_linear(positions) else None),
        "geometry_source": geometry_source,
        "orientation_deg": orientation,
        "frequencies_hz": frequencies,
        "ambiguity": (aoa.ambiguity(positions, wavelength) if wavelength else None),
        "sensitivity": (aoa.sensitivity(positions, wavelength) if wavelength else None),
    }

    def run(name, spec, mask, role):
        """One estimator on the reports selected by mask; a result entry."""
        try:
            if spec["input"] == "covariance":
                # Mean of the per-report terms: equal to bff_covariance over
                # the same reports, and additive, so any slice costs no V work.
                out = spec["function"](per_report[mask].mean(axis=0),
                                       positions, wavelength,
                                       n_snapshots=head["nsubc"],
                                       **spec.get("params", {}))
            else:
                out = spec["function"](v_stack[mask], gains_db[mask],
                                       positions, frequencies)
        except Exception as exc:                      # noqa: BLE001
            return {"estimator": name, "ran": False, "role": role,
                    "reason": f"{type(exc).__name__}: {exc}"}
        candidates = [{"bearing_deg": float(np.degrees(a)), "strength": float(s)}
                      for a, s in out["candidates_rad"][:8]]
        t_first, t_last = float(times[mask].min()), float(times[mask].max())
        entry = {
            "estimator": name,
            "ran": True,
            "role": role,
            "slice_id": _slice_id(t_first, t_last, int(mask.sum())),
            "n_reports": int(mask.sum()),
            "t_first": t_first,
            "t_last": t_last,
            # Monitor's reception of the client's reports over the same slice.
            "client_rssi": rssi_summary([readings[i] for i in np.flatnonzero(mask)]),
            "n_sources": out["n_sources"],
            "candidates": candidates,
            "eigenvalues": (None if out["eigenvalues"] is None
                            else [float(v) for v in out["eigenvalues"]]),
        }
        if "delay_at_peak_s" in out and candidates:
            peak = int(np.argmin(np.abs(out["grid_rad"] -
                                        np.radians(candidates[0]["bearing_deg"]))))
            entry["relative_delay_s"] = float(out["delay_at_peak_s"][peak])
        return entry

    # Primary outputs: each estimator on its own pending reports, once they
    # meet its gate. These set the estimator's carry state.
    results = []
    slices = {}
    for name, spec in aoa.ESTIMATORS.items():
        if name not in live:
            results.append({"estimator": name, "ran": False,
                            "reason": f"not in {_LIVE_VARIABLE}"})
            continue
        pending = (times > since[name]) if name in since else np.ones(len(times), bool)
        ok, reason = applicable(name, spec, dict(facts, n_reports=int(pending.sum())),
                                gates[name])
        if not ok:
            results.append({"estimator": name, "ran": False, "reason": reason})
            continue
        entry = run(name, spec, pending, "primary")
        results.append(entry)
        if entry["ran"]:
            slices.setdefault(entry["slice_id"], pending)

    # Companion outputs: every other live estimator on exactly each slice a
    # primary output used, so Stage 4 can compare estimators on identical
    # reports without delaying any primary. They leave carry state unchanged.
    done = {(r["estimator"], r["slice_id"]) for r in results if r.get("ran")}
    for slice_id, mask in slices.items():
        for name, spec in aoa.ESTIMATORS.items():
            if name not in live or (name, slice_id) in done:
                continue
            ok, _ = applicable(name, spec, dict(facts, n_reports=int(mask.sum())),
                               gates[name])
            if ok:
                results.append(run(name, spec, mask, "companion"))

    facts.pop("frequencies_hz")
    return facts, results


def ap_record(bssid, beacons, beamformers, pass_index, tag):
    """
    One AP's Beacons and Probe Responses since its previous record: the
    monitor's reception of the AP, for AP ranging in Stage 4.

    A report names its AP only as the receiver address, which need not equal
    the BSSID, so beamformers lists those in the log matching the BSSID or any
    transmitter address seen with it; empty means no report links to this AP.
    tx_power_dbm is the advertised ceiling from the latest frame carrying it,
    not a measured power. tpc_tx_power_dbm is the power the AP states it used,
    from the latest TPC Report element, or None.
    """
    transmitters = sorted({b["transmitter"] for b in beacons})
    advertised = [b["tx_power_dbm"] for b in beacons if b.get("tx_power_dbm") is not None]
    stated = [b["tpc_tx_power_dbm"] for b in beacons if b.get("tpc_tx_power_dbm") is not None]
    ssids = [b["ssid"] for b in beacons if b.get("ssid")]
    return {
        "kind": "ap",
        "pass": pass_index,
        "tag": tag,
        "at": time.time(),
        "bssid": bssid,
        "transmitters": transmitters,
        "beamformers": sorted(m for m in beamformers
                              if m == bssid or m in transmitters),
        "ssid": ssids[-1] if ssids else None,
        "channel": beacons[-1].get("channel"),
        "freq_mhz": beacons[-1].get("freq_mhz"),
        "tx_power_dbm": advertised[-1] if advertised else None,
        "tpc_tx_power_dbm": stated[-1] if stated else None,
        "n_frames": len(beacons),
        "t_first": beacons[0]["t"],
        "t_last": beacons[-1]["t"],
        "rssi": rssi_summary([(b.get("rssi"), b.get("chains") or []) for b in beacons]),
    }


def _station_addresses(ndpas, associations):
    """
    {(ap, aid): station address} from successful (Re)Association Responses,
    and from announcements addressed to a single station, whose receiver
    address is that station's own.
    """
    addresses = {}
    for record in sorted(associations, key=lambda r: r["t"]):
        addresses[(record["transmitter"], record["aid"])] = record["station"]
        addresses[(record["bssid"], record["aid"])] = record["station"]
    for record in ndpas:
        if record.get("receiver_individual") and len(record["stations"]) == 1:
            addresses[(record["transmitter"], record["stations"][0]["aid"])] = record["receiver"]
    return addresses


def sounding_summary(ndpas, associations, reports, pass_index, tag):
    """
    Per AP, the soundings it announced since capture start and how many of
    them the monitor holds a report for, from each station asked.

    Consecutive announcements from one AP with the same token are one
    sounding announced again, so announcements counts frames and soundings
    counts those runs. A report answers the sounding from its AP with the
    same token that precedes it, provided no other sounding from that AP
    comes between them: a sounding exchange (announcement, NDP, feedback)
    completes before the AP announces the next one. A report matching no
    captured sounding in that way is counted under unannounced_reports, an
    announcement the monitor missed.

    Per station: announced is how many soundings named it, answered how many
    of those the monitor holds at least one report for, and reports its
    reports to this AP. A station whose address is not known (no
    association or single-station announcement seen) is listed by AID.
    Ranging announcements ask for no beamforming feedback and are left out.

    Cumulative, so the latest record per AP supersedes the earlier ones.
    """
    addresses = _station_addresses(ndpas, associations)
    by_ap = {}
    for record in sorted(ndpas, key=lambda r: r["t"]):
        if record["variant"] != "ranging":
            by_ap.setdefault(record["transmitter"], {"ndpas": [], "reports": []})["ndpas"].append(record)
    for record in reports:
        if record.get("sounding_token") is not None:
            by_ap.setdefault(record["beamformer"], {"ndpas": [], "reports": []})["reports"].append(record)

    summaries = []
    for ap, held in sorted(by_ap.items()):
        announced = []                                  # soundings: runs of one token
        for record in held["ndpas"]:
            if announced and announced[-1]["sounding_token"] == record["sounding_token"]:
                run = announced[-1]
                known = {s_["aid"] for s_ in run["stations"]}
                run["stations"] += [s_ for s_ in record["stations"] if s_["aid"] not in known]
                continue
            announced.append({"t": record["t"], "sounding_token": record["sounding_token"],
                              "stations": list(record["stations"])})
        times = np.array([a["t"] for a in announced])   # an array, so searchsorted is not O(n) per call
        answered = [set() for _ in announced]          # station addresses per announcement
        unannounced = 0
        per_station = {}
        for report in sorted(held["reports"], key=lambda r: r["t"]):
            per_station.setdefault(report["transmitter"], {"announced": 0, "answered": 0,
                                                           "reports": 0})["reports"] += 1
            i = int(np.searchsorted(times, report["t"], side="right")) - 1
            if i >= 0 and announced[i]["sounding_token"] == report["sounding_token"]:
                answered[i].add(report["transmitter"])
            else:
                unannounced += 1
        for record, answering in zip(announced, answered):
            for station in record["stations"]:
                address = addresses.get((ap, station["aid"]), f"aid:{station['aid']}")
                entry = per_station.setdefault(address, {"announced": 0, "answered": 0,
                                                         "reports": 0})
                entry["announced"] += 1
                entry["answered"] += int(address in answering)
        variants = {}
        for record in held["ndpas"]:
            variants[record["variant"]] = variants.get(record["variant"], 0) + 1
        span = [r["t"] for r in held["ndpas"] + held["reports"]]
        summaries.append({
            "kind": "sounding", "pass": pass_index, "tag": tag, "at": time.time(),
            "beamformer": ap,
            "t_first": min(span), "t_last": max(span),
            "announcements": len(held["ndpas"]),
            "soundings": len(announced),
            "variants": variants,
            "reports": len(held["reports"]),
            "unannounced_reports": unannounced,
            "stations": [dict(entry, station=address)
                         for address, entry in sorted(per_station.items())],
        })
    return summaries


def sounding_tally():
    """
    Running state of sounding_summary() for a log read in parts: feed each new
    part to tally_add(), read the summaries with tally_summaries().

    The log is appended in capture order, so a part's records are no older
    than the previous part's. A sounding then takes no station or report
    after a later sounding from its AP exists, and is folded into counts;
    only each AP's latest sounding stays open. Station addresses are resolved
    when the summaries are read, as in sounding_summary().
    """
    return {"associations": {}, "announced_to": {}, "aps": {}}


def _tally_ap():
    return {"open": None, "soundings": 0, "announcements": 0, "variants": {},
            "reports": 0, "unannounced": 0, "t_first": None, "t_last": None,
            "named": {}, "answered": {}, "station_reports": {}}


def _tally_fold(ap, run):
    """Count one closed sounding: per AID how often it was named, and per
    (AID, station) how often that station answered a sounding naming it."""
    for station in run["stations"]:
        aid = station["aid"]
        ap["named"][aid] = ap["named"].get(aid, 0) + 1
        for address in run["answering"]:
            ap["answered"][(aid, address)] = ap["answered"].get((aid, address), 0) + 1


def tally_add(tally, ndpas, associations, reports):
    """Add the next part of the log to a sounding_tally()."""
    for record in sorted(associations, key=lambda r: r["t"]):
        tally["associations"][(record["transmitter"], record["aid"])] = record["station"]
        tally["associations"][(record["bssid"], record["aid"])] = record["station"]
    for record in ndpas:
        if record.get("receiver_individual") and len(record["stations"]) == 1:
            tally["announced_to"][(record["transmitter"],
                                   record["stations"][0]["aid"])] = record["receiver"]
    held = {}
    for record in sorted(ndpas, key=lambda r: r["t"]):
        if record["variant"] != "ranging":
            held.setdefault(record["transmitter"], {"ndpas": [], "reports": []})["ndpas"].append(record)
    for record in reports:
        if record.get("sounding_token") is not None:
            held.setdefault(record["beamformer"], {"ndpas": [], "reports": []})["reports"].append(record)
    for address, part in held.items():
        ap = tally["aps"].setdefault(address, _tally_ap())
        runs = [ap["open"]] if ap["open"] else []
        for record in part["ndpas"]:
            ap["announcements"] += 1
            ap["variants"][record["variant"]] = ap["variants"].get(record["variant"], 0) + 1
            if runs and runs[-1]["sounding_token"] == record["sounding_token"]:
                known = {s_["aid"] for s_ in runs[-1]["stations"]}
                runs[-1]["stations"] += [s_ for s_ in record["stations"] if s_["aid"] not in known]
                continue
            runs.append({"t": record["t"], "sounding_token": record["sounding_token"],
                         "stations": list(record["stations"]), "answering": set()})
            ap["soundings"] += 1
        times = np.array([r["t"] for r in runs])
        for report in sorted(part["reports"], key=lambda r: r["t"]):
            ap["reports"] += 1
            ap["station_reports"][report["transmitter"]] = (
                ap["station_reports"].get(report["transmitter"], 0) + 1)
            i = int(np.searchsorted(times, report["t"], side="right")) - 1
            if i >= 0 and runs[i]["sounding_token"] == report["sounding_token"]:
                runs[i]["answering"].add(report["transmitter"])
            else:
                ap["unannounced"] += 1
        for run in runs[:-1]:
            _tally_fold(ap, run)
        ap["open"] = runs[-1] if runs else None
        span = [r["t"] for r in part["ndpas"] + part["reports"]]
        ap["t_first"] = min(span + ([ap["t_first"]] if ap["t_first"] is not None else []))
        ap["t_last"] = max(span + ([ap["t_last"]] if ap["t_last"] is not None else []))


def tally_summaries(tally, pass_index, tag):
    """The records sounding_summary() gives for everything added so far."""
    addresses = dict(tally["associations"])
    addresses.update(tally["announced_to"])
    summaries = []
    for address, ap in sorted(tally["aps"].items()):
        counts = {"named": dict(ap["named"]), "answered": dict(ap["answered"])}
        if ap["open"]:
            _tally_fold(counts, ap["open"])
        per_station = {}
        for station, n in ap["station_reports"].items():
            per_station.setdefault(station, {"announced": 0, "answered": 0,
                                             "reports": 0})["reports"] += n
        for aid, n in counts["named"].items():
            station = addresses.get((address, aid), f"aid:{aid}")
            entry = per_station.setdefault(station, {"announced": 0, "answered": 0,
                                                     "reports": 0})
            entry["announced"] += n
            entry["answered"] += counts["answered"].get((aid, station), 0)
        summaries.append({
            "kind": "sounding", "pass": pass_index, "tag": tag, "at": time.time(),
            "beamformer": address,
            "t_first": ap["t_first"], "t_last": ap["t_last"],
            "announcements": ap["announcements"],
            "soundings": ap["soundings"],
            "variants": ap["variants"],
            "reports": ap["reports"],
            "unannounced_reports": ap["unannounced"],
            "stations": [dict(entry, station=station)
                         for station, entry in sorted(per_station.items())],
        })
    return summaries


def _report_format(record):
    """The fields that fix the shape of a report's V-matrix and its subcarriers."""
    return tuple(record.get(k) for k in ("standard", "nr", "nc", "bw", "nsubc", "ng"))


_STATE_VERSION = 1


def _new_state(log_prefix, live):
    return {"version": _STATE_VERSION, "log": os.path.abspath(log_prefix + ".jsonl"),
            "live": sorted(live), "offset": 0, "solve_size": 0,
            "nominal": {}, "raw": {}, "buckets": {}, "count": {}, "beamformer": {},
            "beacons": {}, "capabilities": {}, "latest": None,
            "sounding": sounding_tally()}


def _load_state(path, log_prefix, out_path, live):
    """
    The state the previous pass saved, or a fresh one that reads the log from
    its start. The saved state is used only when it belongs to this log, the
    log has not shrunk, the live estimators are the same, and out_path has
    exactly the size the previous pass left: the reports the state no longer
    holds are those that out_path's outputs cover.
    """
    fresh = _new_state(log_prefix, live)
    try:
        with open(path, "rb") as handle:
            state = pickle.load(handle)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
        return fresh
    solve_size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    log_size = os.path.getsize(fresh["log"]) if os.path.exists(fresh["log"]) else 0
    if (state.get("version") != _STATE_VERSION or state.get("log") != fresh["log"]
            or state.get("live") != fresh["live"] or state.get("offset", 0) > log_size
            or state.get("solve_size") != solve_size):
        return fresh
    return state


def _save_state(path, state, out_path):
    state["solve_size"] = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    temporary = path + ".tmp"
    with open(temporary, "wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def _read_new(state, log_prefix):
    """Add the complete lines appended to the log since state["offset"]."""
    if not os.path.exists(state["log"]):
        return
    with open(state["log"], "rb") as log:
        log.seek(state["offset"])
        data = log.read()
    end = data.rfind(b"\n") + 1
    state["offset"] += end
    ndpas, associations, reports = [], [], []
    for line in data[:end].splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        kind = record.get("kind")
        if kind == "ndpa":
            ndpas.append(record)
        elif kind == "association":
            associations.append(record)
        elif kind in ("beacon", "probe_response"):
            state["beacons"].setdefault(record["bssid"], []).append(record)
        elif kind == "power_capability":
            state["capabilities"][record["transmitter"]] = record
        elif kind == "bfi":
            reports.append(record)
            _add_report(state, record)
            if state["latest"] is None or record["t"] > state["latest"]:
                state["latest"] = record["t"]
    tally_add(state["sounding"], ndpas, associations, reports)


def _add_report(state, record):
    """
    File one report under a bucket whose reports all have one format.

    The bucket key carries the transmitter, the beamformer, Nr x Nc and the
    bandwidth, but not the subcarrier grouping or the standard, so reports that
    share a key can differ in subcarrier count, and those cannot be stacked.
    Reports in the format of the bucket's earliest report at the key's
    bandwidth keep the bucket's key (state["nominal"]). Every other format
    becomes a bucket of its own, keyed "<key prefix>@<bw>/<standard>/<nsubc>/
    ng<ng>", so its reports are solved like any other bucket rather than
    dropped. The earliest report never changes in an append-only log, so a
    report keeps its bucket from pass to pass.
    """
    key = record_key = record["bucket"]
    prefix, _, key_bw = key.rpartition("@")
    fmt = _report_format(record)
    if key not in state["nominal"] or state["nominal"][key] is None:
        state["nominal"][key] = fmt if str(record.get("bw")) == key_bw else None
    if fmt != state["nominal"][key]:
        key = (f"{prefix}@{record.get('bw')}/{record.get('standard')}/"
               f"{record.get('nsubc')}/ng{record.get('ng')}")
        record = dict(record, bucket=key)
    state["buckets"].setdefault(key, []).append(record)
    state["count"][key] = state["count"].get(key, 0) + 1
    state["beamformer"].setdefault(key, record["beamformer"])
    state["raw"].setdefault(key, record_key)


def _prune(state, since, ap_seen, live):
    """Drop reports no live estimator can still use and frames already in an
    "ap" record."""
    for key, records in state["buckets"].items():
        emitted = since.get(key, {})
        oldest = min((emitted.get(name, -np.inf) for name in live), default=np.inf)
        state["buckets"][key] = [r for r in records if r["t"] > oldest]
    for bssid, frames in state["beacons"].items():
        state["beacons"][bssid] = [b for b in frames if b["t"] > ap_seen.get(bssid, -np.inf)]


def _bucket_view(state):
    """The buckets grouped by the bucket key they were split from, in order of
    first appearance, so equal-count buckets keep their order from pass to
    pass."""
    return {key: state["buckets"][key] for raw in state["nominal"]
            for key in state["buckets"] if state["raw"][key] == raw}


def solve(log_prefix, site_path=None, max_reports=None, out_path=None,
          tag=None):
    """
    Run Stage 3 over every bucket in the log and append the results.

    Returns (path, bucket count, timing). Timing separates reading the log from
    solving it: the read covers the records appended since the previous pass,
    the solve grows with the bucket count and each estimator's grid.

    The log is read from where the previous pass stopped. What a later pass
    needs from earlier records is kept in a state file, DISPATCH_STATE or
    dispatch_state.pkl beside out_path (_load_state()): per bucket the reports
    still pending for some live estimator, per BSSID the frames after its
    latest "ap" record, the latest power capability per client, and the
    running sounding tally. A pass gives the same records as reading the
    whole log would.

    Each estimator carries its own pending reports per bucket: those after the
    t_last of its previous output in out_path. It runs once they meet its
    report-count gate, then starts again from the next report, so every report
    reaches one output of each estimator whose gate its bucket eventually meets,
    and outputs of one estimator never share a report. Staleness is carried in
    each output's t_first and t_last. Reports below a gate when capture stops
    stay pending. A bucket with no pending report for any live estimator gets
    no record that pass, as does one with no report newer than its previous
    record. pass and tag identify which pass a record belongs to,
    and report() renders the last.

    max_reports keeps only the latest pending reports and discards the rest.

    Beacons and Probe Responses are appended per BSSID as "ap" records, each
    covering the frames since that BSSID's previous record (ap_record()).

    The sounding summary per AP (tally_summaries()) goes to its own file,
    SOUNDING_OUT or sounding.jsonl beside out_path, written for an AP only
    when it has announcements or reports newer than its previous record.

    lag_s is measured against wall clock, so it reads as pipeline lag on a live
    capture and as the recording's age on a replay.
    """
    started = time.perf_counter()
    gates = report_gates()
    live = live_estimators()
    site = load_site(site_path)

    out_path = out_path or os.environ.get("SOLVE_OUT") or (log_prefix + ".solve.jsonl")
    pass_index = 0
    since = {}
    seen = {}
    ap_seen = {}
    if os.path.exists(out_path):
        with open(out_path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                pass_index = max(pass_index, entry.get("pass", 0) + 1)
                if entry.get("kind") == "ap":
                    ap_seen[entry["bssid"]] = max(ap_seen.get(entry["bssid"], -np.inf),
                                                  entry["t_last"])
                    continue
                bucket = entry["facts"]["bucket"]
                if "t_last" in entry["facts"]:
                    seen[bucket] = max(seen.get(bucket, -np.inf), entry["facts"]["t_last"])
                emitted = since.setdefault(bucket, {})
                for result in entry["results"]:
                    if (result.get("ran") and "t_last" in result
                            and result.get("role", "primary") == "primary"):
                        emitted[result["estimator"]] = max(
                            emitted.get(result["estimator"], -np.inf), result["t_last"])

    mark = time.perf_counter()
    state_path = os.environ.get("DISPATCH_STATE") or os.path.join(
        os.path.dirname(os.path.abspath(out_path)), "dispatch_state.pkl")
    state = _load_state(state_path, log_prefix, out_path, live)
    _read_new(state, log_prefix)
    _prune(state, since, ap_seen, live)
    buckets = _bucket_view(state)
    beacons = state["beacons"]
    capabilities = state["capabilities"]
    latest = state["latest"]
    read_s = time.perf_counter() - mark

    written = 0
    per_estimator = {}
    mark = time.perf_counter()
    beamformers = {state["beamformer"][key] for key in buckets}
    with open(out_path, "a") as handle:
        for bssid in sorted(beacons):
            fresh = sorted((b for b in beacons[bssid] if b["t"] > ap_seen.get(bssid, -np.inf)),
                           key=lambda b: b["t"])
            if fresh:
                handle.write(json.dumps(ap_record(bssid, fresh, beamformers, pass_index,
                                                  tag)) + "\n")
        for key in sorted(buckets, key=lambda k: -state["count"][k]):
            emitted = since.get(key, {})
            oldest = min((emitted.get(name, -np.inf) for name in live), default=np.inf)
            pending = [r for r in buckets[key] if r["t"] > oldest]
            if not pending or max(r["t"] for r in pending) <= seen.get(key, -np.inf):
                continue
            try:
                facts, results = solve_bucket(pending, log_prefix, site, max_reports,
                                              gates, live,
                                              {n: emitted.get(n, -np.inf) for n in live})
            except Exception as exc:                  # noqa: BLE001
                # One bucket that cannot be solved must not stop the others.
                print(f"[!] bucket {key} not solved: {type(exc).__name__}: {exc}",
                      file=sys.stderr)
                continue
            # The client's own maximum transmit power, from its latest
            # (Re)Association Request, for ranging; None when none was heard.
            capability = capabilities.get(facts["transmitter"])
            facts["tx_power_capability_dbm"] = capability and capability["max_dbm"]
            for result in results:
                if result.get("ran"):
                    per_estimator[result["estimator"]] = per_estimator.get(
                        result["estimator"], 0) + 1
            handle.write(json.dumps({"kind": "solve", "pass": pass_index,
                                     "tag": tag, "at": time.time(),
                                     "facts": facts, "results": results}) + "\n")
            written += 1
    solve_s = time.perf_counter() - mark

    sounding_path = (os.environ.get("SOUNDING_OUT")
                     or os.path.join(os.path.dirname(os.path.abspath(out_path)),
                                     "sounding.jsonl"))
    sounded = write_sounding(sounding_path,
                             tally_summaries(state["sounding"], pass_index, tag))
    _save_state(state_path, state, out_path)

    timing = {
        "read_s": read_s,
        "solve_s": solve_s,
        "total_s": time.perf_counter() - started,
        "lag_s": (time.time() - latest) if latest is not None else None,
        "estimator_runs": per_estimator,
        "sounding": sounded,
    }
    return out_path, written, timing


def write_sounding(path, summaries):
    """
    Append the sounding summary (tally_summaries()) of each AP with anything
    newer than its previous record in path. Returns {ap: [soundings, unannounced reports]}
    for the APs written.
    """
    previous = {}
    if os.path.exists(path):
        with open(path) as handle:
            for line in handle:
                if line.strip():
                    entry = json.loads(line)
                    previous[entry["beamformer"]] = entry["t_last"]
    written = {}
    with open(path, "a") as handle:
        for summary in summaries:
            if summary["t_last"] <= previous.get(summary["beamformer"], -np.inf):
                continue
            handle.write(json.dumps(summary) + "\n")
            written[summary["beamformer"]] = [summary["soundings"],
                                              summary["unannounced_reports"]]
    return written


def report(solve_path, stream=sys.stdout):
    """
    Print the last solve pass as a table, readable without parsing JSON.

    Estimators are shown side by side rather than reconciled: agreement means
    the data supports a bearing, spread means it does not, and a single
    reconciled number would hide which.

    Bearings are relative to the assumed array. Against a nominal array they
    carry an unknown per-beamformer rotation, so what compares against a real
    room is the pattern across one beamformer's clients, not a single figure.
    """
    entries = [entry for entry in (json.loads(line) for line in open(solve_path)
                                   if line.strip())
               if entry.get("kind", "solve") == "solve"]
    if not entries:
        return
    last = max(entry.get("pass", 0) for entry in entries)
    for entry in entries:
        if entry.get("pass", 0) != last:
            continue
        facts, results = entry["facts"], entry["results"]
        coh = facts.get("coherence") or {}
        print(f"\n{facts['transmitter']}  ->  {facts['beamformer']}", file=stream)
        print(f"   {facts['n_antennas']}x{facts['n_streams']} @ {facts['bandwidth_mhz']} MHz "
              f"{facts['standard']}/{facts['feedback']}   Ng={facts['grouping_ng']} "
              f"codebook={facts['codebook']}   {facts['centre_freq_mhz']} MHz",
              file=stream)
        span = facts["time_span_s"]
        print(f"   {facts['n_reports']} reports over {span:.0f} s"
              f"   coherence matrix={coh.get('matrix', float('nan')):.3f} "
              f"principal={coh.get('principal', float('nan')):.3f}", file=stream)
        print(f"   geometry {facts['geometry_source']}"
              f"   ambiguity {facts['ambiguity']:.2f}"
              f"   sensitivity {facts['sensitivity']:.1f}", file=stream)
        for result in results:
            if not result["ran"]:
                print(f"     {result['estimator']:17s} not run: {result['reason']}",
                      file=stream)
                continue
            bearings = "  ".join(f"{c['bearing_deg']:+7.1f}"
                                 for c in result["candidates"][:4])
            extra = ""
            if "relative_delay_s" in result:
                extra = f"   relative delay {result['relative_delay_s'] * 1e9:+.0f} ns"
            role = "  (companion)" if result.get("role") == "companion" else ""
            print(f"     {result['estimator']:17s} L={result['n_sources']}"
                  f"  {bearings}{extra}   n={result.get('n_reports', '?')}{role}",
                  file=stream)
            # A linear array cannot separate a bearing from its mirror about
            # the array axis, so each candidate names two directions.
            if result["candidates"]:
                lead = result["candidates"][0]["bearing_deg"]
                print(f"     {'':17s}    leading candidate is {lead:+.1f} deg "
                      f"OR its mirror {180.0 - lead:+.1f} deg", file=stream)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: dispatch.py <log_prefix> [site.json] [max_reports]\n"
              "  env: SOLVE_OUT, SOUNDING_OUT, SOLVE_REPORT, TIMING_LOG, LIVE_ESTIMATORS, "
              "MIN_REPORTS_<ESTIMATOR>",
              file=sys.stderr)
        raise SystemExit(2)
    site_arg = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else None
    path, count, timing = solve(sys.argv[1], site_arg, cap)
    lag = "" if timing["lag_s"] is None else f"  lag={timing['lag_s']:.2f}s"
    print(f"[stage3] {count} buckets -> {path}"
          f"   read={timing['read_s'] * 1e3:.0f}ms"
          f" solve={timing['solve_s'] * 1e3:.0f}ms"
          f" total={timing['total_s'] * 1e3:.0f}ms{lag}")
    for ap, (soundings, unannounced) in timing["sounding"].items():
        print(f"[stage3] sounding {ap}: {soundings} soundings announced, "
              f"{unannounced} reports without a captured announcement")
    timing_path = os.environ.get("TIMING_LOG")
    if timing_path:
        with open(timing_path, "a") as handle:
            handle.write(json.dumps({"stage": 3, "buckets": count,
                                     "timing": timing}) + "\n")
    if os.environ.get("SOLVE_REPORT"):
        with open(os.environ["SOLVE_REPORT"], "w") as handle:
            report(path, stream=handle)
    else:
        report(path)
