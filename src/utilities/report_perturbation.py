# -*- coding: utf-8 -*-
"""
Controlled LLM-report hallucination perturbation pipeline.

Pure functions, no GPU / no project imports beyond numpy + stdlib. Unit-testable.

Report JSON schema (both INBreast & VinDr-Mammo):
    Report_Section_1_Background.breast_composition
    Report_Section_2_Main_Findings[]:
        finding_type, localization.{laterality,quadrant,depth},
        mass_descriptors.{shape,margin,density},
        calcification_descriptors.{morphology,distribution}
    Report_Section_3_Associated_Features.axillary_lymph_nodes
    Report_Section_4_Conclusion.final_birads_category
"""
import copy
import json
import numpy as np


# ============================================================
# Field-level replacement maps (medical-semantic, not noise)
# ============================================================
PERTURBATION_MAPS = {
    # 1. finding_type replacement
    "finding_type": {
        "Mass": "Calcification",
        "Calcification": "Mass",
        "Architectural_Distortion": "Focal_Asymmetry",
        "Focal_Asymmetry": "Architectural_Distortion",
        "Global_Asymmetry": "Architectural_Distortion",
        "Developing_Asymmetry": "Focal_Asymmetry",
        "None": "Mass",
    },
    # 2. location flipping
    "laterality": {
        "Left": "Right",
        "Right": "Left",
    },
    "quadrant": {
        "UOQ": "LIQ",
        "LIQ": "UOQ",
        "UIQ": "LOQ",
        "LOQ": "UIQ",
        "Central": "Subareolar",
        "Subareolar": "Central",
    },
    # 3. morphology / margin modification
    "shape": {
        "Oval": "Irregular",
        "Round": "Irregular",
        "Irregular": "Oval",
    },
    "margin": {
        "Circumscribed": "Spiculated",
        "Obscured": "Spiculated",
        "Spiculated": "Circumscribed",
    },
    # 4. calcification morphology modification
    "morphology": {
        "Coarse": "Pleomorphic",
        "Punctate": "Fine_pleomorphic",
        "Amorphous": "Pleomorphic",
        "Round_calcification": "Fine_pleomorphic",
    },
    # 5. density / BI-RADS-related corruption
    "breast_composition": {
        "a_Fatty": "c_Heterogeneously_dense",
        "b_Scattered": "d_Extremely_dense",
        "c_Heterogeneously_dense": "a_Fatty",
        "d_Extremely_dense": "b_Scattered",
    },
    "final_birads_category": {
        "2": "4A",
        "3": "5",
        "4A": "2",
        "4B": "3",
        "4C": "2",
        "5": "3",
    },
    "axillary_lymph_nodes": {
        "Normal": "Suspicious",
        "Suspicious": "Normal",
        "Enlarged_Left": "Normal",
        "Enlarged_Right": "Normal",
        "Enlarged_Bilateral": "Normal",
    },
}

# Map each field to its spec perturbation-type label
FIELD_TO_PTYPE = {
    "finding_type": "finding_type_replacement",
    "laterality": "location_flipping",
    "quadrant": "location_flipping",
    "shape": "morphology_margin_modification",
    "margin": "morphology_margin_modification",
    "morphology": "calcification_morphology_modification",
    "breast_composition": "density_birads_corruption",
    "final_birads_category": "density_birads_corruption",
    "axillary_lymph_nodes": "density_birads_corruption",
}


# ============================================================
# Correct JSON -> natural-language serializer (reads Report_Section_*)
# ============================================================
def json_to_text(json_obj: dict) -> str:
    """Serialize a Report_Section_* JSON report into natural-language text.

    This is the corrected builder (the dataloader's _get_text_for_view reads a
    stale schema that does not match the actual JSON files). Used for BOTH clean
    and corrupted reports so the only difference is the perturbation.
    """
    if not json_obj or not isinstance(json_obj, dict):
        return "Mammogram report. Findings: No specific abnormalities."

    parts = []

    bg = json_obj.get("Report_Section_1_Background", {})
    comp = bg.get("breast_composition", "") if isinstance(bg, dict) else ""
    if comp and comp != "N/A":
        parts.append(f"Composition: {comp}.")

    findings = json_obj.get("Report_Section_2_Main_Findings", [])
    if isinstance(findings, list) and findings:
        descs = []
        for fd in findings:
            if not isinstance(fd, dict):
                continue
            ftype = fd.get("finding_type", "Lesion")
            if ftype in ("None", "N/A", ""):
                descs.append("No suspicious finding")
                continue
            loc = fd.get("localization", {}) if isinstance(fd.get("localization"), dict) else {}
            lat = loc.get("laterality", "")
            quad = loc.get("quadrant", "")
            loc_str = " ".join(x for x in [lat, quad] if x and x != "N/A")

            md = fd.get("mass_descriptors", {}) if isinstance(fd.get("mass_descriptors"), dict) else {}
            shape = md.get("shape", "")
            margin = md.get("margin", "")
            mass_attrs = " ".join(x for x in [shape, margin] if x and x != "N/A")

            cd = fd.get("calcification_descriptors", {}) if isinstance(fd.get("calcification_descriptors"), dict) else {}
            morph = cd.get("morphology", "")
            dist = cd.get("distribution", "")
            calc_attrs = " ".join(x for x in [morph, dist] if x and x != "N/A")

            desc = ftype
            if loc_str:
                desc += f" at {loc_str}"
            if mass_attrs:
                desc += f", {mass_attrs}"
            if calc_attrs:
                desc += f", {calc_attrs}"
            descs.append(desc)
        parts.append(f"Findings: {'; '.join(descs)}.")
    else:
        parts.append("Findings: No specific abnormalities.")

    assoc = json_obj.get("Report_Section_3_Associated_Features", {})
    if isinstance(assoc, dict):
        nodes = assoc.get("axillary_lymph_nodes", "")
        if nodes and nodes != "N/A":
            parts.append(f"Axillary nodes: {nodes}.")

    concl = json_obj.get("Report_Section_4_Conclusion", {})
    if isinstance(concl, dict):
        birads = concl.get("final_birads_category", "")
        if birads and birads != "N/A":
            parts.append(f"BI-RADS: {birads}.")

    return " ".join(parts) if parts else "Mammogram report. Findings: No specific abnormalities."


# ============================================================
# Collect all perturbable field locations in a report
# ============================================================
def _collect_perturbable_fields(json_obj: dict) -> list:
    """Return list of perturbable field locations.

    Each entry: {"path": [section, idx, ...], "field": "finding_type",
                 "value": "Mass", "container": <ref to mutable dict>}
    Only fields whose current value has a mapping in PERTURBATION_MAPS are included.
    """
    candidates = []

    # breast_composition
    bg = json_obj.get("Report_Section_1_Background")
    if isinstance(bg, dict):
        v = bg.get("breast_composition")
        if v in PERTURBATION_MAPS["breast_composition"]:
            candidates.append({"field": "breast_composition", "value": v, "container": bg, "key": "breast_composition"})

    # findings
    findings = json_obj.get("Report_Section_2_Main_Findings")
    if isinstance(findings, list):
        for idx, fd in enumerate(findings):
            if not isinstance(fd, dict):
                continue
            ft = fd.get("finding_type")
            if ft in PERTURBATION_MAPS["finding_type"]:
                candidates.append({"field": "finding_type", "value": ft, "container": fd, "key": "finding_type"})
            loc = fd.get("localization")
            if isinstance(loc, dict):
                for lf in ("laterality", "quadrant"):
                    lv = loc.get(lf)
                    if lv in PERTURBATION_MAPS[lf]:
                        candidates.append({"field": lf, "value": lv, "container": loc, "key": lf})
            md = fd.get("mass_descriptors")
            if isinstance(md, dict):
                for mf in ("shape", "margin"):
                    mv = md.get(mf)
                    if mv in PERTURBATION_MAPS[mf]:
                        candidates.append({"field": mf, "value": mv, "container": md, "key": mf})
            cd = fd.get("calcification_descriptors")
            if isinstance(cd, dict):
                cv = cd.get("morphology")
                if cv in PERTURBATION_MAPS["morphology"]:
                    candidates.append({"field": "morphology", "value": cv, "container": cd, "key": "morphology"})

    # axillary lymph nodes
    assoc = json_obj.get("Report_Section_3_Associated_Features")
    if isinstance(assoc, dict):
        nv = assoc.get("axillary_lymph_nodes")
        if nv in PERTURBATION_MAPS["axillary_lymph_nodes"]:
            candidates.append({"field": "axillary_lymph_nodes", "value": nv, "container": assoc, "key": "axillary_lymph_nodes"})

    # BI-RADS
    concl = json_obj.get("Report_Section_4_Conclusion")
    if isinstance(concl, dict):
        bv = concl.get("final_birads_category")
        # normalize to string for mapping lookup
        bv_s = str(bv) if bv is not None else ""
        if bv_s in PERTURBATION_MAPS["final_birads_category"]:
            candidates.append({"field": "final_birads_category", "value": bv_s, "container": concl, "key": "final_birads_category"})

    return candidates


# ============================================================
# Perturb a single report
# ============================================================
def perturb_report(json_obj: dict, rng: np.random.Generator, n_changes: int = 1):
    """Inject 1-2 medical-semantic errors into one report.

    Returns (corrupted_json_deepcopy, change_log).
    change_log entries: {field, perturbation_type, original_value, new_value}
    If no perturbable field found, change_log is empty (changed=False upstream).
    """
    corrupted = copy.deepcopy(json_obj)
    candidates = _collect_perturbable_fields(corrupted)
    changes = []

    if not candidates:
        return corrupted, changes

    n = min(n_changes, len(candidates))
    # pick n distinct fields without replacement
    chosen_indices = rng.choice(len(candidates), size=n, replace=False)

    for ci in chosen_indices:
        cand = candidates[ci]
        field = cand["field"]
        old_val = cand["value"]
        new_val = PERTURBATION_MAPS[field][old_val]
        # apply mutation in-place on the deep-copied container
        cand["container"][cand["key"]] = new_val
        changes.append({
            "field": field,
            "perturbation_type": FIELD_TO_PTYPE.get(field, "unknown"),
            "original_value": old_val,
            "new_value": new_val,
        })

    return corrupted, changes


# ============================================================
# Case-level corruption of a set of reports
# ============================================================
def corrupt_reports(reports: dict, case_ids: list, corruption_ratio: float,
                    seed: int, max_changes: int = 2):
    """Corrupt a fraction of cases deterministically.

    Args:
        reports:    {case_id: json_obj} clean reports
        case_ids:   ordered list of case ids in the test set
        corruption_ratio: fraction of cases to corrupt (0..1)
        seed:       random seed for reproducibility
        max_changes: upper bound on number of field changes per case (1..max_changes)

    Returns:
        corrupted_reports: {case_id: json_obj} (only corrupted cases; clean cases
                           are NOT included — caller should merge with clean set)
        full_log: list of per-case log dicts
    """
    if not 0.0 <= corruption_ratio <= 1.0:
        raise ValueError("corruption_ratio must be within [0, 1]")
    if max_changes < 1:
        raise ValueError("max_changes must be positive")

    normalized_reports = {str(case_id): report for case_id, report in reports.items()}
    normalized_case_ids = [str(case_id) for case_id in case_ids]
    rng = np.random.default_rng(seed)
    n_total = len(normalized_case_ids)
    n_corrupt = int(round(corruption_ratio * n_total))

    # Select from reports that actually contain a supported perturbation.  The
    # previous implementation sampled all cases first, so an unperturbable JSON
    # silently made the realized corruption ratio lower than the requested one.
    eligible_ids = [
        case_id for case_id in normalized_case_ids
        if case_id in normalized_reports
        and _collect_perturbable_fields(normalized_reports[case_id])
    ]
    rng.shuffle(eligible_ids)
    target_ids = eligible_ids[:n_corrupt]

    corrupted_reports = {}
    full_log = []

    for cid in target_ids:
        clean_json = normalized_reports[cid]
        n_changes = int(rng.integers(1, max_changes + 1))  # 1..max_changes
        corr_json, changes = perturb_report(clean_json, rng, n_changes=n_changes)

        if changes:
            corrupted_reports[cid] = corr_json
            full_log.append({
                "case_id": cid,
                "changed": True,
                "num_perturbations": len(changes),
                "changed_fields": [c["field"] for c in changes],
                "perturbation_details": changes,
                "original_report": clean_json,
                "corrupted_report": corr_json,
            })
        else:
            # no perturbable field; record as unsuccessful
            full_log.append({
                "case_id": cid,
                "changed": False,
                "num_perturbations": 0,
                "changed_fields": [],
                "perturbation_details": [],
                "original_report": clean_json,
                "corrupted_report": clean_json,
            })

    return corrupted_reports, full_log


def build_text_override(reports: dict) -> dict:
    """Convert {case_id: json_obj} into {case_id: text} via json_to_text."""
    return {str(cid): json_to_text(rj) for cid, rj in reports.items()}


def load_json_report(path: str) -> dict:
    """Load a report JSON file safely."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}
