"""Create an editable paper draft from the measured-data experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from create_research_paper import (
    add_body,
    add_equation,
    add_reference,
    add_section_heading,
    add_subsection_heading,
    add_table,
    set_columns,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
METHODS = ("rolling_median_mad", "rolling_mean_std", "fixed_residual_threshold")
METHOD_LABELS = {
    "rolling_median_mad": "Rolling median/MAD",
    "rolling_mean_std": "Rolling mean/SD",
    "fixed_residual_threshold": "Absolute residual",
}


def load_report(fraction: int) -> dict:
    path = OUTPUTS / f"real_data_metrics_{fraction}pct.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run the real-data experiment first")
    return json.loads(path.read_text(encoding="utf-8"))


def value(report: dict, method: str, metric: str, statistic: str = "mean") -> float:
    return report["method_comparison"][method]["metrics_across_attack_placements"][metric][statistic]


def format_pct(report: dict, method: str, metric: str, digits: int = 3) -> str:
    mean = value(report, method, metric) * 100
    sd = value(report, method, metric, "sample_standard_deviation") * 100
    return f"{mean:.{digits}f} ± {sd:.{digits}f}%"


def build_document() -> Path:
    mild = load_report(20)
    strong = load_report(100)
    data = mild["dataset"]
    coverages = [home["valid_net_load_fraction"] for home in data["households"]]
    home_count = data["household_count"]
    total_events = len(mild["protocol"]["attack_placement_seeds"]) * home_count * mild["protocol"]["attacks_per_household_per_seed"]
    mad_mild = mild["method_comparison"]["rolling_median_mad"]
    mad_strong = strong["method_comparison"]["rolling_median_mad"]
    mad_mild_rate = value(mild, "rolling_median_mad", "event_detection_rate") * 100
    mad_strong_rate = value(strong, "rolling_median_mad", "event_detection_rate") * 100
    clean_far = mad_mild["clean_holdout_false_alarm_rate_across_homes"]["mean"] * 100
    threshold = mad_mild["calibrated_threshold_across_homes"]["mean"]
    event_csv = OUTPUTS / "real_data_event_results_20pct.csv"
    with event_csv.open("r", encoding="utf-8", newline="") as stream:
        import csv

        events = list(csv.DictReader(stream))
    representative_method_rows = [row for row in events if row["detector"] == "rolling_median_mad"]
    median_injection = sorted(float(row["median_absolute_injection_w"]) for row in representative_method_rows)[len(representative_method_rows) // 2]

    doc = Document()
    front = doc.sections[0]
    front.page_width = Inches(8.27)
    front.page_height = Inches(11.69)
    front.top_margin = Inches(0.68)
    front.bottom_margin = Inches(0.68)
    front.left_margin = Inches(0.65)
    front.right_margin = Inches(0.65)
    front.header_distance = Inches(0.3)
    front.footer_distance = Inches(0.3)
    set_columns(front, 1)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(9)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.paragraph_format.space_after = Pt(3)
    style.paragraph_format.line_spacing = 1.0

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(7)
    title.paragraph_format.keep_with_next = True
    run = title.add_run("A Measured-Data Baseline for Load-Altering Event Detection in Residential Net Load")
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(17)

    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.paragraph_format.space_after = Pt(2)
    authors.paragraph_format.keep_with_next = True
    run = authors.add_run("Kotha Akash and Tanushri R.")
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)

    affiliation = doc.add_paragraph()
    affiliation.alignment = WD_ALIGN_PARAGRAPH.CENTER
    affiliation.paragraph_format.space_after = Pt(6)
    run = affiliation.add_run("Department of Data Science and Business Systems, School of Computing,\nSRM Institute of Science and Technology")
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.page_width = front.page_width
    body.page_height = front.page_height
    body.top_margin = front.top_margin
    body.bottom_margin = front.bottom_margin
    body.left_margin = front.left_margin
    body.right_margin = front.right_margin
    body.header_distance = front.header_distance
    body.footer_distance = front.footer_distance
    set_columns(body, 2, 360)

    abstract = doc.add_paragraph()
    abstract.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    abstract.paragraph_format.space_after = Pt(4)
    lead = abstract.add_run("Abstract—")
    lead.bold = True
    lead.italic = True
    lead.font.name = "Times New Roman"
    lead.font.size = Pt(9)
    text = (
        f"This study evaluates three simple residual detectors on measured one-minute power traces from {home_count} Irish homes in the StoreNet energy community. "
        "A past-only same-weekday median estimates expected net load; thresholds are calibrated per home on the first 60% of dates and evaluated on the remaining dates. "
        f"We inject {total_events} labeled 30-minute events at each of two magnitudes into measured consumption; these perturbations are simulated and are not observed cyberattacks. "
        f"For 20% load changes, the rolling median/MAD detector found {mad_mild_rate:.2f}% of events (mean across five placement seeds), with a {format_pct(mild, 'rolling_median_mad', 'f1_score')} point F1-score. "
        f"At 100% changes, its event rate remained {mad_strong_rate:.2f}%, while the absolute-residual baseline rose to {value(strong, 'fixed_residual_threshold', 'event_detection_rate') * 100:.2f}%. "
        f"The clean holdout false-alarm rate averaged {clean_far:.3f}% across homes. Results show that this baseline has poor sensitivity to modest household-level perturbations; they do not establish field performance."
    )
    run = abstract.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)

    terms = doc.add_paragraph()
    terms.paragraph_format.space_after = Pt(4)
    lead = terms.add_run("Index Terms—")
    lead.bold = True
    lead.italic = True
    run = terms.add_run("electricity demand, anomaly detection, load-altering attacks, residential net load, robust statistics.")
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)

    add_section_heading(doc, "I. Introduction")
    add_body(doc, "Load-altering attacks manipulate electricity consumption and can affect power-system operation. Existing work studies attack models, grid impacts, and detectors that use system and measurement signals [2]. Publicly available residential traces offer a way to test whether basic time-series detectors can distinguish controlled load changes from ordinary household variation. StoreNet provides one-minute power and energy profiles from 20 homes in an Irish energy community, together with local weather observations [1].")
    add_body(doc, "This work is a reproducible baseline evaluation rather than a new attack detector. It asks how rolling residual scores behave when positive steps, negative steps, and a gradual increase are inserted into measured household consumption. The contribution is a documented real-trace protocol, calibrated comparisons, and an explicit report of poor detection where it occurs. The study does not claim to detect attacks present in the source data.")

    add_section_heading(doc, "II. Data and Preprocessing")
    add_body(doc, f"We use all {home_count} household power CSVs and the shared weather file from the public StoreNet Figshare collection (CC0). The power series span 366 days at one-minute resolution, beginning at the first recorded timestamp, 2020-01-01 01:00. Valid net-load coverage averaged {sum(coverages) / len(coverages) * 100:.2f}% across homes, ranging from {min(coverages) * 100:.2f}% to {max(coverages) * 100:.2f}%. Missing samples are left missing; no interpolation is applied. The publisher reports rooftop PV on 10 of the 20 homes. Weather is retained for provenance but is not used as a model input.")
    add_equation(doc, "P_net(t) = C(t) + Ch(t) − Dis(t) − PV(t)", 1)
    add_body(doc, "Here C is household consumption, Ch is battery charging, Dis is battery discharging, and PV is measured photovoltaic production, all in watts. For each minute of day, the expected profile is the median net load at the same minute from the previous four same-weekday observations (7, 14, 21, and 28 days earlier). This forecast uses only historical measurements and is computed before attack injection.")
    add_equation(doc, "r(t) = P_net(t) − median{P_net(t − 7d), …, P_net(t − 28d)}", 2)

    add_section_heading(doc, "III. Detection and Evaluation")
    add_subsection_heading(doc, "A. Detector scores")
    add_body(doc, f"Three scores use the previous {mild['protocol']['detector_rolling_window_minutes']} residual minutes, requiring at least 45 valid values. The robust score divides the absolute deviation from the rolling median by the larger of 1 W and 1.4826 times the median absolute deviation. The second divides the deviation from the rolling mean by the larger of 1 W and the rolling standard deviation. The third is the absolute residual in watts. Each household and method receives its own threshold: the 99.95th percentile of its training scores, using the first 60% of dates. The threshold is held fixed on the final 40%.")
    add_equation(doc, "S_MAD(t) = |r(t) − median(r_60)| / max(1 W, 1.4826 MAD(r_60))", 3)
    add_equation(doc, "S_SD(t) = |r(t) − mean(r_60)| / max(1 W, SD(r_60));  S_abs(t) = |r(t)|", 4)

    add_subsection_heading(doc, "B. Injected events and metrics")
    add_body(doc, f"For each of five placement seeds (2026–2030) and each home, we select non-overlapping 30-minute daytime windows in the held-out period. Three event profiles are applied to measured consumption: a positive step, a negative step, and a linear increase ramp. We evaluate both a 20% and a 100% change relative to the observed consumption sample. This yields {total_events} events per magnitude across the 20 homes and five placements. The attack labels are produced by the injection script; the real dataset contains no attack labels. Scores are recomputed through the following 60 minutes to capture detector recovery, while event delay is counted only during the injected window.")
    add_body(doc, "Point precision, recall, F1, and false-alarm rate are calculated per placement seed after pooling scored samples across homes. Event detection is the fraction of injected events with at least one above-threshold sample during the event. Reported mean ± SD values summarize five attack-placement seeds. The per-home clean holdout false-alarm rate is also reported separately. The placement seeds characterize this fixed dataset and are not independent samples of households or years.")

    add_section_heading(doc, "IV. Results")
    add_body(doc, f"At 20% change, the median absolute injected change was {median_injection:.1f} W across event windows. The rolling median/MAD detector's mean threshold was {threshold:.1f} W. It detected {mad_mild['event_type_summary']['sudden_load_increase']['detected']} of 100 positive steps, {mad_mild['event_type_summary']['sudden_load_decrease']['detected']} of 100 negative steps, and {mad_mild['event_type_summary']['gradual_load_increase']['detected']} of 100 ramps. Across homes, its clean holdout false-alarm rate averaged {clean_far:.3f}%, close to the 0.05% calibration target, but this low false-alarm setting coincided with very low event sensitivity.")
    add_table(doc, "I", "20% Injected Change: Point and Event Metrics (Mean ± SD)", ["Detector", "Precision", "Recall", "F1", "FAR", "Events"], [
        [METHOD_LABELS[m], format_pct(mild, m, "precision"), format_pct(mild, m, "recall"), format_pct(mild, m, "f1_score"), format_pct(mild, m, "false_alarm_rate", 4), format_pct(mild, m, "event_detection_rate", 2)]
        for m in METHODS
    ], [0.82, 0.53, 0.48, 0.46, 0.55, 0.50])

    add_body(doc, f"Increasing the controlled change to 100% provides a magnitude sensitivity check. The rolling median/MAD event detection rate changed from {mad_mild_rate:.2f}% to {mad_strong_rate:.2f}%; its F1-score changed from {value(mild, 'rolling_median_mad', 'f1_score') * 100:.3f}% to {value(strong, 'rolling_median_mad', 'f1_score') * 100:.3f}%. The absolute-residual baseline improved from {value(mild, 'fixed_residual_threshold', 'event_detection_rate') * 100:.2f}% to {value(strong, 'fixed_residual_threshold', 'event_detection_rate') * 100:.2f}% event detection, but still missed most injections. Table II compares all methods at both magnitudes. These results apply only to selected household windows and simulated perturbations.")
    add_table(doc, "II", "Magnitude Sensitivity", ["Detector", "F1 at 20%", "F1 at 100%", "Events at 20%", "Events at 100%"], [
        [METHOD_LABELS[m], format_pct(mild, m, "f1_score", 3), format_pct(strong, m, "f1_score", 3), format_pct(mild, m, "event_detection_rate", 2), format_pct(strong, m, "event_detection_rate", 2)]
        for m in METHODS
    ], [0.84, 0.62, 0.66, 0.70, 0.72])

    figure_path = OUTPUTS / "real_data_figure_20pct.png"
    if figure_path.exists():
        figure = doc.add_paragraph()
        figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
        figure.paragraph_format.keep_with_next = True
        figure.add_run().add_picture(str(figure_path), width=Inches(3.2))
        caption = doc.add_paragraph()
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.space_after = Pt(3)
        run = caption.add_run("Fig. 1. Representative measured net load with a 20% simulated consumption step; shaded area marks the injection.")
        run.font.name = "Times New Roman"
        run.font.size = Pt(8)

    add_section_heading(doc, "V. Discussion and Limitations")
    add_body(doc, "The evaluation shows that a simple household net-load residual is noisy relative to the tested 20% changes. Per-home calibration controls ordinary false alarms, but the resulting thresholds leave most injected events undetected. Larger perturbations are more visible, yet this does not establish a detector suitable for grid protection. The three methods are deliberately simple references, not a comprehensive benchmark against state observers, frequency-based methods, or modern sequence models.")
    add_body(doc, "The study covers one energy community, one year, and 20 homes; data gaps vary by household. Simulated changes are inserted into measured consumption and do not model compromised devices, feedback, communications, feeder power flow, or dynamic grid response. Household-level findings do not directly transfer to an aggregated network. No actual cyberattack was observed or labeled. Future work should evaluate additional public datasets, larger or coordinated household groups, alternate detector features and operating points, and a benchmark distribution-network simulator.")

    add_section_heading(doc, "VI. Conclusion")
    add_body(doc, f"We provide a reproducible real-trace baseline using StoreNet power measurements and controlled simulated load changes. At the 20% magnitude, the rolling median/MAD method detected {mad_mild_rate:.2f}% of events across the five placement seeds; the larger-magnitude sensitivity run is reported separately. The results expose a sensitivity limitation in this baseline and should be treated as an initial empirical study, not evidence of real-world attack detection or grid resilience.")

    add_section_heading(doc, "References")
    add_reference(doc, "[1] R. Trivedi, M. Bahloul, A. Saif, S. Patra, and S. Khadem, “Comprehensive Dataset on Electrical Load Profiles for Energy Community in Ireland,” Scientific Data, vol. 11, Art. no. 621, 2024, doi: 10.1038/s41597-024-03454-2. Dataset collection: doi: 10.6084/m9.figshare.c.6829134.v1.")
    add_reference(doc, "[2] S. Maleki, S. Pan, S. Lakshminarayana, and C. Konstantinou, “Survey of Load-Altering Attacks Against Power Grids: Attack Impact, Detection, and Mitigation,” IEEE Open Access Journal of Power and Energy, vol. 12, pp. 220–234, 2025, doi: 10.1109/OAJPE.2025.3562052.")

    doc.core_properties.title = "A Measured-Data Baseline for Load-Altering Event Detection in Residential Net Load"
    doc.core_properties.author = "Kotha Akash; Tanushri R."
    doc.core_properties.subject = "Research-paper draft based on measured StoreNet traces and simulated attack injections"
    path = ROOT / "research_paper.docx"
    doc.save(path)
    return path


if __name__ == "__main__":
    print(build_document())
