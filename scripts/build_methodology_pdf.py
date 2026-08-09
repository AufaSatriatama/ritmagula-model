"""Build the visually audited RitmaGula AI v2.1 methodology PDF."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "RitmaGula_Metodologi_AI_v2.pdf"
COMPATIBILITY_OUTPUT = ROOT / "docs" / "RitmaGula_Metodologi_AI_v2.pdf"

NAVY = colors.HexColor("#123047")
TEAL = colors.HexColor("#0C7C86")
GREEN = colors.HexColor("#238B6B")
RED = colors.HexColor("#B23A3A")
AMBER = colors.HexColor("#D18425")
INK = colors.HexColor("#26343E")
MUTED = colors.HexColor("#60717D")
PALE = colors.HexColor("#EDF5F6")
PALE_GREEN = colors.HexColor("#E9F5EF")
PALE_RED = colors.HexColor("#FCEEEE")
PALE_AMBER = colors.HexColor("#FFF4E5")
LINE = colors.HexColor("#D7E2E6")


def read_json(relative: str, *, optional: bool = False) -> dict | None:
    path = ROOT / relative
    if optional and not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def register_fonts() -> tuple[str, str]:
    regular = Path("C:/Windows/Fonts/arial.ttf")
    bold = Path("C:/Windows/Fonts/arialbd.ttf")
    if regular.is_file() and bold.is_file():
        pdfmetrics.registerFont(TTFont("RitmaArial", str(regular)))
        pdfmetrics.registerFont(TTFont("RitmaArialBold", str(bold)))
        return "RitmaArial", "RitmaArialBold"
    return "Helvetica", "Helvetica-Bold"


FONT, BOLD = register_fonts()
BASE = getSampleStyleSheet()
STYLES = {
    "cover_kicker": ParagraphStyle(
        "cover_kicker", fontName=BOLD, fontSize=9, leading=12,
        textColor=colors.HexColor("#A6E3E5"), spaceAfter=18,
    ),
    "cover_title": ParagraphStyle(
        "cover_title", fontName=BOLD, fontSize=29, leading=34,
        textColor=colors.white, spaceAfter=14,
    ),
    "cover_subtitle": ParagraphStyle(
        "cover_subtitle", fontName=FONT, fontSize=12, leading=18,
        textColor=colors.HexColor("#D7EEF0"), spaceAfter=20,
    ),
    "cover_meta": ParagraphStyle(
        "cover_meta", fontName=FONT, fontSize=9, leading=14,
        textColor=colors.HexColor("#D7EEF0"),
    ),
    "h1": ParagraphStyle(
        "h1", parent=BASE["Heading1"], fontName=BOLD, fontSize=18,
        leading=22, textColor=NAVY, spaceAfter=9, keepWithNext=True,
    ),
    "h2": ParagraphStyle(
        "h2", parent=BASE["Heading2"], fontName=BOLD, fontSize=12,
        leading=15, textColor=TEAL, spaceBefore=6, spaceAfter=4,
        keepWithNext=True,
    ),
    "body": ParagraphStyle(
        "body", parent=BASE["BodyText"], fontName=FONT, fontSize=9.2,
        leading=13.3, textColor=INK, spaceAfter=6,
    ),
    "bullet": ParagraphStyle(
        "bullet", parent=BASE["BodyText"], fontName=FONT, fontSize=9,
        leading=13, textColor=INK, leftIndent=13, firstLineIndent=-8,
        spaceAfter=4,
    ),
    "small": ParagraphStyle(
        "small", parent=BASE["BodyText"], fontName=FONT, fontSize=7.6,
        leading=10.2, textColor=MUTED,
    ),
    "table": ParagraphStyle(
        "table", parent=BASE["BodyText"], fontName=FONT, fontSize=7.5,
        leading=9.5, textColor=INK,
    ),
    "table_head": ParagraphStyle(
        "table_head", parent=BASE["BodyText"], fontName=BOLD, fontSize=7.5,
        leading=9.3, textColor=colors.white,
    ),
    "metric": ParagraphStyle(
        "metric", fontName=BOLD, fontSize=16, leading=18,
        alignment=TA_CENTER, textColor=NAVY,
    ),
    "metric_label": ParagraphStyle(
        "metric_label", fontName=FONT, fontSize=7.2, leading=9,
        alignment=TA_CENTER, textColor=MUTED,
    ),
}


def para(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[style])


def bullet(text: str) -> Paragraph:
    return Paragraph("- " + text, STYLES["bullet"])


def status(passed: bool | None) -> str:
    if passed is None:
        return "TERKUNCI"
    return "LULUS" if passed else "GAGAL"


def metric_table(rows: list[list[object]], widths: list[float], *, header: bool = True) -> Table:
    converted: list[list[object]] = []
    for row_index, row in enumerate(rows):
        style = "table_head" if header and row_index == 0 else "table"
        converted.append([
            value if isinstance(value, Flowable) else para(str(value), style)
            for value in row
        ])
    item = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for row_index in range(1 if header else 0, len(rows)):
        commands.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.white if row_index % 2 else PALE))
    item.setStyle(TableStyle(commands))
    return item


def callout(title: str, body: str, *, level: str = "info") -> Table:
    palette = {
        "good": (PALE_GREEN, GREEN),
        "bad": (PALE_RED, RED),
        "warn": (PALE_AMBER, AMBER),
        "info": (PALE, TEAL),
    }
    fill, accent = palette[level]
    item = Table([[para(f"<b>{title}</b><br/>{body}")]], colWidths=[170 * mm])
    item.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), fill),
        ("BOX", (0, 0), (-1, -1), 0.6, accent),
        ("LINEBEFORE", (0, 0), (0, -1), 4, accent),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return item


class Pipeline(Flowable):
    def __init__(self, width: float = 170 * mm, height: float = 50 * mm):
        super().__init__()
        self.width, self.height = width, height

    def draw(self) -> None:
        canvas = self.canv
        nodes = [
            (2, 34, 27, 16, "Foto", "in-memory"),
            (35, 34, 29, 16, "Quality", "reject/flag"),
            (70, 34, 29, 16, "Food CV", "mask + top-3"),
            (105, 34, 29, 16, "Konfirmasi", "label + porsi"),
            (140, 34, 27, 16, "TKPI", "range nutrisi"),
            (105, 4, 29, 16, "2 x 7 hari", "quality"),
            (70, 4, 29, 16, "Risk AI", "3 kelas"),
            (35, 4, 29, 16, "Conformal", "set/abstain"),
            (2, 4, 27, 16, "Respons", "rujuk"),
        ]
        sx = self.width / (170 * mm)
        sy = self.height / (56 * mm)
        canvas.saveState()
        canvas.scale(sx, sy)
        for x, y, width, height, title, sub in nodes:
            canvas.setFillColor(PALE_GREEN if title in {"Quality", "Konfirmasi", "Conformal"} else PALE)
            canvas.setStrokeColor(TEAL)
            canvas.roundRect(x * mm, y * mm, width * mm, height * mm, 2.5 * mm, fill=1, stroke=1)
            canvas.setFont(BOLD, 7.4)
            canvas.setFillColor(NAVY)
            canvas.drawCentredString((x + width / 2) * mm, (y + 9.5) * mm, title)
            canvas.setFont(FONT, 6.2)
            canvas.setFillColor(MUTED)
            canvas.drawCentredString((x + width / 2) * mm, (y + 4.5) * mm, sub)
        canvas.setStrokeColor(TEAL)
        canvas.setFillColor(TEAL)
        for x1, y1, x2, y2 in [
            (29, 42, 35, 42), (64, 42, 70, 42), (99, 42, 105, 42), (134, 42, 140, 42),
            (153, 34, 120, 20), (105, 12, 99, 12), (70, 12, 64, 12), (35, 12, 29, 12),
        ]:
            canvas.line(x1 * mm, y1 * mm, x2 * mm, y2 * mm)
            canvas.circle(x2 * mm, y2 * mm, 0.8 * mm, fill=1, stroke=0)
        canvas.restoreState()


def cover(canvas, _doc) -> None:
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, 0, 13 * mm, A4[1], fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#184B62"))
    canvas.circle(182 * mm, 263 * mm, 43 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#17616D"))
    canvas.circle(183 * mm, 25 * mm, 54 * mm, fill=1, stroke=0)
    canvas.restoreState()


def later(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(20 * mm, 282 * mm, 190 * mm, 282 * mm)
    canvas.setFont(BOLD, 7.5)
    canvas.setFillColor(TEAL)
    canvas.drawString(20 * mm, 286 * mm, "RITMAGULA MULTIMODAL AI v2.1")
    canvas.setFont(FONT, 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(190 * mm, 286 * mm, "Metodologi - research-only")
    canvas.line(20 * mm, 14 * mm, 190 * mm, 14 * mm)
    canvas.drawString(20 * mm, 9 * mm, "clinical_use_allowed=false")
    canvas.drawRightString(190 * mm, 9 * mm, f"Halaman {doc.page}")
    canvas.restoreState()


def figure(relative: str, width: float = 80 * mm) -> Image | None:
    path = ROOT / relative
    if not path.is_file():
        return None
    return Image(str(path), width=width, height=width * 0.64)


def build_story() -> list[Flowable]:
    risk = read_json("reports/risk_metrics.json")
    risk_deploy = read_json("reports/risk_deployment.json")
    recognition = read_json("reports/food_recognition_metrics.json")
    external_food = read_json("reports/food_recognition_external_audit.json")
    intfk_qa = read_json("reports/intfk_data_qa.json")
    nutrition = read_json("reports/food_nutrition_metrics.json")
    nutrition_iter = read_json("reports/nutrition_iteration_summary.json")
    segmentation = read_json("reports/food_segmentation_metrics.json", optional=True)
    food_mvp = read_json("reports/food_mvp_deployment.json")
    tests = read_json("reports/test_summary.json", optional=True)
    food_manifest = read_json("artifacts/food/manifest.json")
    risk_manifest = read_json("artifacts/risk_v2/manifest.json")
    assert all(item is not None for item in [risk, risk_deploy, recognition, external_food, intfk_qa, nutrition, nutrition_iter, food_mvp, food_manifest, risk_manifest])

    external = risk["temporal_external_test"]
    rg = risk["release_gates"]
    rm = risk_manifest
    ri = recognition["metrics"]
    rig = recognition["gates"]
    ef = external_food["known_coarse"]
    nu = nutrition_iter["selected_experimental_candidate"]["calibration"]
    nu_cal = nu.get("per_target", nu)["calories"] if "per_target" in nu else {
        "mae": nu["mae"][0], "mape": nu["mape"][0], "bias": nu["bias"][0]
    }
    seg_cal = None
    seg_test = None
    seg_gates: dict[str, bool] = {}
    if segmentation:
        seg_cal = segmentation["candidate_calibration_metrics"][segmentation["selected"]]
        seg_test = segmentation.get("test_metrics")
        seg_gates = segmentation["release_gates"]

    story: list[Flowable] = [
        Spacer(1, 37 * mm),
        para("TECHNICAL METHODOLOGY - RELEASE 2.1.0", "cover_kicker"),
        para("RitmaGula<br/>Multimodal AI v2", "cover_title"),
        para(
            "Computer vision makanan, estimasi nutrisi berketidakpastian, dan skrining risiko disglikemia dengan failure mode yang dapat diaudit.",
            "cover_subtitle",
        ),
        Spacer(1, 16 * mm),
        para(
            f"<b>Status:</b> research-only; noncommercial untuk artifact NC<br/>"
            f"<b>Tanggal:</b> {date.today().strftime('%d %B %Y')}<br/>"
            "<b>Keselamatan:</b> clinical_use_allowed=false<br/>"
            "<b>Acuan:</b> Concept Paper RitmaGula, Datathon 2026",
            "cover_meta",
        ),
        Spacer(1, 28 * mm),
        para(
            "Bukan alat diagnosis. Output hanya mendukung prioritisasi tes HbA1c/FPG dan tidak menggantikan tenaga kesehatan.",
            "cover_meta",
        ),
        PageBreak(),
        para("1. Ringkasan eksekutif", "h1"),
        para(
            "RitmaGula v2 mengganti demonstrasi sintetis dengan pipeline data nyata. Komponen risk yang lolos gate aktif, sedangkan model food yang gagal gate akurasi dipakai hanya sebagai kandidat dalam mode assist. Nutrisi tidak ditebak langsung dari foto: pengguna mengonfirmasi label, porsi, dan bahan tambahan sebelum estimasi TKPI/analog dibuat.",
        ),
        Pipeline(),
        Spacer(1, 2 * mm),
        metric_table([
            [
                para(f"{external['auroc_dysglycemia']:.3f}".replace(".", ","), "metric"),
                para(f"{external['ece_multiclass']:.3f}".replace(".", ","), "metric"),
                para(f"{external['conformal_coverage']:.3f}".replace(".", ","), "metric"),
                para(f"{risk_deploy['latency_ms']['p95']:.2f} ms".replace(".", ","), "metric"),
            ],
            [para("risk AUROC", "metric_label"), para("risk ECE", "metric_label"), para("conformal coverage", "metric_label"), para("risk p95 CPU", "metric_label")],
        ], [42.5 * mm] * 4, header=False),
        Spacer(1, 2 * mm),
        metric_table([
            ["Kekurangan", "Tindakan", "Keputusan release", "Penting?"],
            ["Segmentasi", "Full UEC; native-logit; frozen gate", "gagal mIoU; test terkunci", "Ya - food crop"],
            ["Recognition", "In-TFK 34 kelas; burst/external audit", "tidak dipromosikan", "Ya - kamera nyata"],
            ["Nutrisi", "6 kandidat natural; calibration locked", "tidak dipromosikan", "Ya - jurnal risk"],
            ["Risk", "energy loader fixed; 2-stage logistic ONNX", "dipromosikan untuk riset", "Ya - output utama"],
        ], [35 * mm, 60 * mm, 39 * mm, 36 * mm]),
        Spacer(1, 1 * mm),
        callout(
            "Kesimpulan release",
            "Risk API promoted. Food API deployable sebagai alat bantu terkonfirmasi, tetapi recognition/nutrisi foto-only belum promoted. Ini bukan validasi klinis Indonesia.",
            level="warn",
        ),
        PageBreak(),
        para("2. Scope klinis dan safe failure", "h1"),
        para(
            "Populasi model risiko adalah usia 20-60 tahun, tidak hamil, dan belum memiliki diagnosis atau pengobatan diabetes. Kelas diabetes-range adalah label HbA1c, bukan diagnosis pengguna.",
        ),
        metric_table([
            ["Kelas", "HbA1c", "Tindakan aplikasi"],
            ["Normal", "<5,7%", "Tidak menyingkirkan gejala atau skrining rutin"],
            ["Prediabetes", "5,7-6,4%", "Tawarkan tindak lanjut sesuai konteks"],
            ["Diabetes-range", ">=6,5%", "Anjurkan tes/penilaian klinis; bukan diagnosis"],
        ], [35 * mm, 35 * mm, 100 * mm]),
        para("Abstention policy", "h2"),
        bullet("Foto korup, MIME palsu, decompression bomb, ukuran >10 MB, atau kualitas buruk ditolak sebelum inference."),
        bullet("Unknown food dan prediction set yang lebar ditampilkan sebagai ketidakpastian, bukan dipaksa menjadi satu label."),
        bullet("Nutrisi hanya masuk jurnal risk setelah confirmed_by_user=true dan source_version tersedia."),
        bullet("Tanpa window tujuh hari yang valid, risk API mengembalikan abstention."),
        callout(
            "Batas klinis",
            "Tidak untuk diabetes tipe 1/gestasional, diagnosis, dosis insulin, keputusan obat, atau pengganti HbA1c/FPG.",
        ),
        PageBreak(),
        para("3. Data nyata dan provenance", "h1"),
        metric_table([
            ["Dataset", "Peran", "Skala", "Lisensi / leakage control"],
            ["UECFoodPixComplete", "segmentasi", "10.000; 103 label", "riset nonkomersial; pHash; official test locked sampai freeze"],
            ["In-TFK professional", "recognition Indonesia", "1.643; 34 kelas", "CC BY-SA 4.0 transport; capture-burst audit"],
            ["Indonesian Food Image", "external recognition audit", "700 known + 300 unknown", "CC BY 4.0; no cross-dataset pHash duplicate"],
            ["CGMacros", "nutrition/end-to-end", "45 peserta; 10 hari", "CC BY-NC-SA; split peserta 27/9/9"],
            ["TKPI 2020", "referensi nutrisi setelah confirm", "34 mapping exact/analog", "publikasi Kemenkes; provenance SHA-256"],
            ["NHANES G/H", "risk", "2.808 / 2.940", "public domain AS; cycle waktu terpisah"],
        ], [39 * mm, 40 * mm, 37 * mm, 54 * mm]),
        Spacer(1, 2 * mm),
        para(
            "Downloader/loader mencatat URL, DOI, versi, lisensi, waktu akses, bytes, sample count, dan SHA-256. Safe extractor menolak path traversal/link. Semua loader training menolak synthetic=true. Raw data tidak masuk Git.",
        ),
        callout(
            "In-TFK independence audit",
            f"Professional archive memiliki {intfk_qa['labeled_images']} foto. Sebanyak {intfk_qa['capture_burst_proxy_groups_crossing_reconstructed_splits']} dari {intfk_qa['capture_burst_proxy_groups']} proxy rangkaian multi-angle melintasi split dan memengaruhi {intfk_qa['capture_burst_proxy_samples_crossing_reconstructed_splits']} foto. Subset smartphone publikasi tidak ada pada transport publik; skor internal tidak boleh dipakai untuk promosi.",
            level="warn",
        ),
        para("Keterbatasan provenance", "h2"),
        bullet("CGMacros tidak memiliki measured food mass per foto; cabang massa tidak dapat divalidasi lokal."),
        bullet("NHANES bukan populasi Indonesia dan hanya memiliki satu periode aktivitas tujuh hari."),
        bullet("Cycle H pernah dibuka kandidat risk sebelumnya; reuse dicatat dan memerlukan external cohort baru."),
        PageBreak(),
        para("4. Implementasi model food", "h1"),
        para("4.1 Segmentasi", "h2"),
        bullet("SegFormer-B0 dengan 103 logits, ImageNet/ADE initialization, inverse-sqrt class weights, background cap 0,25, CE + soft-Dice, dan augmentasi non-generatif."),
        bullet("Loss dihitung pada native logits agar CPU training feasible; mask full-resolution tetap dipakai saat calibration/test metric."),
        bullet("Export ONNX mempertahankan logits NCHW; runtime menghasilkan foreground RLE dan bounding box."),
        para("4.2 Recognition dan unknown", "h2"),
        bullet("EfficientNetV2-S 34 kelas, top-3, temperature scaling, confidence/entropy unknown threshold, dan ONNX parity 7,63e-6."),
        bullet("Development/calibration/test 1.147/259/237 mengikuti pHash index, tetapi capture burst audit menonaktifkan promotion walau angka internal tinggi."),
        bullet("External audit memakai label coarse yang overlap; tidak dianggap pengganti benchmark 34 kelas smartphone."),
        para("4.3 Nutrisi dan interval", "h2"),
        bullet("Target: massa, calories, carbohydrate, protein, fat. Kandidat memakai log-target, heteroscedastic variance, dan Atwater consistency."),
        bullet("Ensemble/interval hanya dapat aktif jika gate error, bias, coverage, parity, dan ukuran seluruhnya lulus."),
        bullet("Plate diameter adalah weak bounded scale prior, bukan rekonstruksi volume 3D."),
        callout(
            "Konfirmasi pengguna adalah bagian model",
            "Label, porsi, dan nutrisi visual tidak pernah dianggap ground truth. Koreksi pengguna disimpan bersama provenance; hidden oil, sauce, depth, dan ingredient ambiguity tetap eksplisit.",
        ),
        para("4.4 Jalur MVP assist", "h2"),
        bullet("Analyze menghasilkan mask/crop dan kandidat top-3, tetapi nutrition selalu null sampai pengguna melakukan confirm."),
        bullet("Confirm menerima label, porsi preset atau massa terukur, jumlah yang dimakan, serta minyak, santan, gula, dan susu kental manis."),
        bullet("TKPI 2020 dipakai untuk direct match; analog ditandai eksplisit dan diberi interval resep lebih lebar."),
        bullet("Seluruh 34 label tercakup; payload journal_meal selalu membawa confirmed_by_user=true dan source version."),
        PageBreak(),
        para("5. Validasi food dan keputusan promosi", "h1"),
        para("Recognition", "h2"),
        metric_table([
            ["Evidence", "Macro-F1", "Top-3 / known acc.", "ECE", "Keputusan"],
            ["In-TFK pHash-held-out", f"{ri['macro_f1']:.3f}", f"{ri['top3_accuracy']:.3f}", f"{ri['ece']:.3f}", "invalid untuk promosi: burst leakage"],
            ["External natural coarse", f"{ef['macro_f1']:.3f}", f"{ef['accuracy']:.3f}", "n/a", "gagal domain generalization"],
        ], [43 * mm, 28 * mm, 40 * mm, 24 * mm, 35 * mm]),
        para(
            f"Unknown recall pada 300 foto kelas non-overlap adalah {external_food['unknown_detection']['recall']:.3f}, tetapi known acceptance hanya {external_food['unknown_detection']['known_acceptance_rate']:.3f}. Sistem terlalu banyak abstain pada foto known alami.",
            "small",
        ),
        para("Nutrition calibration-only iteration", "h2"),
        metric_table([
            ["Metrik", "Kandidat terbaik", "Gate", "Status"],
            ["Calorie MAE", f"{nu_cal['mae']:.1f} kcal", "<=120", status(nutrition_iter['calibration_proxy_gates']['calorie_mae_lte_120'])],
            ["Calorie MAPE", f"{100*nu_cal['mape']:.1f}%", "<=30%", status(nutrition_iter['calibration_proxy_gates']['calorie_mape_lte_0_30'])],
            ["Absolute bias", f"{abs(nu_cal['bias']):.1f} kcal", "<=30", status(nutrition_iter['calibration_proxy_gates']['calorie_absolute_bias_lte_30'])],
        ], [55 * mm, 40 * mm, 35 * mm, 30 * mm]),
        para(
            "Enam kandidat natural-data dibandingkan pada sembilan peserta calibration. DINOv2 last-block fine-tuning terbaik masih jauh dari gate; test participant untuk kandidat baru tetap terkunci.",
        ),
        para("Segmentation frozen run", "h2"),
    ]

    if segmentation and seg_cal:
        test_label = "official test" if seg_test else "official test terkunci"
        story.append(metric_table([
            ["Split", "n", "mIoU", "Macro-Dice", "Status"],
            ["Calibration", str(segmentation['sample_counts']['calibration']), f"{seg_cal['miou']:.3f}", f"{seg_cal['macro_dice']:.3f}", status(seg_gates.get('calibration_candidate_ready', False))],
            [test_label, str(segmentation['sample_counts']['test'] if seg_test else 1000), f"{seg_test['miou']:.3f}" if seg_test else "-", f"{seg_test['macro_dice']:.3f}" if seg_test else "-", status(all(seg_gates.values()) if seg_test else None)],
        ], [43 * mm, 25 * mm, 31 * mm, 36 * mm, 35 * mm]))
        story.append(para(
            f"Frozen {segmentation['selected']}; n-dev {segmentation['sample_counts']['development']}; parity {segmentation['onnx_parity_max_abs']:.2e}. Gate mIoU gagal; official test tetap terkunci.",
            "small",
        ))
    else:
        story.append(callout("Segmentation report belum tersedia", "Training belum menghasilkan frozen report.", level="warn"))

    story.extend([
        PageBreak(),
        para("6. Risk AI: stable fallback dan uncertainty", "h1"),
        para(
            "Perbaikan penting dimulai pada data: total energy NHANES memakai DR1TKCAL/DR2TKCAL. Kandidat final adalah two-stage logistic berbobot survei dengan usia, sex, BMI, waist circumference, waist-to-height ratio, dan hipertensi. Tahap dysglycemia dan tahap conditional diabetes-range dikalibrasi secara terpisah sebelum probabilitas tiga kelas dibentuk.",
        ),
        metric_table([
            ["Metrik temporal benchmark", "Hasil", "Gate", "Status"],
            ["AUROC disglikemia", f"{external['auroc_dysglycemia']:.3f}", ">=0,750", status(rg['auroc_dysglycemia_gte_0_75'])],
            ["Sensitivitas", f"{external['sensitivity']:.3f}", ">=0,850", status(rg['sensitivity_gte_0_85'])],
            ["Spesifisitas", f"{external['specificity']:.3f}", ">=0,400", status(rg['specificity_gte_0_40'])],
            ["ECE multiclass", f"{external['ece_multiclass']:.3f}", "<=0,050", status(rg['ece_lte_0_05'])],
            ["Calibration slope", f"{external['calibration_slope']:.3f}", "0,8-1,2", status(rg['calibration_slope_0_8_to_1_2'])],
            ["Conformal coverage", f"{external['conformal_coverage']:.3f}", ">=0,900", status(rg['conformal_coverage_gte_0_90'])],
            ["Sensitivity gap sex", f"{external['sex_subgroup']['max_sensitivity_gap']:.3f}", "<=0,100", status(rg['subgroup_gap_lte_0_10_if_assessable'])],
        ], [68 * mm, 32 * mm, 34 * mm, 36 * mm]),
        Spacer(1, 5 * mm),
        callout(
            "Bootstrap dan reuse",
            f"AUROC bootstrap 1.000 peserta: {external['auroc_bootstrap_95']['lower_95']:.3f}-{external['auroc_bootstrap_95']['upper_95']:.3f}. Semua gate lulus, tetapi cycle H pernah dibuka; hasil adalah temporal benchmark reuse dan harus dikonfirmasi pada kohort baru.",
            level="warn",
        ),
        para("Model selection", "h2"),
        bullet("LightGBM lama gagal AUROC/sensitivity; deep fusion lama gagal calibration/Brier dan tidak promoted."),
        bullet("Stable fallback menghasilkan AUROC 0,751 versus deep 0,741 dan Brier 0,129 versus 0,277."),
        bullet("Ablation aktif: activity removed = 0,751; nutrition removed = 0,751; profile removed = 0,500. Ini membuktikan cabang mana yang benar-benar dipakai."),
        bullet(f"Artifact aktif: {rm['model_versions']['risk']}; release registry mode promoted; selected_model={rm['selected_model']}."),
        PageBreak(),
        para("7. Calibration, confusion, dan decision utility", "h1"),
    ])

    risk_figures = [
        figure("reports/figures/risk_confusion_matrix.png"),
        figure("reports/figures/risk_reliability.png"),
    ]
    risk_figures = [item for item in risk_figures if item is not None]
    if risk_figures:
        story.append(Table([risk_figures], colWidths=[82 * mm] * len(risk_figures), hAlign="LEFT"))
    decision = figure("reports/figures/risk_decision_curve.png", 104 * mm)
    if decision:
        story.extend([Spacer(1, 5 * mm), para("Decision curve", "h2"), decision])
    story.extend([
        Spacer(1, 5 * mm),
        para(
            "Argmax dipakai untuk confusion matrix; referral memakai probabilitas disglikemia. Reliability memakai survey weights. Situs baru memerlukan recalibration dan prevalence/decision-curve review.",
        ),
        PageBreak(),
        para("8. API, deployment, security, dan privacy", "h1"),
        metric_table([
            ["Layanan", "Endpoint", "Runtime", "Batas"],
            ["food-api", "analyze + confirm", "ONNX + TKPI assist", f"p95 {food_mvp['latency_ms']['p95']:.0f} ms; bundle {food_mvp['deployable_bundle']['mebibytes']:.1f} MiB"],
            ["risk-api", "POST /v2/risk/predict", "ONNX Runtime CPU", f"p95 {risk_deploy['latency_ms']['p95']:.2f} ms; target <=100 ms"],
            ["compatibility", "/v1/risk/*", "adapter satu versi", "abstain jika fitur v2 tidak dapat direkonstruksi"],
        ], [34 * mm, 55 * mm, 40 * mm, 41 * mm]),
        para("Deployment controls", "h2"),
        bullet("Food dan risk berada di container terpisah; non-root, read-only, no-new-privileges, cap-drop ALL, tmpfs, pids/concurrency limit, health/readiness check."),
        bullet("Artifact path, SHA-256, schema, synthetic=false, clinical=false, ukuran, promotion, dan invariant mode assist diverifikasi sebelum session ONNX dibuat."),
        bullet("API key/JWT, constant-time comparison, production auth requirement, rate limit, no-store, nosniff, HSTS/CSP, dan request ID diuji."),
        bullet("Foto diproses in-memory; access log dimatikan; foto dan health values tidak dicatat oleh aplikasi."),
        bullet("Compose memakai secret file. Multi-replica wajib memindahkan rate limit ke API gateway/shared store dan menggunakan OAuth/OIDC asymmetric token."),
        para("Public response contract", "h2"),
        bullet("Food analyze: quality, mask/bounding box, top-3, saran porsi/pertanyaan, nutrition=null, dan requires_user_confirmation=true."),
        bullet("Food confirm: point estimate + interval 90%, basis exact/analog, versions, dan journal_meal terkonfirmasi."),
        bullet("Risk: tiga probabilitas, dysglycemia, conformal set, quality, abstention reasons, factors, uncertainty, dan seluruh version."),
        callout(
            "MVP security penting",
            "Foto dan nilai kesehatan adalah data sensitif. Quality gate mencegah input berbahaya; auth, no-store, artifact integrity, dan safe abstention mencegah kebocoran atau output model palsu.",
            level="good",
        ),
        PageBreak(),
        para("9. Reproducibility, acceptance, dan pekerjaan tersisa", "h1"),
        metric_table([
            ["Area", "Bukti", "Status"],
            ["Natural-only data", "manifest/checksum; synthetic rejection; no SMOTE/generative data", "lulus"],
            ["Risk model", "seluruh 7 gate; ONNX; p95; registry promoted", "lulus untuk research API"],
            ["Recognition", "trained 34 kelas; external natural macro-F1 0,213", "evidence baru diperlukan"],
            ["Nutrition", "6 calibration-only candidates; best MAE 204,5 kcal", "measured portion data diperlukan"],
            ["Food MVP assist", f"24 natural-photo runs; p95 {food_mvp['latency_ms']['p95']:.0f} ms; 91,53 MiB; confirm contract", "lulus engineering; bukan gate akurasi"],
            ["Segmentation", "full dataset + frozen gate + optional one-time official test", "lihat Bab 5"],
            ["Engineering tests", f"{tests['passed']} passed / {tests['failed']} failed" if tests else "final run pending", "harus 0 failed"],
            ["Compose", "static hardening verified; runtime depends on local Docker daemon", "verify on deployment host"],
        ], [45 * mm, 86 * mm, 39 * mm]),
        Spacer(1, 5 * mm),
        para("Evidence berikutnya yang sah", "h2"),
        bullet("Kohort prospektif multisitus Indonesia, 14 hari sungguhan, HbA1c/FPG dekat periode observasi, dan device diversity."),
        bullet("Smartphone food dataset 34 kelas dengan split peserta/capture-session independen."),
        bullet("Portion mass terukur atau multi-view/depth plus recipe/ingredient metadata untuk nutrition identifiability."),
        bullet("External test baru untuk risk karena NHANES cycle H sudah pernah dibuka."),
        callout(
            "Definisi cukup",
            "Pipeline deployable dan gagal secara aman. Model food yang gagal gate hanya dapat memberi kandidat dan tidak boleh menghasilkan nutrisi sebelum konfirmasi. Tidak ada polishing test atau klaim validasi Indonesia.",
            level="info",
        ),
        PageBreak(),
        para("10. Referensi dan artefak", "h1"),
        para("Referensi utama", "h2"),
        bullet("Concept Paper RitmaGula, Datathon 2026."),
        bullet("UECFoodPixComplete: https://mm.cs.uec.ac.jp/uecfoodpix/"),
        bullet("In-TFK: https://doi.org/10.1186/s40537-023-00728-1"),
        bullet("Indonesian Food Image: https://doi.org/10.17632/vtjd68bmwt.1"),
        bullet("CGMacros: https://doi.org/10.13026/8teq-qw13"),
        bullet("Nutrition5k: https://github.com/google-research-datasets/Nutrition5k"),
        bullet("TKPI 2020: https://repository.kemkes.go.id/book/668"),
        bullet("NHANES: https://wwwn.cdc.gov/nchs/nhanes/"),
        para("Machine-readable bundle", "h2"),
        bullet("reports/risk_metrics.json; reports/risk_deployment.json"),
        bullet("reports/food_recognition_metrics.json; reports/food_recognition_external_audit.json"),
        bullet("reports/nutrition_iteration_summary.json; reports/food_segmentation_metrics.json"),
        bullet("reports/food_mvp_deployment.json; data/manifests/tkpi_2020.json"),
        bullet("artifacts/food/manifest.json; artifacts/risk_v2/manifest.json; artifacts/release_registry.json"),
        bullet("contracts/openapi-food-v2.json; contracts/openapi-risk-v2.json"),
        para(
            "Dokumen ini menyajikan hasil apa adanya. Istilah promoted hanya berarti gate release riset terpenuhi dan tidak mengubah clinical_use_allowed=false.",
        ),
    ])
    return story


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="RitmaGula Multimodal AI v2.1 - Metodologi",
        author="RitmaGula research team",
        subject="Research-only multimodal AI methodology",
    )
    document.build(build_story(), onFirstPage=cover, onLaterPages=later)
    COMPATIBILITY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUTPUT, COMPATIBILITY_OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
