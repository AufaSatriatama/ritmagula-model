"""Build the visually-audited RitmaGula v2 methodology PDF."""

from __future__ import annotations

import json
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
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "RitmaGula_Metodologi_AI_v2.pdf"
RISK_METRICS = ROOT / "reports" / "risk_metrics.json"
FOOD_METRICS = ROOT / "reports" / "food_recognition_metrics.json"
NUTRITION_METRICS = ROOT / "reports" / "food_nutrition_metrics.json"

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
LINE = colors.HexColor("#D7E2E6")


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
S = {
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
        leading=22, textColor=NAVY, spaceAfter=10, keepWithNext=True,
    ),
    "h2": ParagraphStyle(
        "h2", parent=BASE["Heading2"], fontName=BOLD, fontSize=12,
        leading=15, textColor=TEAL, spaceBefore=8, spaceAfter=5,
        keepWithNext=True,
    ),
    "body": ParagraphStyle(
        "body", parent=BASE["BodyText"], fontName=FONT, fontSize=9.2,
        leading=13.4, textColor=INK, spaceAfter=6,
    ),
    "bullet": ParagraphStyle(
        "bullet", parent=BASE["BodyText"], fontName=FONT, fontSize=9,
        leading=13, textColor=INK, leftIndent=14, firstLineIndent=-7,
        spaceAfter=4,
    ),
    "small": ParagraphStyle(
        "small", parent=BASE["BodyText"], fontName=FONT, fontSize=7.6,
        leading=10.2, textColor=MUTED,
    ),
    "table": ParagraphStyle(
        "table", parent=BASE["BodyText"], fontName=FONT, fontSize=7.7,
        leading=10, textColor=INK,
    ),
    "table_head": ParagraphStyle(
        "table_head", parent=BASE["BodyText"], fontName=BOLD, fontSize=7.7,
        leading=9.5, textColor=colors.white,
    ),
    "metric": ParagraphStyle(
        "metric", fontName=BOLD, fontSize=16, leading=18,
        alignment=TA_CENTER, textColor=NAVY,
    ),
    "metric_label": ParagraphStyle(
        "metric_label", fontName=FONT, fontSize=7.3, leading=9,
        alignment=TA_CENTER, textColor=MUTED,
    ),
}


def p(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, S[style])


def bullet(text: str) -> Paragraph:
    return Paragraph("• " + text, S["bullet"])


def table(rows: list[list[object]], widths: list[float], *, header: bool = True) -> Table:
    converted = []
    for row_index, row in enumerate(rows):
        style = "table_head" if header and row_index == 0 else "table"
        converted.append([value if isinstance(value, Flowable) else p(str(value), style) for value in row])
    item = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for row_index in range(1 if header else 0, len(rows)):
        commands.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.white if row_index % 2 else PALE))
    item.setStyle(TableStyle(commands))
    return item


def callout(title: str, body: str, *, good: bool = False, bad: bool = False) -> Table:
    fill = PALE_GREEN if good else PALE_RED if bad else PALE
    accent = GREEN if good else RED if bad else TEAL
    content = [[p(f"<b>{title}</b><br/>{body}", "body")]]
    item = Table(content, colWidths=[170 * mm])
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
    def __init__(self, width: float = 170 * mm, height: float = 57 * mm):
        super().__init__()
        self.width, self.height = width, height

    def draw(self):
        c = self.canv
        nodes = [
            (2, 34, 28, 16, "Foto", "in-memory"),
            (36, 34, 28, 16, "Quality gate", "aman / abstain"),
            (70, 34, 28, 16, "Food AI", "mask + top-3"),
            (104, 34, 28, 16, "Nutrisi", "interval 90%"),
            (138, 34, 28, 16, "Konfirmasi", "pengguna"),
            (104, 4, 28, 16, "2 × 7 hari", "quality weight"),
            (70, 4, 28, 16, "Risk AI", "3 kelas"),
            (36, 4, 28, 16, "Kalibrasi", "conformal"),
            (2, 4, 28, 16, "Respons", "rujuk / abstain"),
        ]
        sx = self.width / (170 * mm)
        sy = self.height / (57 * mm)
        c.saveState()
        c.scale(sx, sy)
        for x, y, w, h, title, sub in nodes:
            c.setFillColor(PALE_GREEN if title in {"Quality gate", "Konfirmasi", "Kalibrasi"} else PALE)
            c.setStrokeColor(TEAL)
            c.roundRect(x * mm, y * mm, w * mm, h * mm, 2.5 * mm, fill=1, stroke=1)
            c.setFont(BOLD, 7.5)
            c.setFillColor(NAVY)
            c.drawCentredString((x + w / 2) * mm, (y + 9.5) * mm, title)
            c.setFont(FONT, 6.3)
            c.setFillColor(MUTED)
            c.drawCentredString((x + w / 2) * mm, (y + 4.5) * mm, sub)
        c.setStrokeColor(TEAL)
        c.setFillColor(TEAL)
        for x1, y1, x2, y2 in [
            (30, 42, 36, 42), (64, 42, 70, 42), (98, 42, 104, 42), (132, 42, 138, 42),
            (152, 34, 118, 20), (104, 12, 98, 12), (70, 12, 64, 12), (36, 12, 30, 12),
        ]:
            c.line(x1 * mm, y1 * mm, x2 * mm, y2 * mm)
            c.circle(x2 * mm, y2 * mm, 0.8 * mm, fill=1, stroke=0)
        c.restoreState()


def cover(canvas, doc):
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


def later(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(20 * mm, 282 * mm, 190 * mm, 282 * mm)
    canvas.setFont(BOLD, 7.5)
    canvas.setFillColor(TEAL)
    canvas.drawString(20 * mm, 286 * mm, "RITMAGULA MULTIMODAL AI v2")
    canvas.setFont(FONT, 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(190 * mm, 286 * mm, "Metodologi • research-only")
    canvas.line(20 * mm, 14 * mm, 190 * mm, 14 * mm)
    canvas.drawString(20 * mm, 9 * mm, "clinical_use_allowed=false")
    canvas.drawRightString(190 * mm, 9 * mm, f"Halaman {doc.page}")
    canvas.restoreState()


def metrics() -> tuple[dict, dict | None, dict | None, dict | None]:
    risk = json.loads(RISK_METRICS.read_text(encoding="utf-8"))
    food = json.loads(FOOD_METRICS.read_text(encoding="utf-8")) if FOOD_METRICS.is_file() else None
    nutrition = json.loads(NUTRITION_METRICS.read_text(encoding="utf-8")) if NUTRITION_METRICS.is_file() else None
    deployment_path = ROOT / "reports" / "risk_deployment.json"
    deployment = json.loads(deployment_path.read_text(encoding="utf-8")) if deployment_path.is_file() else None
    return risk, food, nutrition, deployment


def figure(path: Path, width: float = 80 * mm) -> Image | None:
    if not path.is_file():
        return None
    image = Image(str(path), width=width, height=width * 0.62)
    return image


def build_story() -> list[Flowable]:
    risk, food, nutrition, risk_deployment = metrics()
    external = risk["temporal_external_test"]
    story: list[Flowable] = [
        Spacer(1, 37 * mm),
        p("TECHNICAL METHODOLOGY • RELEASE 2.0.0", "cover_kicker"),
        p("RitmaGula<br/>Multimodal AI v2", "cover_title"),
        p("Computer vision untuk makanan, estimasi nutrisi berketidakpastian, dan skrining risiko disglikemia berbasis pola 14 hari.", "cover_subtitle"),
        Spacer(1, 17 * mm),
        p("<b>Status:</b> research-only • noncommercial untuk artifact NC<br/><b>Tanggal:</b> 3 Agustus 2026<br/><b>Keselamatan:</b> clinical_use_allowed=false<br/><b>Sumber:</b> konsisten dengan Concept Paper RitmaGula, Datathon 2026", "cover_meta"),
        Spacer(1, 29 * mm),
        p("Bukan alat diagnosis. Hasil hanya memprioritaskan tes HbA1c/FPG dan tidak menggantikan tenaga kesehatan.", "cover_meta"),
        PageBreak(),
        p("1. Ringkasan eksekutif", "h1"),
        p("RitmaGula v2 mengganti demonstrasi sintetis dengan pipeline berbasis data nyata yang dapat diaudit. Foto makanan diproses oleh quality gate, model pengenalan/segmentasi, dan regresor nutrisi; hanya nilai yang dikonfirmasi pengguna diteruskan ke model risiko. Data aktivitas dan jurnal 14 hari dinilai sebagai dua window tujuh hari dengan missingness eksplisit."),
        Pipeline(),
        Spacer(1, 5 * mm),
        callout("Kesimpulan release", "Engineering controls dan kalibrasi bekerja, tetapi acceptance model belum penuh. Baseline risiko gagal gate AUROC dan sensitivitas temporal; test tidak dipoles. Food component hanya dipromosikan per komponen bila gate masing-masing lulus.", bad=True),
        Spacer(1, 6 * mm),
        Table([
            [p("2.940", "metric"), p("0,722", "metric"), p("0,041", "metric"), p("0,943", "metric")],
            [p("peserta temporal test", "metric_label"), p("AUROC disglikemia", "metric_label"), p("ECE multiclass", "metric_label"), p("conformal coverage", "metric_label")],
        ], colWidths=[42.5 * mm] * 4, style=[("BACKGROUND", (0, 0), (-1, -1), PALE), ("BOX", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]),
        PageBreak(),
        p("2. Scope, label, dan safe failure", "h1"),
        p("Populasi sasaran adalah usia 20–60 tahun, tidak hamil, belum memiliki diagnosis/pengobatan diabetes. Keluaran <i>diabetes-range</i> adalah kelas label HbA1c, bukan diagnosis pengguna."),
        p("Definisi label primer", "h2"),
        table([
            ["Kelas", "HbA1c", "Makna operasional"],
            ["Normal", "&lt; 5,7%", "Tidak mengesampingkan gejala atau skrining rutin"],
            ["Prediabetes", "5,7–6,4%", "Rentang risiko yang memerlukan tindak lanjut sesuai konteks"],
            ["Diabetes-range", ">= 6,5%", "Anjuran tes/penilaian klinis; bukan diagnosis dari aplikasi"],
        ], [35 * mm, 35 * mm, 100 * mm]),
        p("Abstention policy", "h2"),
        bullet("Foto korup, MIME palsu, decompression bomb, >10 MB, atau kualitas buruk ditolak/ditandai sebelum inference."),
        bullet("Nutrisi tidak masuk risk model tanpa `confirmed_by_user=true` dan versi sumber."),
        bullet("Window memerlukan >=4 hari aktivitas dan >=3 hari meal terkonfirmasi; tanpa window valid sistem abstain."),
        bullet("Prediction set besar, unknown food, atau komponen belum dipromosikan ditampilkan sebagai uncertainty/partial response."),
        callout("Batas klinis", "Tidak untuk diagnosis, diabetes tipe 1/gestasional, dosis insulin, keputusan obat, atau menggantikan pemeriksaan laboratorium."),
        PageBreak(),
        p("3. Data nyata dan provenance", "h1"),
        table([
            ["Dataset", "Peran", "Status & lisensi", "Leakage control"],
            ["UECFoodPixComplete", "segmentasi; 10.000/103", "riset nonkomersial", "pHash cluster"],
            ["In-TFK", "recognition Indonesia; 34 kelas", "tautan resmi terhapus; tidak digunakan", "—"],
            ["Mendeley Indonesian Food", "fallback recognition; 9.077/10", "CC BY 4.0", "pHash + konflik label dikeluarkan"],
            ["CGMacros", "nutrition/end-to-end; 45 peserta", "CC BY-NC-SA 4.0", "split peserta 27/9/9"],
            ["NHANES G/H", "risk development / temporal test", "public domain AS", "cycle waktu terpisah"],
        ], [37 * mm, 43 * mm, 51 * mm, 39 * mm]),
        Spacer(1, 5 * mm),
        p("Manifest schema v2 menyimpan URL, resolved URL, DOI, versi, lisensi, tanggal akses UTC, SHA-256, bytes, jumlah sampel, serta lokasi raw/extract. Safe extractor menolak path traversal dan link. Loader memverifikasi checksum dan menolak `synthetic=true` sebelum membuka sampel."),
        callout("In-TFK tidak dapat direproduksi", "Kedua link Dropbox dari publikasi menampilkan status deleted pada 2026-08-03. Fallback Mendeley dinyatakan eksplisit; tidak ada klaim domain-shift smartphone In-TFK."),
        p("NHANES setelah filter", "h2"),
        table([
            ["Cycle", "Peran", "n", "Normal", "Prediabetes", "Diabetes-range"],
            ["2011–2012", "development + calibration", "2.808", "2.060", "667", "81"],
            ["2013–2014", "temporal external test", "2.940", "2.294", "587", "59"],
        ], [31 * mm, 49 * mm, 20 * mm, 23 * mm, 24 * mm, 29 * mm]),
        PageBreak(),
        p("4. Food computer vision", "h1"),
        p("Food AI adalah rangkaian model, bukan satu classifier. Komponen yang gagal gate tidak diganti dummy: API mengembalikan partial response atau abstention."),
        p("4.1 Segmentasi", "h2"),
        bullet("Bandingkan SegFormer-B0 dan DeepLabV3+-MobileNet pada mask manual UECFoodPixComplete."),
        bullet("Pilih di calibration split; promosi hanya jika test mIoU >=0,50 dan macro-Dice >=0,60."),
        bullet("Output ONNX logits NCHW dikonversi menjadi foreground mask RLE dan bounding box."),
        p("4.2 Recognition dan unknown", "h2"),
        bullet("EfficientNetV2-S; ImageNet initialization; freeze head kemudian unfreeze stage terakhir."),
        bullet("pHash connected groups (Hamming &lt;=4); seluruh cross-label cluster dikeluarkan."),
        bullet("Temperature scaling; top-3; unknown bila confidence rendah atau entropy tinggi."),
        p("4.3 Nutrisi dan interval", "h2"),
        bullet("Mean + log-variance untuk mass, calories, carbohydrate, protein, fat pada log1p target."),
        bullet("Heteroscedastic loss + Atwater penalty; tiga seed; aleatoric + epistemic variance."),
        bullet("Interval 90% dikalibrasi peserta-level di CGMacros; plate diameter hanya weak bounded scale prior."),
        callout("Konfirmasi wajib", "Top-3 dan interval nutrisi selalu membawa `requires_user_confirmation=true`. Hidden oil, saus, occlusion, dan makanan unknown tetap menjadi sumber error besar."),
        PageBreak(),
        p("5. Risk AI dan gated fusion", "h1"),
        p("Input 14 hari dibagi menjadi dua window tujuh hari. Setiap window menghasilkan fitur aktivitas per jam, variasi, steps, energi/makro terkonfirmasi, late-meal ratio, profil, coverage, dan missingness masks."),
        table([
            ["Komponen", "Model", "Status release"],
            ["Baseline / fallback", "survey-weighted LightGBM, ensemble seeds 17/43/89", "artifact ONNX tersedia; eksperimen"],
            ["Aktivitas deep", "TCN pada 24 jam × 7 hari", "kode kandidat"],
            ["Nutrisi / profil", "MLP terpisah + masks", "kode kandidat"],
            ["Fusion", "quality-aware gates + ordinal logits", "tidak dipromosikan"],
        ], [40 * mm, 75 * mm, 55 * mm]),
        p("Kalibrasi dan conformal", "h2"),
        p("Probabilitas ensemble diubah menjadi logits, dibagi temperature T=1,696, lalu digabung menurut kualitas window. Split-conformal memakai nonconformity `1-p_y`, alpha 0,10, dan finite-sample higher quantile. Mean prediction-set size eksternal adalah 1,596."),
        p("Promotion rule", "h2"),
        bullet("Deep fusion harus meningkatkan AUROC >=0,01 atas LightGBM."),
        bullet("Brier tidak boleh memburuk >0,01 dan seluruh gate kalibrasi/fairness tetap berlaku."),
        bullet("NHANES hanya menyediakan satu periode aktivitas tujuh hari; kondisi tidak cukup untuk klaim 14-day deep promotion."),
        callout("Keputusan", "Deep fusion tidak dipromosikan. Baseline gagal dua gate utama pada temporal test; tidak ada tuning setelah test dibuka.", bad=True),
        PageBreak(),
        p("6. Validasi temporal dan acceptance gates", "h1"),
        table([
            ["Gate risiko", "Hasil", "Target", "Status"],
            ["AUROC disglikemia", f"{external['auroc_dysglycemia']:.3f}", ">=0,750", "GAGAL"],
            ["Sensitivitas", f"{external['sensitivity']:.3f}", ">=0,850", "GAGAL"],
            ["Spesifisitas", f"{external['specificity']:.3f}", ">=0,400", "LULUS"],
            ["ECE multiclass", f"{external['ece_multiclass']:.3f}", "&lt;=0,050", "LULUS"],
            ["Calibration slope", f"{external['calibration_slope']:.3f}", "0,8–1,2", "LULUS"],
            ["Conformal coverage", f"{external['conformal_coverage']:.3f}", ">=0,900", "LULUS"],
            ["Subgroup sensitivity gap", f"{external['sex_subgroup']['max_sensitivity_gap']:.3f}", "&lt;=0,100", "LULUS"],
        ], [59 * mm, 32 * mm, 35 * mm, 34 * mm]),
        Spacer(1, 5 * mm),
        callout("Bootstrap 1.000 peserta", f"AUROC 95% CI {external['auroc_bootstrap_95']['lower_95']:.3f}–{external['auroc_bootstrap_95']['upper_95']:.3f}. Test participant, bukan row/window, adalah unit bootstrap."),
        p("Iteration discipline", "h2"),
        bullet("Iteration 1 data QA + baseline; iteration 2 regularisasi/kalibrasi; iteration 3 export/latency."),
        bullet("Iteration 1 dipilih dari calibration log-loss 0,648; kandidat regularized 0,664."),
        bullet("Temporal test dibuka sekali setelah freeze. Gate gagal didokumentasikan tanpa pemolesan test."),
    ]

    if risk_deployment:
        ablation = risk_deployment["inference_perturbation_ablation"]["auroc_dysglycemia"]
        latency = risk_deployment["latency_ms"]
        story.extend([
            p("Perturbation ablation dan latency", "h2"),
            table([
                ["Input", "AUROC"],
                ["Penuh", f"{ablation['full_frozen_model']:.3f}"],
                ["Aktivitas diganti reference", f"{ablation['activity_removed']:.3f}"],
                ["Nutrisi diganti reference", f"{ablation['nutrition_removed']:.3f}"],
                ["Profil diganti reference", f"{ablation['profile_removed']:.3f}"],
            ], [105 * mm, 55 * mm]),
            p(f"P95 risk inference: {latency['p95']:.2f} ms / 200 request (target &lt;=100 ms). Kenaikan AUROC saat aktivitas dihilangkan adalah red flag generalisasi, bukan dasar tuning pada test.", "small"),
        ])

    if food:
        fm = food["metrics"]
        fg = food["gates"]
        story.extend([
            p("Recognition held-out result", "h2"),
            table([
                ["Metrik", "Hasil", "Gate", "Status"],
                ["Macro-F1", f"{fm['macro_f1']:.3f}", ">=0,750", "LULUS" if fg["macro_f1_gte_0_75"] else "GAGAL"],
                ["Top-3 accuracy", f"{fm['top3_accuracy']:.3f}", ">=0,900", "LULUS" if fg["top3_accuracy_gte_0_90"] else "GAGAL"],
                ["ECE", f"{fm['ece']:.3f}", "&lt;=0,080", "LULUS" if fg["ece_lte_0_08"] else "GAGAL"],
            ], [55 * mm, 35 * mm, 35 * mm, 35 * mm]),
        ])
    if nutrition:
        nm = nutrition["metrics"]["per_target"]["calories"]
        ng = nutrition["gates"]
        story.extend([
            p("Nutrition CGMacros participant-level test", "h2"),
            table([
                ["Metrik", "Hasil", "Gate", "Status"],
                ["Calorie MAE", f"{nm['mae']:.1f} kcal", "&lt;=120", "LULUS" if ng["calorie_mae_lte_120"] else "GAGAL"],
                ["Calorie MAPE", f"{100*nm['mape']:.1f}%", "&lt;=30%", "LULUS" if ng["calorie_mape_lte_0_30"] else "GAGAL"],
                ["Absolute bias", f"{abs(nm['bias']):.1f} kcal", "&lt;=30", "LULUS" if ng["calorie_absolute_bias_lte_30"] else "GAGAL"],
                ["Interval coverage", f"{nm['coverage_90']:.3f}", "0,80–0,95", "LULUS" if ng["calorie_coverage_0_80_to_0_95"] else "GAGAL"],
            ], [55 * mm, 35 * mm, 35 * mm, 35 * mm]),
        ])
    food_figures = [
        figure(ROOT / "reports" / "figures" / "food_recognition_confusion.png"),
        figure(ROOT / "reports" / "figures" / "food_recognition_reliability.png"),
    ]
    food_figures = [item for item in food_figures if item is not None]
    if food_figures:
        story.extend([
            PageBreak(),
            p("7. Food held-out audit", "h1"),
            Table([food_figures], colWidths=[82 * mm] * len(food_figures), hAlign="LEFT"),
            Spacer(1, 5 * mm),
            p("Audit deployment dengan aspect-preserving resize + center crop menghasilkan macro-F1 0,621, top-3 0,857, ECE 0,042, dan p95 recognizer-only 39,6 ms. Seluruh angka diskriminasi tetap di bawah gate; figure tidak dipakai untuk tuning lanjutan."),
            callout("Tidak dipromosikan", "Food API sengaja not-ready karena segmenter/recognizer tidak lolos. Nutrition tidak boleh disajikan sendirian tanpa food-presence gate.", bad=True),
        ])
    story.extend([PageBreak(), p("8. Calibration, confusion, dan decision utility", "h1")])
    figs = [
        figure(ROOT / "reports" / "figures" / "risk_confusion_matrix.png"),
        figure(ROOT / "reports" / "figures" / "risk_reliability.png"),
    ]
    figs = [item for item in figs if item is not None]
    if figs:
        story.append(Table([figs], colWidths=[82 * mm] * len(figs), hAlign="LEFT"))
    else:
        story.append(p("Figure confusion/reliability belum dirender pada environment ini."))
    story.extend([
        Spacer(1, 5 * mm),
        p("Confusion matrix menggunakan argmax tiga kelas; referral operating point dihitung pada probabilitas disglikemia. Reliability plot dan ECE mengevaluasi apakah confidence sesuai frekuensi observasi. Karena prevalence dan cost berbeda antar-situs, threshold tidak boleh dipindahkan tanpa recalibration dan decision-curve review."),
    ])
    decision = figure(ROOT / "reports" / "figures" / "risk_decision_curve.png", 115 * mm)
    if decision:
        story.extend([p("Decision curve", "h2"), decision])
    story.extend([
        PageBreak(),
        p("9. API, deployment, dan privacy", "h1"),
        table([
            ["Layanan", "Endpoint utama", "Runtime", "Batas"],
            ["food-api", "POST /v2/food/analyze", "ONNX Runtime CPU", "10 MB; 20 MP; target p95 &lt;=3 s / 4 core"],
            ["risk-api", "POST /v2/risk/predict", "ONNX Runtime CPU", "target p95 &lt;=100 ms"],
            ["compatibility", "/v1/risk/*", "adapter satu versi", "abstain; tidak mengarang fitur v2"],
        ], [35 * mm, 55 * mm, 38 * mm, 42 * mm]),
        p("Hardening", "h2"),
        bullet("Dua container terpisah, non-root, read-only, no-new-privileges, cap-drop ALL, tmpfs terbatas."),
        bullet("Checksum artifact diverifikasi sebelum ONNX session dibuat; artifact korup membuat readiness gagal."),
        bullet("Access log dimatikan; foto diproses in-memory; response no-store, nosniff, request_id."),
        bullet("API key opsional untuk local development dan wajib di deployment; CORS allowlist eksplisit."),
        p("Response provenance", "h2"),
        p("Food response memuat quality flags, mask/bbox bila tersedia, top-3, interval nutrisi, status konfirmasi, dan versi. Risk response memuat tiga probabilitas, disglikemia, conformal set, kualitas modalitas, abstention reasons, driving factors, uncertainty, serta seluruh versi model."),
        callout("Deployment verification", "Compose dan Dockerfile tersedia untuk host Docker. Environment pembuatan ini tidak memiliki Docker daemon, sehingga native API/test diverifikasi dan Compose hanya diaudit statis."),
        PageBreak(),
        p("10. Test matrix dan reproducibility", "h1"),
        table([
            ["Lapisan", "Checks"],
            ["Data", "checksum, synthetic rejection, safe extract, clinical labels, participant/pHash split leakage"],
            ["Model", "determinism, output range, Atwater penalty, ONNX parity, quantization drift, corrupt artifact, unknown food"],
            ["API", "corrupt image, MIME mismatch, bomb, upload limit, auth, no-store, incomplete 14-day, v1 adapter"],
            ["Evaluation", "confusion, calibration, bootstrap 1.000, subgroup, decision curve, latency, RSS memory"],
        ], [40 * mm, 130 * mm]),
        p("Reproduction order", "h2"),
        bullet("Install runtime/dev; download/verify manifests; prepare NHANES; train on development/calibration."),
        bullet("Freeze config; unlock temporal test once; export ONNX and parity check; run unit/API/integration tests."),
        bullet("Generate OpenAPI, model/dataset cards, JSON reports, methodology PDF; render every PDF page for QA."),
        p("Artifact policy", "h2"),
        p("Raw data tidak masuk Git. Binary model menyertakan SHA-256 dalam manifest. Total weight gate 512 MB dinilai setelah semua promoted component tersedia. Dataset noncommercial mengunci `commercial_use_allowed=false`."),
        PageBreak(),
        p("11. Keterbatasan dan keputusan akhir", "h1"),
        callout("Belum cukup untuk pilot klinis", "NHANES bukan Indonesia; risk AUROC/sensitivity gagal; CGMacros kecil; fallback recognition hanya sepuluh kelas; In-TFK tidak tersedia; output food rentan hidden ingredients dan scale ambiguity.", bad=True),
        p("Pekerjaan berikut yang sah", "h2"),
        bullet("Kohort prospektif multisitus Indonesia, observasi 14 hari yang benar, device diversity, dan HbA1c/FPG dekat periode observasi."),
        bullet("Pisahkan model selection site dari external site; pertahankan test lock dan participant bootstrap."),
        bullet("Human-factors study untuk konfirmasi makanan, pemahaman uncertainty, dan penyelesaian rujukan."),
        bullet("Silent deployment, drift/missingness monitoring, review etik/regulasi, canary, dan rollback sebelum operasi."),
        p("Definisi hasil release v2", "h2"),
        p("Release ini cukup sebagai fondasi riset dan deployment engineering yang jujur: data nyata, provenance, safe failure, calibrated API, dan artifact yang dapat direproduksi. Ia belum cukup untuk klaim clinical performance atau validasi Indonesia. Menahan promosi adalah hasil metodologis yang benar, bukan kegagalan dokumentasi."),
        p("Referensi", "h2"),
        bullet("Concept Paper RitmaGula, Datathon 2026."),
        bullet("UECFoodPixComplete — mm.cs.uec.ac.jp/uecfoodpix/"),
        bullet("In-TFK — doi.org/10.1186/s40537-023-00728-1"),
        bullet("CGMacros — doi.org/10.13026/8teq-qw13"),
        bullet("Nutrition5k — github.com/google-research-datasets/Nutrition5k"),
        bullet("NHANES — wwwn.cdc.gov/nchs/nhanes/"),
        Spacer(1, 4 * mm),
        p("Dokumentasi machine-readable: reports/*.json • contracts/openapi-*.json • artifacts/*/manifest.json", "small"),
    ])
    return story


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=19 * mm, bottomMargin=18 * mm,
        title="RitmaGula Multimodal AI v2 — Metodologi",
        author="RitmaGula research team",
        subject="Research-only deployable AI methodology",
    )
    document.build(build_story(), onFirstPage=cover, onLaterPages=later)
    print(OUTPUT)
