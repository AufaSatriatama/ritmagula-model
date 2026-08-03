from __future__ import annotations

import json
import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    KeepTogether,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "RitmaGula_Metodologi_AI.pdf"

NAVY = colors.HexColor("#16324F")
TEAL = colors.HexColor("#087E8B")
GREEN = colors.HexColor("#2A9D6F")
MINT = colors.HexColor("#E8F5F1")
SKY = colors.HexColor("#EAF3F8")
AMBER = colors.HexColor("#F4A261")
PALE_AMBER = colors.HexColor("#FFF4E6")
RED = colors.HexColor("#B42318")
PALE_RED = colors.HexColor("#FDECEC")
INK = colors.HexColor("#24303A")
MUTED = colors.HexColor("#5E6B75")
LINE = colors.HexColor("#D7E0E5")


def install_fonts() -> tuple[str, str]:
    candidates = [
        (
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            "Arial",
            "Arial-Bold",
        ),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            "DejaVuSans",
            "DejaVuSans-Bold",
        ),
    ]
    for regular, bold, regular_name, bold_name in candidates:
        if regular.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont(regular_name, str(regular)))
            pdfmetrics.registerFont(TTFont(bold_name, str(bold)))
            return regular_name, bold_name
    return "Helvetica", "Helvetica-Bold"


FONT, FONT_BOLD = install_fonts()


def styles():
    base = getSampleStyleSheet()
    return {
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=9.5,
            leading=14,
            textColor=INK,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=7.8,
            leading=10.5,
            textColor=MUTED,
        ),
        "cover_label": ParagraphStyle(
            "CoverLabel",
            parent=base["BodyText"],
            fontName=FONT_BOLD,
            fontSize=7.8,
            leading=10.5,
            textColor=colors.HexColor("#A9D6DE"),
        ),
        "cover_value": ParagraphStyle(
            "CoverValue",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=7.8,
            leading=10.5,
            textColor=colors.HexColor("#EDF8FA"),
        ),
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=27,
            leading=32,
            textColor=colors.white,
            alignment=TA_LEFT,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=12,
            leading=18,
            textColor=colors.HexColor("#D5EEF0"),
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName=FONT_BOLD,
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=0,
            spaceAfter=10,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName=FONT_BOLD,
            fontSize=11.5,
            leading=15,
            textColor=TEAL,
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=9.3,
            leading=13.5,
            leftIndent=15,
            firstLineIndent=-8,
            bulletIndent=4,
            textColor=INK,
            spaceAfter=4,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=9.3,
            leading=13.5,
            textColor=INK,
            borderPadding=8,
        ),
        "metric": ParagraphStyle(
            "Metric",
            parent=base["BodyText"],
            fontName=FONT_BOLD,
            fontSize=17,
            leading=19,
            alignment=TA_CENTER,
            textColor=NAVY,
        ),
        "metric_label": ParagraphStyle(
            "MetricLabel",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=7.5,
            leading=9,
            alignment=TA_CENTER,
            textColor=MUTED,
        ),
        "table": ParagraphStyle(
            "TableText",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=7.7,
            leading=10.2,
            textColor=INK,
        ),
        "table_head": ParagraphStyle(
            "TableHead",
            parent=base["BodyText"],
            fontName=FONT_BOLD,
            fontSize=7.7,
            leading=9.6,
            textColor=colors.white,
        ),
        "reference": ParagraphStyle(
            "Reference",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=7.8,
            leading=11,
            leftIndent=14,
            firstLineIndent=-14,
            textColor=INK,
            spaceAfter=5,
        ),
    }


S = styles()


class ArchitectureDiagram(Flowable):
    def __init__(self, width=165 * mm, height=72 * mm):
        super().__init__()
        self.width = width
        self.height = height

    def draw(self):
        canvas = self.canv
        boxes = [
            (0, 43, 31, 18, "Mobile", "sensor + jurnal"),
            (39, 43, 31, 18, "Quality gate", "abstention"),
            (78, 43, 31, 18, "Feature layer", "14 hari"),
            (117, 43, 31, 18, "Risk model", "kalibrasi"),
            (117, 8, 31, 18, "Response", "risiko + faktor"),
            (78, 8, 31, 18, "Audit", "versi + request"),
            (39, 8, 31, 18, "Backend", "system of record"),
            (0, 8, 31, 18, "Lab/klinis", "outcome"),
        ]
        scale = self.width / (165 * mm)
        canvas.saveState()
        canvas.scale(scale, scale)
        for x, y, w, h, title, subtitle in boxes:
            x *= mm
            y *= mm
            w *= mm
            h *= mm
            canvas.setFillColor(SKY if title not in {"Risk model", "Quality gate"} else MINT)
            canvas.setStrokeColor(TEAL)
            canvas.roundRect(x, y, w, h, 3 * mm, fill=1, stroke=1)
            canvas.setFillColor(NAVY)
            canvas.setFont(FONT_BOLD, 8)
            canvas.drawCentredString(x + w / 2, y + h - 7 * mm, title)
            canvas.setFillColor(MUTED)
            canvas.setFont(FONT, 6.8)
            canvas.drawCentredString(x + w / 2, y + 4 * mm, subtitle)
        arrows = [
            ((31, 52), (39, 52)),
            ((70, 52), (78, 52)),
            ((109, 52), (117, 52)),
            ((132.5, 43), (132.5, 26)),
            ((117, 17), (109, 17)),
            ((78, 17), (70, 17)),
            ((39, 17), (31, 17)),
        ]
        canvas.setStrokeColor(TEAL)
        canvas.setFillColor(TEAL)
        for start, end in arrows:
            x1, y1 = start[0] * mm, start[1] * mm
            x2, y2 = end[0] * mm, end[1] * mm
            canvas.setLineWidth(1.2)
            canvas.line(x1, y1, x2, y2)
            angle = math.atan2(y2 - y1, x2 - x1)
            length = 2.2 * mm
            canvas.line(x2, y2, x2 - length * math.cos(angle - 0.5), y2 - length * math.sin(angle - 0.5))
            canvas.line(x2, y2, x2 - length * math.cos(angle + 0.5), y2 - length * math.sin(angle + 0.5))
        canvas.restoreState()


class GateDiagram(Flowable):
    def __init__(self, width=165 * mm, height=47 * mm):
        super().__init__()
        self.width = width
        self.height = height

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFont(FONT_BOLD, 8)
        items = [
            ("Rentang", ">=12 hari", 0),
            ("Aktivitas", ">=10 hari", 34),
            ("Asupan", ">=8 hari", 68),
            ("Selaras", ">=8 hari", 102),
        ]
        for title, rule, x in items:
            c.setFillColor(SKY)
            c.setStrokeColor(TEAL)
            c.roundRect(x * mm, 22 * mm, 28 * mm, 18 * mm, 3 * mm, fill=1, stroke=1)
            c.setFillColor(NAVY)
            c.drawCentredString((x + 14) * mm, 33 * mm, title)
            c.setFont(FONT, 7)
            c.drawCentredString((x + 14) * mm, 27 * mm, rule)
            c.setFont(FONT_BOLD, 8)
            if x < 102:
                c.setStrokeColor(TEAL)
                c.line((x + 28) * mm, 31 * mm, (x + 34) * mm, 31 * mm)
        c.setFillColor(MINT)
        c.setStrokeColor(GREEN)
        c.roundRect(136 * mm, 22 * mm, 29 * mm, 18 * mm, 3 * mm, fill=1, stroke=1)
        c.setFillColor(GREEN)
        c.drawCentredString(150.5 * mm, 33 * mm, "LULUS")
        c.setFont(FONT, 7)
        c.drawCentredString(150.5 * mm, 27 * mm, "hitung skor")
        c.setStrokeColor(TEAL)
        c.line(130 * mm, 31 * mm, 136 * mm, 31 * mm)
        c.setFillColor(PALE_RED)
        c.setStrokeColor(RED)
        c.roundRect(49 * mm, 0, 67 * mm, 13 * mm, 3 * mm, fill=1, stroke=1)
        c.setFillColor(RED)
        c.setFont(FONT_BOLD, 8)
        c.drawCentredString(82.5 * mm, 7.5 * mm, "GAGAL: abstain, tampilkan tindakan pengumpulan data")
        c.restoreState()


def page_chrome(canvas, doc):
    # Some split-capable Platypus flowables can leave a narrowed graphics state
    # active at onPageEnd. At the page boundary it is safe to unwind it so header
    # and footer text are not clipped to the last table cell.
    while getattr(canvas, "state_stack", []):
        canvas.restoreState()
    canvas.saveState()
    page = canvas.getPageNumber()
    if page > 1:
        canvas.setStrokeColor(LINE)
        canvas.line(20 * mm, 284 * mm, 190 * mm, 284 * mm)
        canvas.setFont(FONT_BOLD, 7.5)
        canvas.setFillColor(TEAL)
        canvas.drawString(20 * mm, 287 * mm, "RitmaGula | Metodologi AI")
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(190 * mm, 287 * mm, "DOKUMEN TEKNIS - BUKAN VALIDASI KLINIS")
        canvas.line(20 * mm, 12 * mm, 190 * mm, 12 * mm)
        canvas.drawString(20 * mm, 7.5 * mm, "Versi 0.1 - 3 Agustus 2026")
        canvas.drawRightString(190 * mm, 7.5 * mm, f"{page}")
    canvas.restoreState()


def p(text: str, style="body") -> Paragraph:
    return Paragraph(text, S[style])


def bullet(text: str) -> Paragraph:
    return Paragraph(f"- {text}", S["bullet"])


def callout(title: str, text: str, kind="info") -> Table:
    fill = {"info": SKY, "safe": MINT, "warn": PALE_AMBER, "danger": PALE_RED}[kind]
    accent = {"info": TEAL, "safe": GREEN, "warn": AMBER, "danger": RED}[kind]
    content = p(f"<b>{title}</b><br/>{text}", "callout")
    table = Table([[content]], colWidths=[165 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), fill),
                ("BOX", (0, 0), (-1, -1), 0.8, accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def section_title(number: str, title: str, lead: str) -> list:
    return [p(f"{number}. {title}", "h1"), p(lead), Spacer(1, 2 * mm)]


def data_table(rows, widths, header=True, repeat=True) -> LongTable:
    converted = []
    for row_index, row in enumerate(rows):
        converted.append(
            [p(str(value), "table_head" if header and row_index == 0 else "table") for value in row]
        )
    table = LongTable(converted, colWidths=widths, repeatRows=1 if header and repeat else 0, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_index in range(1, len(rows)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#F7F9FA")))
    table.setStyle(TableStyle(commands))
    return table


def metric_cards(metrics, intervals) -> Table:
    cards = []
    values = [
        ("AUROC", metrics["roc_auc"], intervals.get("roc_auc")),
        ("Brier", metrics["brier_score"], intervals.get("brier_score")),
        ("Sensitivitas", metrics["sensitivity"], intervals.get("sensitivity")),
        ("Spesifisitas", metrics["specificity"], intervals.get("specificity")),
    ]
    for label, value, interval in values:
        interval_text = ""
        if interval:
            interval_text = f"95% CI {interval[0]:.3f}-{interval[1]:.3f}"
        cards.append(
            [
                p(f"{value:.3f}", "metric"),
                p(f"{label}<br/><font size='6.8'>{interval_text}</font>", "metric_label"),
            ]
        )
    table = Table([cards], colWidths=[41.25 * mm] * 4)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SKY),
                ("BOX", (0, 0), (-1, -1), 0.6, TEAL),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


FEATURE_ROWS = [
    ("Profil", "age_years", "Usia dewasa saat awal window", "tahun"),
    ("Profil", "bmi", "Berat / tinggi kuadrat; missing bila tinggi/berat tidak tersedia", "kg/m2"),
    ("Profil", "family_history_diabetes", "Riwayat keluarga; boleh unknown dan diimputasi", "0/1"),
    ("Profil", "hypertension", "Riwayat hipertensi; boleh unknown dan diimputasi", "0/1"),
    ("Aktivitas", "mean_steps", "Rata-rata langkah pada hari dengan wear time >=10 jam", "langkah/hari"),
    ("Aktivitas", "step_variability", "Simpangan baku langkah dibagi rata-rata langkah", "rasio"),
    ("Aktivitas", "mean_moderate_activity_minutes", "Rata-rata aktivitas intensitas sedang", "menit/hari"),
    ("Aktivitas", "mean_sedentary_minutes", "Rata-rata durasi sedentari", "menit/hari"),
    ("Ritme", "mean_post_meal_activity_minutes", "Aktivitas dalam window pascamakan yang ditetapkan protokol", "menit/hari"),
    ("Ritme", "late_meal_ratio", "Proporsi kejadian makan pukul 20.00 atau lebih malam", "0-1"),
    ("Ritme", "meal_time_variability_minutes", "Rata-rata variasi slot makan sejenis antarhari", "menit"),
    ("Asupan", "mean_carbohydrate_g", "Rata-rata karbohidrat pada hari jurnal lengkap", "g/hari"),
    ("Asupan", "sugary_drink_days_per_week", "Hari dengan >=5 g gula minuman, dinormalisasi ke 7 hari", "hari/minggu"),
    ("Asupan", "mean_beverage_sugar_g", "Rata-rata gula minuman pada hari jurnal lengkap", "g/hari"),
    ("Kualitas", "data_completeness", "Gabungan coverage aktivitas, asupan, dan profil", "0-1"),
]


def build_story(artifact, evaluation):
    metrics = evaluation["evaluation_metrics"]
    intervals = evaluation["bootstrap_95_percent_ci"]
    story = []

    story.extend(
        [
            Spacer(1, 42 * mm),
            p("RitmaGula", "title"),
            p("Metodologi AI untuk Skrining Risiko Diabetes Tipe 2 dari Pola Aktivitas, Makan, dan Minum", "subtitle"),
            Spacer(1, 13 * mm),
            Table(
                [
                    [p("VERSI", "cover_label"), p("0.1 - implementasi referensi", "cover_value")],
                    [p("TANGGAL", "cover_label"), p("3 Agustus 2026", "cover_value")],
                    [p("STATUS", "cover_label"), p("DEMONSTRASI SINTETIS - TIDAK UNTUK PENGGUNAAN KLINIS", "cover_value")],
                    [p("MODEL", "cover_label"), p(artifact["model_version"], "cover_value")],
                ],
                colWidths=[30 * mm, 110 * mm],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#244E69")),
                        ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                        ("LINEBELOW", (0, 0), (-1, -2), 0.35, colors.HexColor("#49758C")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                ),
            ),
            Spacer(1, 28 * mm),
            p("Dokumen ini menjelaskan metodologi, kontrak data, validasi, deployment, monitoring, dan batas keselamatan implementasi di folder model/.", "subtitle"),
            PageBreak(),
        ]
    )

    story.extend(section_title("1", "Ringkasan eksekutif", "RitmaGula adalah sistem skrining risiko, bukan alat diagnosis. Sistem menggabungkan pola longitudinal aktivitas, ritme makan, dan konsumsi minuman setelah data memenuhi quality gate."))
    story.append(callout("Keputusan desain utama", "Gunakan baseline terkalibrasi dan transparan terlebih dahulu. Model hanya mengeluarkan skor setelah cakupan 14 hari memadai; jika tidak, sistem abstain dan memberi instruksi pengumpulan data.", "safe"))
    story += [Spacer(1, 4 * mm), p("Implementasi memisahkan tanggung jawab secara eksplisit:"), bullet("Aplikasi mobile mengumpulkan sensor dan jurnal asupan, serta meminta konfirmasi hasil CV."), bullet("Backend utama menjadi system of record, mengelola consent, identitas, dan audit."), bullet("Layanan model melakukan quality gate, ekstraksi fitur, inference, kalibrasi, dan penjelasan."), bullet("Jalur klinis menggunakan hasil laboratorium sebagai outcome pengembangan dan sebagai konfirmasi, bukan sebagai fitur yang digantikan."), p("Urgensi lokal didukung oleh SKI 2023: prevalensi berdasarkan pemeriksaan gula darah pada penduduk usia >=15 tahun jauh melebihi prevalensi berdasarkan diagnosis dokter, menunjukkan kesenjangan pengetahuan status [1]. Namun, kesenjangan ini tidak membenarkan diagnosis melalui aplikasi; ia mendukung jalur skrining yang aman dan rujukan tes."), p("WHO menekankan pentingnya diagnosis dini, sedangkan kriteria diagnosis tetap berbasis pemeriksaan klinis/laboratorium [2,3].")]
    story.append(PageBreak())

    story.extend(section_title("2", "Intended use dan batas klinis", "Intended use menentukan data, populasi, label, output, dan seluruh acceptance criteria. Perubahan intended use mewajibkan validasi ulang."))
    rows = [
        ("Dimensi", "Definisi implementasi"),
        ("Populasi", "Dewasa usia 18-79 tahun yang menyetujui pengumpulan data 14 hari; bukan untuk kehamilan, kegawatdaruratan, atau diagnosis tipe diabetes."),
        ("Pengguna", "Pengguna aplikasi dan/atau tenaga kesehatan dalam alur pilot terawasi."),
        ("Input", "Profil dasar, data aktivitas dengan wear time, waktu/asupan makan dan minum yang dikonfirmasi, serta indikator kelengkapan."),
        ("Output", "Estimasi risiko populasi-terkalibrasi, kategori, kualitas data, faktor kontribusi, versi model, dan rekomendasi tindak lanjut."),
        ("Tindakan", "Mendorong penilaian risiko dan pemeriksaan HbA1c/FPG/OGTT sesuai tenaga kesehatan; tidak memberi diagnosis atau terapi."),
        ("Non-use", "Tidak untuk menyingkirkan diabetes, triase gejala akut, penyesuaian obat, atau keputusan mandiri berisiko tinggi."),
    ]
    story += [data_table(rows, [34 * mm, 131 * mm]), Spacer(1, 5 * mm), callout("Kriteria diagnosis tetap eksternal", "ADA 2026 mencantumkan A1C >=6,5%, FPG >=126 mg/dL, 2-jam OGTT >=200 mg/dL, atau glukosa acak >=200 mg/dL dengan gejala klasik/krisis; konfirmasi dibutuhkan bila hiperglikemia tidak tegas [3]. Skor RitmaGula tidak mereplikasi kriteria ini.", "danger"), p("Pemilihan usia 18-79 adalah batas software versi ini, bukan rekomendasi klinis. Protokol studi dapat mempersempit populasi berdasarkan setting, komorbiditas, perangkat, dan representasi data.")]
    story.append(PageBreak())

    story.extend(section_title("3", "Arsitektur sistem end-to-end", "Arsitektur hybrid menjaga mobile tetap ringan, model mudah diperbarui, dan setiap prediksi dapat dilacak ke versi serta kualitas datanya."))
    story += [ArchitectureDiagram(), Spacer(1, 4 * mm), p("Alur inference sinkron:"), bullet("Mobile mengirim event ke backend utama; foto makanan masuk ke jalur CV assistive dan wajib dikonfirmasi."), bullet("Backend membentuk payload 14 hari atau meneruskan payload tervalidasi ke layanan model."), bullet("Quality gate menghitung coverage. Kegagalan menghasilkan status insufficient_data tanpa probabilitas."), bullet("Feature layer membangun 15 fitur sesuai kontrak dan mengimputasi hanya setelah gate lulus."), bullet("Model logistik menghasilkan logit; Platt calibration memetakan logit ke probabilitas."), bullet("Response memuat model_version, request_id, threshold, faktor kontribusi, peringatan, dan Cache-Control: no-store."), p("Layanan model bersifat stateless dan tidak menyimpan payload. Logging produksi harus menghindari data kesehatan mentah; simpan metrik teknis, hash/pseudonym, versi, dan status quality gate sesuai kebijakan retensi.")]
    story.append(PageBreak())

    story.extend(section_title("4", "Spesifikasi data dan label", "Unit analisis adalah satu window longitudinal per peserta. Satu peserta dapat memiliki beberapa window hanya jika split berbasis participant_id mencegah leakage."))
    rows = [
        ("Modalitas", "Data minimum", "Quality checks"),
        ("Profil", "usia, tinggi, berat, riwayat keluarga, hipertensi", "rentang fisiologis; unknown dipertahankan sebagai missing"),
        ("Aktivitas", "tanggal, wear_hours, langkah, aktivitas sedang, sedentari, pascamakan", "timestamp, duplikat, wear time, nilai mustahil, konsistensi hari"),
        ("Makan", "waktu, karbohidrat, sumber bukti", "hari lengkap/parsial/missing; >=2 makan untuk hari lengkap"),
        ("Minum", "waktu, volume, gula, sumber bukti", "bedakan nol gula dari tidak diketahui; CV tidak menebak gula dari warna"),
        ("Outcome", "HbA1c/FPG/OGTT sesuai protokol dan waktu indeks", "definisi label prespecified, laboratorium terstandar, cegah temporal leakage"),
    ]
    story += [data_table(rows, [29 * mm, 68 * mm, 68 * mm]), Spacer(1, 5 * mm), p("Planned use of data mengikuti empat lapisan:"), bullet("Raw event terenkripsi dan dibatasi retensinya untuk feature reconstruction/audit."), bullet("Feature table berpseudonim digunakan untuk development, calibration, evaluation, dan monitoring."), bullet("Outcome laboratorium disimpan terpisah secara logis dengan kontrol akses lebih ketat."), bullet("Data koreksi pengguna terhadap CV dapat dipakai untuk active learning hanya dengan consent yang sesuai."), callout("Label bukan self-report saja", "Model yang ditujukan mengidentifikasi risiko diabetes harus dikembangkan terhadap outcome laboratorium atau endpoint protokol yang sah. Data sintetis dalam repository hanya menguji engineering.", "warn")]
    story.append(PageBreak())

    story.extend(section_title("5", "Quality gate dan mekanisme abstention", "Data longitudinal yang tidak lengkap dapat menghasilkan false precision. Karena itu, sistem memisahkan keputusan 'boleh menghitung' dari prediksi risiko."))
    story += [GateDiagram(), Spacer(1, 4 * mm), p("Aturan implementasi saat ini:"), bullet("Rentang observasi mencakup sekurangnya 12 hari kalender."), bullet("Sekurangnya 10 hari aktivitas mempunyai wear time >=10 jam dan data langkah."), bullet("Sekurangnya 8 hari memiliki jurnal asupan complete dengan >=2 waktu makan."), bullet("Sekurangnya 8 hari memiliki aktivitas valid dan jurnal lengkap pada tanggal yang sama."), bullet("Sekurangnya 75% dari tinggi, berat, riwayat keluarga, dan hipertensi tersedia."), p("Grade A membutuhkan coverage lebih tinggi; grade B memenuhi minimum; grade C gagal. Nilai minimum adalah hipotesis operasional dan harus diuji terhadap missingness nyata, burden pengguna, serta perubahan performa. Tidak ada probabilitas pada response insufficient_data."), callout("Missing bukan nol", "Hari tanpa minuman berpemanis hanya dapat diberi nilai nol bila jurnal hari itu berstatus complete. Jika status missing, fitur tidak boleh menganggap pengguna tidak mengonsumsi gula.", "info")]
    story.append(PageBreak())

    story.extend(section_title("6", "Feature engineering", "Fitur dipilih agar dapat dihitung deterministik, memiliki makna perilaku, dan tetap sederhana untuk audit MVP."))
    feature_rows = [("Kelompok", "Nama fitur", "Definisi ringkas", "Unit"), *FEATURE_ROWS]
    story += [data_table(feature_rows, [22 * mm, 52 * mm, 71 * mm, 20 * mm]), Spacer(1, 4 * mm), p("Fitur waktu makan dihitung per slot ordinal agar variasi antara sarapan, makan siang, dan makan malam tidak tercampur. Semua definisi harus versioned. Perubahan definisi fitur, timezone, atau window pascamakan adalah perubahan model dan membutuhkan regression test serta evaluasi ulang.")]
    story.append(PageBreak())

    story.extend(section_title("7", "Pendekatan pemodelan", "Baseline menggunakan regresi logistik L2 karena transparan, murah, stabil, dan cocok sebagai benchmark sebelum model temporal yang lebih kompleks."))
    steps = [
        ("1", "Split peserta", "Acak deterministik 70% development, 15% calibration, 15% evaluation berdasarkan participant_id."),
        ("2", "Preprocessing", "Median imputation, mean, dan scale dipelajari hanya dari development split."),
        ("3", "Fitting", "Regresi logistik L2 dipasang pada development split dengan iteratively reweighted least squares."),
        ("4", "Kalibrasi", "Platt calibration dipasang pada logit di calibration split, terpisah dari fitting dan evaluation."),
        ("5", "Operating point", "Threshold dipilih pada calibration split untuk target sensitivitas 0,80, lalu dikunci."),
        ("6", "Evaluasi", "Evaluation split dipakai satu kali untuk AUROC, AP, Brier, confusion metrics, CI, dan subgroup audit."),
    ]
    story += [data_table([("Tahap", "Komponen", "Aturan"), *steps], [16 * mm, 36 * mm, 113 * mm]), Spacer(1, 5 * mm), p("Model kompleks seperti gradient boosting atau temporal transformer hanya menjadi challenger. Ia harus dibandingkan pada split/protokol identik dan menunjukkan peningkatan bermakna pada kalibrasi, net benefit, fairness, serta operasional - bukan AUROC saja."), p("TRIPOD+AI menuntut pelaporan transparan tentang data, metode, evaluasi, fairness, dan keterlibatan pemangku kepentingan [4]. PROBAST+AI digunakan untuk menilai kualitas, risiko bias, dan applicability [5].")]
    story.append(PageBreak())

    story.extend(section_title("8", "Hasil evaluasi engineering", "Hasil berikut berasal dari 2.800 peserta sintetis. Tujuannya adalah membuktikan split, training, kalibrasi, serialization, inference, dan laporan metrik berjalan end-to-end."))
    story += [callout("Jangan tafsirkan sebagai performa klinis", "Kohort sintetis dibangkitkan dari fungsi risiko yang diketahui. AUROC dan sensitivitas di bawah tidak boleh dipakai dalam concept paper sebagai klaim efektivitas pada manusia.", "danger"), Spacer(1, 5 * mm), metric_cards(metrics, intervals), Spacer(1, 6 * mm)]
    confusion = [
        ("", "Outcome positif", "Outcome negatif"),
        ("Screen positif", metrics["true_positive"], metrics["false_positive"]),
        ("Screen negatif", metrics["false_negative"], metrics["true_negative"]),
    ]
    story += [p(f"Evaluation split: n={metrics['n']}; sampled prevalence={metrics['prevalence']:.3f}; threshold={evaluation['operating_point']['threshold']:.4f}."), data_table(confusion, [45 * mm, 60 * mm, 60 * mm]), Spacer(1, 5 * mm), bullet(f"Average precision: {metrics['average_precision']:.3f}; PPV: {metrics['positive_predictive_value']:.3f}; NPV: {metrics['negative_predictive_value']:.3f}."), bullet("Bootstrap CI merefleksikan variasi resampling pada dataset sintetis, bukan transportability atau uncertainty populasi."), bullet("Subgroup audit di artifact evaluation.json adalah smoke test fairness, bukan bukti kesetaraan klinis.")]
    story.append(PageBreak())

    story.extend(section_title("9", "Kalibrasi, threshold, dan interpretasi", "Probabilitas hanya bermakna pada populasi dan prevalensi yang sesuai. Diskriminasi yang baik tidak menjamin kalibrasi."))
    story += [p("Raw logit model dipetakan melalui Platt calibration yang dilatih pada split terpisah. Threshold screen-positive dipilih pada calibration split untuk target sensitivitas 0,80; evaluation split tidak digunakan untuk pemilihan threshold."), bullet("Laporkan calibration-in-the-large, calibration slope, Brier score, dan calibration plot dengan confidence interval."), bullet("Rekalibrasi lokal boleh dilakukan pada calibration cohort baru, tetapi evaluation eksternal tetap harus terpisah."), bullet("PPV/NPV berubah bersama prevalensi; tampilkan nilai sesuai setting deployment."), bullet("Kategori lebih_rendah, meningkat, dan tinggi adalah presentasi operating point, bukan diagnosis."), callout("Makna risk_probability", "Angka adalah estimasi risiko model dalam populasi rujukan. Ia bukan 'persentase kepastian seseorang menderita diabetes' dan tidak meniadakan tes klinis.", "warn"), p("Untuk pilot, pertimbangkan decision-curve analysis dan net benefit pada threshold klinis yang dipilih bersama tenaga kesehatan. Threshold harus diprespesifikasi per intended use dan tidak diubah hanya untuk memperbaiki metrik pasca-hoc.")]
    story.append(PageBreak())

    story.extend(section_title("10", "Explainability dan uncertainty", "Penjelasan harus membantu tindakan dan audit, tanpa mengubah korelasi menjadi kausalitas."))
    story += [p("Karena baseline linear, kontribusi lokal dihitung pada skala log-odds terkalibrasi: standardized feature x coefficient x calibration slope. Tiga kontribusi positif dan tiga negatif terbesar dikembalikan bersama nilai fitur."), bullet("Label faktor menggunakan bahasa netral: 'berkontribusi pada skor', bukan 'menyebabkan diabetes'."), bullet("Fitur data_completeness tidak ditampilkan sebagai faktor perilaku untuk menghindari kebingungan pengguna."), bullet("Unknown diimputasi dari development data dan harus ditandai dalam audit; kelengkapan rendah dicegah oleh quality gate."), bullet("Data quality grade bukan interval ketidakpastian prediksi."), p("Uncertainty produksi sebaiknya memiliki tiga lapis: ketidakpastian sampling model (bootstrap/ensemble), applicability atau out-of-distribution, dan uncertainty data input. Jika perangkat, populasi, atau pola missing berada di luar domain validasi, sistem sebaiknya abstain."), callout("Keterbatasan explainability", "Kontribusi log-odds menjelaskan perilaku model, bukan mekanisme biologis. Penjelasan harus diuji melalui human factors agar tidak menimbulkan rasa bersalah atau reassurance palsu.", "info")]
    story.append(PageBreak())

    story.extend(section_title("11", "Modalitas computer vision makanan", "Computer vision menurunkan burden pencatatan, tetapi satu foto 2D tidak dapat memberi berat dan gula secara andal tanpa informasi tambahan."))
    cv_rows = [
        ("Tahap", "Model/aturan", "Output dan gate"),
        ("Quality", "blur, gelap, framing, food-present", "retake_required bila tidak layak"),
        ("Deteksi/segmentasi", "YOLO-seg atau model sekelas", "mask komponen makanan dan confidence"),
        ("Klasifikasi", "hierarki makanan Indonesia; top-3", "kandidat, bukan label final"),
        ("Porsi", "wadah referensi/depth atau kategori rumah tangga", "rentang gram; tampilkan uncertainty"),
        ("Nutrisi", "database komposisi pangan dan resep", "rentang karbohidrat/gula"),
        ("Human confirmation", "pilihan/koreksi pengguna", "baru menjadi source=cv_confirmed"),
    ]
    story += [data_table(cv_rows, [29 * mm, 60 * mm, 76 * mm]), Spacer(1, 5 * mm), p("MVP yang aman dapat mendeploy risk service tanpa raw-image CV: pengguna memilih makanan, porsi, barcode, atau OCR yang dikonfirmasi. Kontrak contracts/food_cv_openapi.yaml memungkinkan model CV ditambahkan kemudian tanpa mengubah kontrak risk model."), bullet("Gunakan split berdasarkan hidangan/pengguna/lokasi, bukan foto, untuk mencegah near-duplicate leakage."), bullet("Laporkan top-1, top-3, macro-F1, mAP/mIoU, MAE gram, dan error karbohidrat per kelas."), bullet("Teh manis dan teh tawar dapat tampak identik; gula minuman harus berasal dari label, resep, atau konfirmasi."), callout("Acceptance gate CV", "Jangan otomatis menerima kandidat confidence tertinggi. Wajib top-3 atau unknown, konfirmasi pengguna, dan kemampuan koreksi sebelum input nutrisi masuk ke risk engine.", "safe")]
    story.append(PageBreak())

    story.extend(section_title("12", "API, deployment, dan integrasi mobile", "Layanan diimplementasikan sebagai FastAPI stateless dengan artifact JSON portabel dan container non-root."))
    api_rows = [
        ("Endpoint", "Fungsi", "Perilaku keselamatan"),
        ("GET /v1/health", "liveness/readiness + versi", "503 bila artifact gagal dimuat"),
        ("GET /v1/model", "metadata, mode, release gates", "ekspos clinical_use_allowed"),
        ("POST /v1/risk/quality", "quality gate tanpa inference", "mendukung UI progres 14 hari"),
        ("POST /v1/risk/predict", "quality + inference + explanation", "no-store; tidak memberi skor bila gate gagal"),
    ]
    story += [data_table(api_rows, [45 * mm, 55 * mm, 65 * mm]), Spacer(1, 5 * mm), p("Hardening container:"), bullet("Base Python slim, dependensi dipin, proses non-root, filesystem read-only, tmpfs kecil."), bullet("Semua Linux capabilities dibuang dan no-new-privileges diaktifkan."), bullet("API key opsional untuk development; produksi memakai service identity/mTLS di gateway."), bullet("Satu worker per container; scale horizontal di orchestrator agar versi artifact konsisten."), bullet("Healthcheck membaca ready=true dan versi model."), p("Backend Spring Boot memanggil layanan melalui jaringan privat. Mobile tidak seharusnya memanggil risk service secara langsung pada produksi karena autentikasi, consent, rate limit, dan audit tetap berada di backend utama."), callout("Status verifikasi repository", "Unit/contract tests dan HTTP smoke test melalui Uvicorn telah lulus. Dockerfile/Compose tersedia, tetapi image belum dibangun pada workstation ini karena Docker tidak terpasang.", "warn")]
    story.append(PageBreak())

    story.extend(section_title("13", "Privasi, keamanan, dan tata kelola data", "Data aktivitas dan kesehatan adalah data berisiko tinggi. Prinsip minimisasi harus diterapkan sebelum data mencapai model."))
    story += [bullet("Consent granular untuk penggunaan layanan, penelitian, dan active learning; penolakan penelitian tidak memblokir layanan dasar bila tidak diperlukan."), bullet("Pseudonimisasi participant_id; identitas langsung dipisahkan dari feature/outcome store."), bullet("Enkripsi transit dan at-rest, rotasi kunci, least privilege, audit akses, dan retensi terukur."), bullet("Jangan log payload, foto, token, atau nilai risiko pada access log biasa."), bullet("Foto dihapus atau dipertahankan sesuai consent yang eksplisit; metadata EXIF sensitif dihapus."), bullet("Sediakan hak akses, koreksi, penghapusan, portabilitas, dan pencatatan dasar pemrosesan sesuai kebijakan hukum."), p("UU No. 27 Tahun 2022 menjadi rujukan utama pelindungan data pribadi di Indonesia [8]. Implementasi aktual memerlukan penilaian hukum lokal, data protection impact assessment, kontrak prosesor, incident response, dan aturan transfer lintas batas."), p("WHO mengarahkan agar etika dan hak asasi ditempatkan di pusat desain AI kesehatan, termasuk otonomi, keselamatan, transparansi, akuntabilitas, inklusivitas, dan keberlanjutan [7]."), callout("Data minimization", "Risk service tidak memerlukan nama, nomor telepon, alamat, foto mentah, atau hasil laboratorium untuk inference rutin. Kirim hanya payload 14 hari yang telah dipseudonimkan dan diperlukan.", "safe")]
    story.append(PageBreak())

    story.extend(section_title("14", "Monitoring, drift, dan retraining", "Monitoring produksi memisahkan kesehatan layanan, kualitas input, perilaku model, dan outcome tertunda."))
    monitor_rows = [
        ("Lapisan", "Indikator", "Respons"),
        ("Service", "latensi p50/p95, error rate, readiness, versi", "rollback/deploy per SLO"),
        ("Input", "missingness, range, source CV/manual, device mix", "investigasi integrasi; abstain bila OOD"),
        ("Quality", "pass rate, grade, hari tambahan diminta", "perbaiki UX tanpa melonggarkan gate diam-diam"),
        ("Prediction", "distribusi skor/kategori, attribution shift", "alert drift; jangan retrain otomatis"),
        ("Outcome", "AUROC, Brier, calibration, sens/spec/PPV/NPV", "review berkala ketika label tersedia"),
        ("Fairness", "metrik dan calibration per subgroup", "root-cause + mitigasi prespecified"),
    ]
    story += [data_table(monitor_rows, [28 * mm, 68 * mm, 69 * mm]), Spacer(1, 5 * mm), p("Retraining dipicu oleh bukti, bukan jadwal semata. Candidate artifact menjalani pipeline identik, external/silent evaluation, safety review, shadow deployment, dan canary. Model baru tidak menggantikan model aktif sampai release gates ditandatangani."), bullet("Simpan lineage dataset, kode, konfigurasi, seed, checksum, feature contract, dan evaluation report."), bullet("Gunakan champion-challenger; jangan belajar online dari koreksi pengguna tanpa kurasi label."), bullet("Tetapkan rollback berdasarkan versi immutable dan kompatibilitas schema."), p("Prinsip Good Machine Learning Practice menekankan data representatif, independensi test set, evaluasi human-AI team, informasi jelas untuk pengguna, monitoring, dan total product life cycle [6].")]
    story.append(PageBreak())

    story.extend(section_title("15", "Fairness dan human factors", "Fairness adalah persyaratan desain dan evaluasi, bukan satu angka di akhir proyek."))
    story += [p("Subgroup harus ditetapkan berdasarkan risiko ilmiah, intended population, representasi, dan konsultasi komunitas. Contoh: jenis kelamin, kelompok usia, wilayah, tingkat urbanisasi, tipe perangkat, status sosial ekonomi, disabilitas, serta bahasa/food culture."), bullet("Laporkan n dan event count; jangan menarik kesimpulan pada subgroup terlalu kecil."), bullet("Bandingkan calibration, sensitivity, specificity, PPV/NPV, abstention, dan missingness - bukan AUROC saja."), bullet("Analisis apakah burden pencatatan dan quality gate secara tidak proporsional mengecualikan kelompok tertentu."), bullet("Uji UI: pemahaman bukan diagnosis, arti probabilitas, alasan data belum cukup, dan tindakan setelah screen positif/negatif."), bullet("Sediakan jalur gejala/red flag yang selalu mengarahkan ke layanan kesehatan tanpa menunggu 14 hari."), p("TRIPOD+AI memasukkan fairness, evaluasi subgroup, keterlibatan pasien/publik, dan open science dalam pelaporan [4]. FDA juga menekankan kinerja human-AI team dan transparansi kepada audiens yang relevan [6]."), callout("Bahasa hasil", "Gunakan 'risiko meningkat berdasarkan data yang tersedia' dan 'hasil ini bukan diagnosis'. Hindari 'Anda menderita diabetes dengan kemungkinan X%'.", "info")]
    story.append(PageBreak())

    story.extend(section_title("16", "Roadmap validasi dan release gates", "Deployable secara teknis tidak sama dengan siap secara klinis. Setiap fase memiliki exit criteria yang terdokumentasi."))
    roadmap = [
        ("Fase", "Aktivitas", "Exit criteria"),
        ("0 - Engineering", "synthetic cohort, tests, API, container", "reproducible; schema/abstention/security tests lulus"),
        ("1 - Retrospektif internal", "data berlabel lab satu/multi-site", "protokol terkunci; internal validation; calibration/fairness memadai"),
        ("2 - Eksternal", "site/waktu/perangkat berbeda", "performance dan applicability memenuhi acceptance criteria"),
        ("3 - Silent deployment", "prediksi tidak ditampilkan", "data drift, latency, workflow, dan missingness aman"),
        ("4 - Pilot prospektif", "human oversight dan jalur tes", "safety, comprehension, uptake, false pos/neg dapat diterima"),
        ("5 - Scale", "multi-region + post-market monitoring", "governance, incident response, monitoring outcome aktif"),
    ]
    story += [data_table(roadmap, [29 * mm, 62 * mm, 74 * mm]), Spacer(1, 5 * mm), p("Release gates minimum sebelum hasil kesehatan ditampilkan:"), bullet("External validation pada populasi sasaran lulus dengan CI dan calibration yang prespecified."), bullet("Clinical safety, ethics/regulatory, privacy/security, fairness, dan human-factors review selesai."), bullet("Model card, data sheet, intended use, contraindications, monitoring, dan rollback disetujui."), bullet("Pathway konfirmasi tes dan respons terhadap gejala tersedia; artifact production clinical_use_allowed=true hanya diterbitkan melalui release workflow terpisah."), callout("Repository sengaja fail-closed", "Script training selalu menulis clinical_use_allowed=false. Status produksi tidak dapat diaktifkan melalui parameter training biasa.", "safe")]
    story.append(PageBreak())

    story.extend(section_title("17", "Failure modes dan mitigasi", "Analisis kegagalan harus mencakup data, model, interface, dan workflow, bukan hanya exception perangkat lunak."))
    failures = [
        ("Failure mode", "Dampak", "Mitigasi implementasi/protokol"),
        ("Wear time rendah dianggap inaktivitas", "risiko palsu meningkat", "wear-time gate; missing bukan nol; UI progres"),
        ("Jurnal minuman kosong dianggap tanpa gula", "risiko palsu menurun", "intake_log_status complete/partial/missing"),
        ("CV salah mengenali makanan", "fitur asupan bias", "top-3, unknown, user confirmation, correction log"),
        ("Leakage peserta antar split", "metrik optimistis", "participant-level split dan overlap assertion"),
        ("Prevalensi deployment berubah", "probabilitas/PPV tidak tepat", "monitoring calibration dan rekalibrasi terpisah"),
        ("Model demonstrasi terpapar ke pengguna", "misinformasi kesehatan", "clinical_use_allowed=false, warning, release gate"),
        ("Skor rendah memberi reassurance palsu", "tes tertunda", "bahasa non-exclusion dan jalur gejala"),
        ("Artifact korup/tidak kompatibel", "prediction salah/tidak tersedia", "schema/vector validation dan readiness 503"),
        ("Sensitive payload masuk log", "pelanggaran privasi", "no payload logging, redaction, access controls"),
    ]
    story += [data_table(failures, [43 * mm, 45 * mm, 77 * mm]), Spacer(1, 4 * mm), p("Risk register hidup harus memiliki owner, severity, likelihood, detectability, control, verification evidence, residual risk, dan review date. Incident model ditangani seperti insiden keselamatan produk, bukan sekadar bug aplikasi.")]
    story.append(PageBreak())

    story.extend(section_title("18", "Reproducibility dan acceptance checklist", "Setiap hasil yang dapat diklaim harus dapat direproduksi dari dataset snapshot, kode, konfigurasi, dan artifact yang immutable."))
    story += [p("Artefak repository:"), bullet("src/ritmagula - schema, quality gate, feature layer, training, engine, dan API."), bullet("scripts - generator sintetis, training, example payload, smoke test, dan builder PDF."), bullet("artifacts/model.json - parameter model, kalibrasi, threshold, metadata, dan release gates."), bullet("artifacts/evaluation.json - split, metrics, CI, calibration diagnostic, dan subgroup smoke test."), bullet("contracts/food_cv_openapi.yaml - batas integrasi CV assistive."), bullet("Dockerfile + compose.yaml - runtime non-root dan healthcheck."), p("Checklist acceptance engineering:"), bullet("[LULUS] 10 unit/contract tests."), bullet("[LULUS] compileall seluruh source, scripts, dan tests."), bullet("[LULUS] HTTP smoke test menggunakan Uvicorn entrypoint."), bullet("[LULUS] Insufficient data tidak menghasilkan probabilitas."), bullet("[LULUS] Artifact demonstration memiliki clinical_use_allowed=false."), bullet("[BELUM DIVERIFIKASI DI MESIN INI] Docker build/run karena Docker tidak tersedia."), bullet("[BELUM] Data klinis, external validation, prospective pilot, dan regulatory review."), callout("Definisi 'cukup baik' untuk tahap ini", "Solusi cukup baik sebagai reference implementation yang dapat diuji dan dideploy untuk riset/software demo. Solusi belum cukup baik untuk menghasilkan keputusan kesehatan pada manusia.", "warn")]
    story.append(PageBreak())

    story.extend(section_title("19", "Referensi metodologis", "Sumber di bawah menjadi dasar batas diagnosis, kebutuhan lokal, pelaporan prediction model, risk of bias, GMLP, etika, dan privasi."))
    references = [
        "[1] Kementerian Kesehatan RI, BKPK. Hasil Utama Survei Kesehatan Indonesia 2023. <link href='https://www.badankebijakan.kemkes.go.id/daftar-frequently-asked-question-seputar-hasil-utama-ski-2023/hasil-utama-ski-2023/' color='#087E8B'>badankebijakan.kemkes.go.id</link>.",
        "[2] World Health Organization. Diabetes fact sheet. <link href='https://www.who.int/news-room/fact-sheets/detail/diabetes' color='#087E8B'>who.int</link>.",
        "[3] American Diabetes Association Professional Practice Committee. Diagnosis and Classification of Diabetes: Standards of Care in Diabetes - 2026. Diabetes Care 2026;49(Suppl 1):S27. <link href='https://diabetesjournals.org/care/article/49/Supplement_1/S27/163926/2-Diagnosis-and-Classification-of-Diabetes' color='#087E8B'>diabetesjournals.org</link>.",
        "[4] Collins GS, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378. <link href='https://www.bmj.com/content/385/bmj-2023-078378' color='#087E8B'>bmj.com</link>.",
        "[5] Moons KGM, et al. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. BMJ 2025;388:e082505. <link href='https://www.bmj.com/content/388/bmj-2024-082505' color='#087E8B'>bmj.com</link>.",
        "[6] U.S. FDA, Health Canada, MHRA / IMDRF. Good Machine Learning Practice for Medical Device Development: Guiding Principles. <link href='https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles' color='#087E8B'>fda.gov</link>.",
        "[7] World Health Organization. Ethics and governance of artificial intelligence for health. 2021. <link href='https://www.who.int/publications/i/item/9789240037403' color='#087E8B'>who.int</link>.",
        "[8] Republik Indonesia. Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi. <link href='https://www.peraturan.go.id/id/uu-no-27-tahun-2022' color='#087E8B'>peraturan.go.id</link>.",
    ]
    story += [*[p(reference, "reference") for reference in references], Spacer(1, 6 * mm), callout("Tanggal akses", "Seluruh tautan diverifikasi pada 3 Agustus 2026. Standar klinis dan regulasi dapat berubah; review sumber primer wajib dilakukan sebelum setiap release.", "info"), p("Dokumentasi ini adalah metodologi engineering dan riset, bukan nasihat medis atau hukum.", "small")]
    return story


def first_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.circle(181 * mm, 270 * mm, 42 * mm, fill=1, stroke=0)
    canvas.setFillColor(GREEN)
    canvas.circle(194 * mm, 252 * mm, 18 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#2B526B"))
    canvas.rect(0, 0, A4[0], 28 * mm, fill=1, stroke=0)
    canvas.restoreState()


def main() -> None:
    artifact = json.loads((ROOT / "artifacts" / "model.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "artifacts" / "evaluation.json").read_text(encoding="utf-8"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = BaseDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=22 * mm,
        leftMargin=22 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="RitmaGula - Metodologi AI untuk Skrining Risiko Diabetes Tipe 2",
        author="RitmaGula Project",
        subject="Dokumentasi metodologi AI, deployment, validation, dan safety",
        creator="RitmaGula reproducible documentation builder",
    )
    cover_frame = Frame(
        document.leftMargin,
        document.bottomMargin,
        document.width,
        document.height,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="cover",
    )
    body_frame = Frame(
        document.leftMargin,
        document.bottomMargin,
        document.width,
        document.height,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="body",
    )
    document.addPageTemplates(
        [
            PageTemplate(
                id="Cover",
                frames=[cover_frame],
                onPage=first_page,
                autoNextPageTemplate="Body",
            ),
            PageTemplate(id="Body", frames=[body_frame], onPageEnd=page_chrome),
        ]
    )
    document.build(build_story(artifact, evaluation))
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
