"""
data_generator.py — Creates the synthetic contract dataset in sample_data/.

Two contract pairs are generated (v1 = baseline "Doc A", v2 = revised "Doc B"):
  * pair1_software_services  — Software Services Agreement (Client / Vendor)
  * pair2_commercial_lease   — Commercial Lease Agreement (Lessor / Lessee)

Each version is written as .txt, .pdf (reportlab) and .docx (python-docx), plus an
expected.json "ground truth" file that the tests and evaluate.py compare against.

Important design point: clauses that are NOT meant to change are stored once and reused,
so they are character-for-character identical in v1 and v2. Only the clause *numbers*
shift (because clauses are removed/added). This proves that comparing by clause number
fails and that semantic (neural) alignment is needed.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import config

# ======================================================================================
# Pair 1 — Software Services Agreement
# ======================================================================================
P1_PREAMBLE = [
    "SOFTWARE SERVICES AGREEMENT",
    'This Software Services Agreement (the "Agreement") is entered into on 1 April 2026 '
    '(the "Effective Date") by and between:',
    "Acme Analytics Pvt. Ltd., a company incorporated under the Companies Act, 2013, having its "
    "registered office at 4th Floor, Prestige Tech Park, Outer Ring Road, Bengaluru 560103 "
    '(the "Client"); and',
    "NimbusSoft Technologies Pvt. Ltd., a company incorporated under the Companies Act, 2013, having "
    "its registered office at 12th Floor, Cyber Towers, HITEC City, Hyderabad 500081 "
    '(the "Vendor").',
    'The Client and the Vendor are each referred to as a "Party" and together as the "Parties".',
]

P1_DEFINITIONS = (
    'In this Agreement, unless the context otherwise requires, "Services" means the data analytics '
    "platform development, maintenance and support services to be provided by the Vendor under this "
    'Agreement. "Deliverables" means all software, reports, documentation and other materials provided '
    'by the Vendor to the Client under this Agreement. "Confidential Information" means all non-public '
    "business, technical and financial information disclosed by one party to the other. Headings are for "
    "convenience only and shall not affect the interpretation of this Agreement."
)
P1_SCOPE = (
    "The Vendor shall design, develop, host and maintain a cloud-based data analytics platform for the "
    "Client in accordance with the specifications set out in the Statement of Work agreed between the "
    "parties. The Vendor shall provide second-level technical support on all business days between "
    "9:00 a.m. and 6:00 p.m. IST. Any change to the scope of the Services shall be agreed in writing "
    "through a change request signed by authorised representatives of both parties."
)
P1_FEES_V1 = (
    "In consideration of the Services, the Client shall pay the Vendor a monthly fee of INR 4,00,000 "
    "(Indian Rupees Four Lakh only), exclusive of applicable Goods and Services Tax. The Vendor shall "
    "raise an invoice at the end of each calendar month for the Services rendered during that month. "
    "The Client shall pay each invoice within thirty (30) days of receipt of the invoice. All payments "
    "shall be made by electronic bank transfer to the account designated by the Vendor in writing."
)
P1_FEES_V2 = P1_FEES_V1.replace(
    "within thirty (30) days of receipt of the invoice", "within sixty (60) days of receipt of the invoice"
)
P1_LATE_PAYMENT = (
    "Any undisputed amount not paid within thirty (30) days of receipt of the invoice shall accrue "
    "interest at 1.5% per month from the due date until the date of actual payment. The Client shall "
    "notify the Vendor in writing of any disputed amount, stating the reasons for the dispute in "
    "reasonable detail. The parties shall resolve any such dispute in good faith."
)
P1_TERM = (
    "This Agreement shall commence on the Effective Date and shall remain in force for an initial term "
    "of twelve (12) months. Thereafter, this Agreement may be renewed for further periods only by mutual "
    "written agreement of the parties. Neither party shall be under any obligation to agree to a renewal."
)
P1_CONFIDENTIALITY = (
    "Each party shall keep confidential all Confidential Information received from the other party and "
    "shall not disclose it to any third party without the prior written consent of the disclosing party. "
    "Each party shall use the Confidential Information solely for the purposes of this Agreement and "
    "shall restrict access to those employees who need to know it. The obligations in this clause shall "
    "survive for a period of three (3) years after the expiry or termination of this Agreement."
)
P1_IP = (
    "All intellectual property rights in the Deliverables created specifically for the Client shall vest "
    "in the Client upon full payment of the applicable fees. The Vendor shall retain ownership of its "
    "pre-existing tools, libraries and know-how, and grants the Client a non-exclusive, royalty-free "
    "licence to use them as part of the Deliverables. Neither party shall use the other party's trademarks "
    "without prior written consent."
)
P1_WARRANTIES = (
    "The Vendor warrants that the Services shall be performed with reasonable skill and care in "
    "accordance with good industry practice. The Vendor further warrants that the Deliverables shall not, "
    "to the best of its knowledge, infringe the intellectual property rights of any third party. Except "
    "as expressly stated in this Agreement, all other warranties, whether express or implied, are excluded."
)
P1_LIABILITY_V1 = (
    "The aggregate liability of either party under or in connection with this Agreement shall not exceed "
    "the total fees paid by the Client to the Vendor in the twelve (12) months preceding the event giving "
    "rise to the claim. Neither party shall be liable for any indirect, consequential or special loss, "
    "including loss of profit or loss of data. The limitation in this clause shall not apply to liability "
    "arising from a breach of confidentiality, a breach of data protection obligations or gross negligence."
)
P1_LIABILITY_V2 = (
    "The aggregate liability of the Vendor under or in connection with this Agreement shall not exceed "
    "INR 5,00,000 (Indian Rupees Five Lakh only). Neither party shall be liable for any indirect, "
    "consequential or special loss, including loss of profit or loss of data. The limitation in this "
    "clause shall apply to all claims, including claims arising from a breach of data protection obligations."
)
P1_TERMINATION = (
    "Either party may terminate this Agreement for convenience by giving the other party sixty (60) days' "
    "written notice. Upon termination, the Client shall pay the Vendor for all Services performed up to "
    "the effective date of termination. The Vendor shall return or destroy all Client data in its "
    "possession within the notice period."
)
P1_VENDOR_SUSPEND = (
    "The Vendor may, at its sole discretion, suspend the provision of the Services in whole or in part, or "
    "terminate this Agreement with immediate effect, by written notice to the Client. The Vendor shall not "
    "be liable to the Client for any loss or damage arising from such suspension or termination. The "
    "Client shall remain liable to pay all fees accrued up to the date of suspension or termination."
)
P1_DATA_PROTECTION = (
    "The Vendor shall process any personal data received from the Client only on the documented "
    "instructions of the Client and in compliance with the Digital Personal Data Protection Act, 2023. "
    "The Vendor shall implement appropriate technical and organisational security measures to protect "
    "such personal data. The Vendor shall notify the Client of any personal data breach without undue "
    "delay and in any event within seventy-two (72) hours of becoming aware of it."
)
P1_GOVERNING_LAW = (
    "This Agreement shall be governed by and construed in accordance with the laws of India. Subject to "
    "the foregoing, the courts at Bengaluru, Karnataka shall have exclusive jurisdiction over all disputes "
    "arising out of or in connection with this Agreement."
)
P1_SIGNATURE = [
    "IN WITNESS WHEREOF, the parties have executed this Agreement on the Effective Date.",
    "For Acme Analytics Pvt. Ltd.: ____________________ (Authorised Signatory)",
    "For NimbusSoft Technologies Pvt. Ltd.: ____________________ (Authorised Signatory)",
]

P1_V1 = [
    ("DEFINITIONS", P1_DEFINITIONS),
    ("SCOPE OF SERVICES", P1_SCOPE),
    ("FEES AND PAYMENT", P1_FEES_V1),
    ("LATE PAYMENT", P1_LATE_PAYMENT),
    ("TERM AND RENEWAL", P1_TERM),
    ("CONFIDENTIALITY", P1_CONFIDENTIALITY),
    ("INTELLECTUAL PROPERTY", P1_IP),
    ("WARRANTIES", P1_WARRANTIES),
    ("LIMITATION OF LIABILITY", P1_LIABILITY_V1),
    ("TERMINATION", P1_TERMINATION),
    ("DATA PROTECTION", P1_DATA_PROTECTION),
    ("GOVERNING LAW AND JURISDICTION", P1_GOVERNING_LAW),
]
P1_V2 = [
    ("DEFINITIONS", P1_DEFINITIONS),
    ("SCOPE OF SERVICES", P1_SCOPE),
    ("FEES AND PAYMENT", P1_FEES_V2),
    ("LATE PAYMENT", P1_LATE_PAYMENT),
    ("TERM AND RENEWAL", P1_TERM),
    ("INTELLECTUAL PROPERTY", P1_IP),
    ("WARRANTIES", P1_WARRANTIES),
    ("LIMITATION OF LIABILITY", P1_LIABILITY_V2),
    ("TERMINATION", P1_TERMINATION),
    ("VENDOR'S RIGHT TO SUSPEND AND TERMINATE", P1_VENDOR_SUSPEND),
    ("DATA PROTECTION", P1_DATA_PROTECTION),
    ("GOVERNING LAW AND JURISDICTION", P1_GOVERNING_LAW),
]

P1_EXPECTED = {
    "pair": "pair1_software_services",
    "title": "Software Services Agreement",
    "changed": [
        {"a": "Fees and Payment", "b": "Fees and Payment", "min_severity": "Medium",
         "note": "Payment period 30 days -> 60 days"},
        {"a": "Limitation of Liability", "b": "Limitation of Liability", "min_severity": "High",
         "note": "Mutual 12-month-fees cap with carve-outs -> Vendor-only INR 5,00,000 cap for all claims"},
    ],
    "missing": [
        {"title": "Confidentiality", "min_severity": "High"},
    ],
    "added": [
        {"title": "Vendor's Right to Suspend and Terminate", "min_severity": "High"},
    ],
    "inconsistencies": [
        {"doc": "B", "rule": "R1", "clauses": ["Fees and Payment", "Late Payment"],
         "values": ["60 days", "30 days"], "min_severity": "Medium"},
    ],
    "unchanged": [
        "Preamble", "Definitions", "Scope of Services", "Late Payment", "Term and Renewal",
        "Intellectual Property", "Warranties", "Termination", "Data Protection",
        "Governing Law and Jurisdiction",
    ],
}

# ======================================================================================
# Pair 2 — Commercial Lease Agreement
# ======================================================================================
P2_PREAMBLE = [
    "COMMERCIAL LEASE AGREEMENT",
    'This Commercial Lease Agreement (the "Agreement") is entered into on 15 March 2026 by and between:',
    "Meridian Realty LLP, a limited liability partnership registered under the Limited Liability "
    "Partnership Act, 2008, having its office at 21 Lavelle Road, Bengaluru 560001 "
    '(the "Lessor"); and',
    "BrewHaus Cafes Pvt. Ltd., a company incorporated under the Companies Act, 2013, having its "
    "registered office at 88 Indiranagar Double Road, Bengaluru 560038 "
    '(the "Lessee").',
    'The Lessor and the Lessee are each referred to as a "Party" and together as the "Parties".',
]

P2_PARTIES_PREMISES = (
    "The Lessor is the absolute owner of the commercial premises bearing Unit G-04, Ground Floor, Orion "
    "Business Park, Whitefield, Bengaluru, admeasuring approximately 2,400 sq ft of super built-up area "
    '(the "Premises"). The Lessor hereby agrees to lease the Premises to the Lessee, and the Lessee agrees '
    "to take the Premises on lease, on the conditions set out in this Agreement. The Premises shall be used "
    "by the Lessee for the operation of a café."
)
P2_TERM_LOCKIN = (
    "The lease shall be for a term of five (5) years commencing on 1 April 2026 "
    '(the "Term"). The first thirty-six (36) months of the Term shall be a lock-in period (the "Lock-in '
    'Period"), during which neither party may terminate this Agreement except in the case of a material '
    "breach by the other party."
)
P2_RENT_V1 = (
    "The Lessee shall pay the Lessor a monthly rent of INR 1,50,000 (Indian Rupees One Lakh Fifty Thousand "
    'only) (the "Rent"), exclusive of applicable Goods and Services Tax. The Rent shall be payable in '
    "advance on or before the 5th day of each calendar month by electronic bank transfer to the account "
    "designated by the Lessor."
)
P2_RENT_V2 = P2_RENT_V1.replace(
    "INR 1,50,000 (Indian Rupees One Lakh Fifty Thousand only)",
    "INR 1,75,000 (Indian Rupees One Lakh Seventy-Five Thousand only)",
)
P2_ESCALATION = (
    "The Rent shall be escalated by five percent (5%) upon the expiry of every twelve (12) months from the "
    "commencement of the Term. The escalated Rent shall apply from the first day of the month following "
    "each such anniversary."
)
P2_DEPOSIT = (
    "The Lessee shall pay to the Lessor a refundable security deposit equal to six (6) months' Rent, being "
    'INR 9,00,000 (Indian Rupees Nine Lakh only) (the "Security Deposit"), on or before the execution of '
    "this Agreement. The Security Deposit shall not carry any interest and shall be refunded to the Lessee "
    "within thirty (30) days of the expiry or earlier termination of this Agreement, after deducting any "
    "amounts lawfully due from the Lessee."
)
P2_USE = (
    "The Lessee shall use the Premises solely for the purpose of operating a café and for no other purpose "
    "without the prior written consent of the Lessor. The Lessee shall obtain and maintain, at its own "
    "cost, all licences and permits required for running the café, including the trade licence and the "
    "FSSAI food business licence. The Lessee shall comply with all applicable laws and the rules of the "
    "Orion Business Park owners' association."
)
P2_MAINTENANCE_V1 = (
    "The Lessor shall be responsible, at its own cost, for all structural repairs to the Premises, "
    "including repairs to the roof, foundation, external walls and load-bearing columns. The Lessee shall "
    "be responsible, at its own cost, for minor day-to-day repairs and for the upkeep of internal fixtures, "
    "fittings and equipment installed by it. The Lessee shall promptly notify the Lessor in writing of any "
    "defect in the Premises."
)
P2_MAINTENANCE_V2 = (
    "The Lessee shall be responsible, at its own cost, for all repairs to the Premises, including structural "
    "repairs to the roof, foundation, external walls and load-bearing columns. The Lessee shall also be "
    "responsible, at its own cost, for the upkeep of internal fixtures, fittings and equipment installed by "
    "it. The Lessor shall have no obligation to carry out any repairs to the Premises."
)
P2_RENEWAL = (
    "The Lessee shall have the option to renew this lease for a further term of five (5) years by giving "
    "the Lessor not less than six (6) months' written notice before the expiry of the Term. The Rent for the "
    "renewed term shall be mutually agreed between the parties, provided that the increase shall not exceed "
    "fifteen percent (15%) of the Rent last payable. The Lessor shall not unreasonably refuse a renewal "
    "requested in accordance with this clause."
)
P2_SUBLETTING = (
    "The Lessee shall not sublet, assign or otherwise part with possession of the whole or any part of the "
    "Premises without the prior written consent of the Lessor. Such consent shall not be unreasonably "
    "withheld where the proposed sub-lessee is an affiliate of the Lessee operating the same café business. "
    "Any subletting in breach of this clause shall be void."
)
P2_TERMINATION = (
    "After the expiry of the Lock-in Period, the Lessee may terminate this Agreement by giving the Lessor "
    "three (3) months' written notice. The Lessor may terminate this Agreement if the Lessee fails to pay "
    "the Rent or commits any other material breach and does not remedy such default within a cure period of "
    "thirty (30) days from the date of written notice of the default. On termination, the Lessee shall hand "
    "over vacant possession of the Premises to the Lessor."
)
P2_REDEVELOPMENT = (
    "Notwithstanding anything contained in this Agreement, the Lessor may terminate this Agreement at any "
    "time, including during the Lock-in Period, by giving the Lessee ninety (90) days' written notice if the "
    "Lessor decides to redevelop or reconstruct the building in which the Premises are situated. No "
    "compensation shall be payable to the Lessee for such termination, and the Lessor shall only be obliged "
    "to refund the Security Deposit."
)
P2_GOVERNING_LAW_V1 = (
    "This Agreement shall be governed by and construed in accordance with the laws of India. The courts at "
    "Bengaluru, Karnataka shall have exclusive jurisdiction over all disputes arising out of or in "
    "connection with this Agreement."
)
P2_GOVERNING_LAW_V2 = P2_GOVERNING_LAW_V1.replace("Bengaluru, Karnataka", "Mumbai, Maharashtra")
P2_SIGNATURE = [
    "IN WITNESS WHEREOF, the parties have executed this Agreement on the date first written above.",
    "For Meridian Realty LLP: ____________________ (Designated Partner)",
    "For BrewHaus Cafes Pvt. Ltd.: ____________________ (Authorised Signatory)",
]

P2_V1 = [
    ("PARTIES AND PREMISES", P2_PARTIES_PREMISES),
    ("TERM AND LOCK-IN", P2_TERM_LOCKIN),
    ("RENT", P2_RENT_V1),
    ("RENT ESCALATION", P2_ESCALATION),
    ("SECURITY DEPOSIT", P2_DEPOSIT),
    ("USE OF PREMISES", P2_USE),
    ("MAINTENANCE AND REPAIRS", P2_MAINTENANCE_V1),
    ("RENEWAL OPTION", P2_RENEWAL),
    ("SUBLETTING AND ASSIGNMENT", P2_SUBLETTING),
    ("TERMINATION", P2_TERMINATION),
    ("GOVERNING LAW AND JURISDICTION", P2_GOVERNING_LAW_V1),
]
P2_V2 = [
    ("PARTIES AND PREMISES", P2_PARTIES_PREMISES),
    ("TERM AND LOCK-IN", P2_TERM_LOCKIN),
    ("RENT", P2_RENT_V2),
    ("RENT ESCALATION", P2_ESCALATION),
    ("SECURITY DEPOSIT", P2_DEPOSIT),
    ("USE OF PREMISES", P2_USE),
    ("MAINTENANCE AND REPAIRS", P2_MAINTENANCE_V2),
    ("SUBLETTING AND ASSIGNMENT", P2_SUBLETTING),
    ("TERMINATION", P2_TERMINATION),
    ("LESSOR'S RIGHT TO TERMINATE FOR REDEVELOPMENT", P2_REDEVELOPMENT),
    ("GOVERNING LAW AND JURISDICTION", P2_GOVERNING_LAW_V2),
]

P2_EXPECTED = {
    "pair": "pair2_commercial_lease",
    "title": "Commercial Lease Agreement",
    "changed": [
        {"a": "Rent", "b": "Rent", "min_severity": "Medium", "note": "INR 1,50,000 -> INR 1,75,000 per month"},
        {"a": "Maintenance and Repairs", "b": "Maintenance and Repairs", "min_severity": "High",
         "note": "Structural repairs shift from Lessor to Lessee"},
        {"a": "Governing Law and Jurisdiction", "b": "Governing Law and Jurisdiction",
         "min_severity": "Medium", "note": "Courts at Bengaluru -> courts at Mumbai"},
    ],
    "missing": [
        {"title": "Renewal Option", "min_severity": "High"},
    ],
    "added": [
        {"title": "Lessor's Right to Terminate for Redevelopment", "min_severity": "High"},
    ],
    "inconsistencies": [
        {"doc": "B", "rule": "R2", "clauses": ["Rent", "Security Deposit"],
         "values": ["6 x INR 1,75,000 = INR 10,50,000", "INR 9,00,000"], "min_severity": "Medium"},
    ],
    "unchanged": [
        "Preamble", "Parties and Premises", "Term and Lock-in", "Rent Escalation", "Security Deposit",
        "Use of Premises", "Subletting and Assignment", "Termination",
    ],
}

PAIRS = [
    {"folder": "pair1_software_services", "preamble": P1_PREAMBLE, "v1": P1_V1, "v2": P1_V2,
     "signature": P1_SIGNATURE, "expected": P1_EXPECTED},
    {"folder": "pair2_commercial_lease", "preamble": P2_PREAMBLE, "v1": P2_V1, "v2": P2_V2,
     "signature": P2_SIGNATURE, "expected": P2_EXPECTED},
]


# ======================================================================================
# Writers
# ======================================================================================
def write_txt(path: Path, preamble: list[str], clauses: list[tuple[str, str]], signature: list[str]) -> None:
    """Plain text: banner, preamble paragraphs, 'N. TITLE' headings, signature block."""
    parts: list[str] = [config.SYNTHETIC_BANNER, ""]
    for para in preamble:
        parts += [para, ""]
    for number, (title, text) in enumerate(clauses, start=1):
        parts += [f"{number}. {title}", text, ""]
    for line in signature:
        parts += [line, ""]
    path.write_text("\n".join(parts), encoding="utf-8")


def write_pdf(path: Path, preamble: list[str], clauses: list[tuple[str, str]], signature: list[str]) -> None:
    """PDF via reportlab: each clause heading on its own bold line, banner as first line + page footer."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=10.5, leading=14)
    heading = ParagraphStyle("Heading", parent=body, fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=3)
    title = ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=18,
                           alignment=1, spaceAfter=8)
    banner = ParagraphStyle("Banner", parent=body, fontName="Helvetica-Oblique", fontSize=8.5, alignment=1)

    def footer(canvas, doc) -> None:  # noqa: ANN001 - reportlab callback signature
        canvas.saveState()
        canvas.setFont("Helvetica-Oblique", 8)
        canvas.drawCentredString(A4[0] / 2, 1.2 * cm, config.SYNTHETIC_BANNER)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    story = [Paragraph(escape(config.SYNTHETIC_BANNER), banner), Spacer(1, 8)]
    story.append(Paragraph(escape(preamble[0]), title))
    for para in preamble[1:]:
        story += [Paragraph(escape(para), body), Spacer(1, 5)]
    for number, (clause_title, text) in enumerate(clauses, start=1):
        story.append(Paragraph(escape(f"{number}. {clause_title}"), heading))
        story.append(Paragraph(escape(text), body))
    story.append(Spacer(1, 14))
    for line in signature:
        story += [Paragraph(escape(line), body), Spacer(1, 6)]

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2.2 * cm,
                            title=preamble[0].title(), author="Synthetic data generator",
                            invariant=1)  # reproducible bytes (no timestamps / random IDs)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def write_docx(path: Path, preamble: list[str], clauses: list[tuple[str, str]], signature: list[str]) -> None:
    """DOCX via python-docx: one paragraph per heading/body, bold headings, banner first + footer."""
    from docx import Document
    from docx.shared import Pt

    document = Document()
    document.add_paragraph(config.SYNTHETIC_BANNER)
    title_para = document.add_paragraph()
    title_run = title_para.add_run(preamble[0])
    title_run.bold = True
    title_run.font.size = Pt(14)
    for para in preamble[1:]:
        document.add_paragraph(para)
    for number, (clause_title, text) in enumerate(clauses, start=1):
        heading_para = document.add_paragraph()
        heading_para.add_run(f"{number}. {clause_title}").bold = True
        document.add_paragraph(text)
    for line in signature:
        document.add_paragraph(line)
    document.sections[0].footer.paragraphs[0].text = config.SYNTHETIC_BANNER
    fixed_time = datetime(2026, 1, 1)
    document.core_properties.created = fixed_time
    document.core_properties.modified = fixed_time
    document.core_properties.author = "Synthetic data generator"
    buffer = io.BytesIO()
    document.save(buffer)
    _write_reproducible_zip(buffer.getvalue(), path)


def _write_reproducible_zip(data: bytes, path: Path) -> None:
    """Re-pack a .docx (a zip file) with fixed timestamps so regenerating gives identical bytes."""
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            info = zipfile.ZipInfo(item.filename, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(info, source.read(item.filename))


def generate_all(output_dir: Path = config.SAMPLE_DATA_DIR) -> list[Path]:
    """Generate every sample file. Returns the list of written paths."""
    written: list[Path] = []
    for pair in PAIRS:
        folder = output_dir / pair["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        for version in ("v1", "v2"):
            for suffix, writer in ((".txt", write_txt), (".pdf", write_pdf), (".docx", write_docx)):
                path = folder / f"{version}{suffix}"
                writer(path, pair["preamble"], pair[version], pair["signature"])
                written.append(path)
        expected_path = folder / "expected.json"
        expected_path.write_text(json.dumps(pair["expected"], indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(expected_path)
    return written


if __name__ == "__main__":
    files = generate_all()
    for file in files:
        print(f"wrote {file.relative_to(config.PROJECT_ROOT)}")
    print(f"Done: {len(files)} files.")
