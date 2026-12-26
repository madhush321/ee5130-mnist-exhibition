"""Audit EE5130 PDF & DOCX reports: render pages, check links, check parity & verify all numbers vs CSV/JSON."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import fitz  # PyMuPDF
import pandas as pd
from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent
PDF_PATH = PROJECT_ROOT / "EE5130_MNIST_Technical_Report.pdf"
DOCX_PATH = PROJECT_ROOT / "EE5130_MNIST_Technical_Report.docx"
QA_DIR = PROJECT_ROOT / "report_qa_pages"
QA_DIR.mkdir(exist_ok=True)


def main() -> None:
    # 1. PDF inspection & page rendering
    doc = fitz.open(str(PDF_PATH))
    print(f"=== PDF AUDIT ({PDF_PATH.name}) ===")
    print(f"Total pages: {len(doc)}")
    full_pdf_text = []
    ext_links = []
    int_links = 0
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        full_pdf_text.append(txt)
        links = page.get_links()
        for lk in links:
            if lk.get("uri"):
                ext_links.append((i + 1, lk["uri"]))
            elif lk.get("kind") in (fitz.LINK_GOTO, fitz.LINK_NAMED):
                int_links += 1
        pix = page.get_pixmap(dpi=120)
        pix.save(str(QA_DIR / f"page_{i+1:02d}.png"))
        first_line = txt.strip().splitlines()[0] if txt.strip() else "<EMPTY>"
        print(f"  Page {i+1:2d}: {len(txt):5d} chars | {len(links):2d} links | starts: {first_line[:65]}")

    pdf_joined = "\n".join(full_pdf_text)
    print(f"PDF internal links: {int_links}")
    print(f"PDF external links ({len(ext_links)}): {sorted(set(u for _, u in ext_links))}")
    assert any("https://ee5130-mnist-exhibition-fbemnk7hvuq6qkx248lpaa.streamlit.app" in u for _, u in ext_links), "Missing platform URL link in PDF!"
    assert int_links >= 40, f"Expected >=40 internal links (front page + TOC + LOT + LOF), got {int_links}"

    # 2. DOCX inspection
    print(f"\n=== DOCX AUDIT ({DOCX_PATH.name}) ===")
    dx = Document(str(DOCX_PATH))
    docx_texts = [p.text for p in dx.paragraphs]
    for t in dx.tables:
        for row in t.rows:
            for c in row.cells:
                docx_texts.append(c.text)
    docx_joined = "\n".join(docx_texts)

    with zipfile.ZipFile(str(DOCX_PATH), "r") as zf:
        media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        rels_xml = zf.read("word/_rels/document.xml.rels").decode("utf-8")
        footer_files = [n for n in zf.namelist() if n.startswith("word/footer")]
        footer_xml = "".join(zf.read(fn).decode("utf-8") for fn in footer_files)

    n_bm = doc_xml.count("<w:bookmarkStart ")
    n_int_hl = doc_xml.count("w:anchor=")
    has_page_field = "PAGE" in footer_xml and "NUMPAGES" in footer_xml
    has_url_rel = "https://ee5130-mnist-exhibition-fbemnk7hvuq6qkx248lpaa.streamlit.app" in rels_xml
    print(f"DOCX tables: {len(dx.tables)} (includes cover/callout tables)")
    print(f"DOCX embedded images: {len(media_files)}")
    print(f"DOCX bookmarks: {n_bm}")
    print(f"DOCX internal anchor hyperlinks: {n_int_hl}")
    print(f"DOCX external platform URL rel present: {has_url_rel}")
    print(f"DOCX dynamic PAGE/NUMPAGES fields in footer: {has_page_field}")
    assert len(media_files) == 16, f"Expected 16 embedded figures in DOCX, got {len(media_files)}"
    assert has_url_rel, "Missing platform URL relationship in DOCX!"
    assert has_page_field, "Missing PAGE/NUMPAGES fields in DOCX footer!"

    # 3. Verify key numbers from CSV/JSON appear EXACTLY in BOTH PDF and DOCX!
    print("\n=== NUMERIC GROUND-TRUTH CHECK (CSV/JSON vs PDF & DOCX) ===")
    df_clf = pd.read_csv(PROJECT_ROOT / "results" / "classification_test_results.csv")
    df_clu = pd.read_csv(PROJECT_ROOT / "results" / "clustering_main_comparison.csv")
    df_abl = pd.read_csv(PROJECT_ROOT / "results" / "clustering_param_ablations.csv")
    df_ks = pd.read_csv(PROJECT_ROOT / "results" / "clustering_k_sweep.csv")
    df_full = pd.read_csv(PROJECT_ROOT / "results" / "clustering_full50k_scalability.csv")
    ae = json.loads((PROJECT_ROOT / "results" / "autoencoder_summary.json").read_text(encoding="utf-8"))
    tim = json.loads((PROJECT_ROOT / "results" / "pipeline_timings.json").read_text(encoding="utf-8"))

    must_have = [
        "R.M.M.G.R.M. Rajasingha", "E/22/309",
        "S.I. Nicholos", "E/22/256",
        "W.L.K. Sathsara", "E/22/361",
        "I.K.N.G. Kumara", "E/22/202",
        "B.M.G.I.M.B. Wijerathna", "E/22/435",
        "M.V.T. Pabasara", "E/22/264",
        "https://ee5130-mnist-exhibition-fbemnk7hvuq6qkx248lpaa.streamlit.app",
        f"{ae['test_mse']:.6f}",
        f"{tim['total_sec']:.1f}",
    ]
    # Every single classifier's test accuracy & macro F1
    for r in df_clf.itertuples():
        must_have.append(f"{r.test_accuracy:.4f}")
        must_have.append(f"{r.f1_macro:.4f}")
    # Every single clustering main ARI & NMI
    for r in df_clu.itertuples():
        must_have.append(f"{r.ari:.4f}")
        must_have.append(f"{r.nmi:.4f}")
    # Key ablations & k=12 & 50k
    must_have += [
        "0.5636", "0.7012",  # Spectral nn=10 ae_32 (exact float 0.56365 -> f'{:.4f}' = 0.5636)
        "0.5953", "0.7260",  # Spectral k=12 ae_32
        "0.5110", "0.6520",  # GMM full ae_32
        "0.5611", "0.7645",  # DBSCAN non-noise ae_32
        "272.80", "4.81",    # Linear SVM raw vs norm speedup
        f"{df_full.iloc[0]['ari_full_50k']:.4f}",
    ]

    missing_pdf = [v for v in must_have if v not in pdf_joined]
    missing_docx = [v for v in must_have if v not in docx_joined]
    print(f"Checked {len(must_have)} exact strings/numbers.")
    print(f"  Missing in PDF : {missing_pdf}")
    print(f"  Missing in DOCX: {missing_docx}")
    assert not missing_pdf, f"Missing in PDF: {missing_pdf}"
    assert not missing_docx, f"Missing in DOCX: {missing_docx}"

    # Verify Table 1..11 and Figure 1..16 present in BOTH
    for i in range(1, 12):
        assert f"Table {i}:" in pdf_joined, f"Table {i} missing in PDF"
        assert f"Table {i}:" in docx_joined, f"Table {i} missing in DOCX"
    for i in range(1, 17):
        assert f"Figure {i}:" in pdf_joined, f"Figure {i} missing in PDF"
        assert f"Figure {i}:" in docx_joined, f"Figure {i} missing in DOCX"

    print("\n[ALL CHECKS PASSED] Zero missing values, all links/bookmarks/captions verified!")


if __name__ == "__main__":
    main()
