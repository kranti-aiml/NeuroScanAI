"""Downloadable PDF report."""
from datetime import datetime

from fpdf import FPDF

DISCLAIMER = (
    "NeuroScan AI is an educational and research prototype, not a medical diagnostic device. "
    "This output is not a diagnosis and must not be used to make treatment decisions. "
    "Only qualified medical professionals can interpret MRI scans and diagnose brain tumors."
)


def make_report(image, heatmap, label, probs, names):
    pdf = FPDF()
    pdf.add_page()

    def line(text, size=11, style=""):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")

    line("NeuroScan AI - Educational MRI Analysis Report", 16, "B")
    line(f"Generated: {datetime.now():%d %b %Y, %H:%M}")
    line(f"Predicted category: {label}", 13, "B")
    line(f"Model confidence: {probs.max():.1%}")
    for name, p in zip(names, probs):
        line(f"  {name}: {p:.1%}")

    line("Left: uploaded MRI. Right: Grad-CAM (areas that influenced the model).")
    y = pdf.get_y() + 2
    pdf.image(image.convert("RGB"), x=10, y=y, w=92, h=92, keep_aspect_ratio=True)
    pdf.image(heatmap, x=108, y=y, w=92, h=92, keep_aspect_ratio=True)
    pdf.set_y(y + 98)
    line("Grad-CAM is not a tumor outline or segmentation.", 10, "I")
    line(DISCLAIMER, 10, "B")
    return bytes(pdf.output())
