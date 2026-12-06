from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

NAVY = RGBColor(0x14, 0x2B, 0x4D)
TEAL = RGBColor(0x1F, 0x9E, 0x9A)
DARK = RGBColor(0x22, 0x22, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"


def _fill_text(tf, lines, size, color, bold=False, space_after=0):
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def _band(slide, top, height, color):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, top, slide.part.package.presentation_part.presentation.slide_width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def build_deck(slides, outfile):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    for number, s in enumerate(slides, start=1):
        slide = prs.slides.add_slide(blank)

        # Title band
        band = _band(slide, 0, Inches(1.4), NAVY)
        tf = band.text_frame
        tf.margin_left = Inches(0.6)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        _fill_text(tf, [s.title], 32, WHITE, bold=True)
        tf.paragraphs[0].alignment = 1  # left

        # Key points
        box = slide.shapes.add_textbox(Inches(0.8), Inches(1.9), Inches(11.7), Inches(3.9))
        _fill_text(
            box.text_frame,
            [f"•  {point}" for point in s.key_points],
            22,
            DARK,
            space_after=18,
        )

        # Takeaway bar
        bar = _band(slide, Inches(6.2), Inches(1.0), TEAL)
        tf = bar.text_frame
        tf.margin_left = Inches(0.6)
        tf.margin_right = Inches(0.6)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        _fill_text(tf, [f"Takeaway: {s.takeaway}"], 20, WHITE, bold=True)
        tf.paragraphs[0].alignment = 1

        # Slide number
        num = slide.shapes.add_textbox(Inches(12.3), Inches(7.1), Inches(0.8), Inches(0.3))
        _fill_text(num.text_frame, [str(number)], 12, DARK)

    prs.save(outfile)