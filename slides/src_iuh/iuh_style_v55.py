"""v55 header redesign (Bobby: v54 header looked plain): smaller logo, thin divider, section chip = blue pill with
yellow number badge + white label; title line on the right.
IUH style (Bobby 2026-12-01): header with the IUH logo, blue footer band, blue accents, on Bobby's own deck
(uploaded 'v47', 40 slides). Assets from the reference deck Nhom009 (logo, footer band, title line). Content unchanged.
Usage: iuh_style.py IN OUT"""
import sys, io, re, os
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches as I, Emu, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
E = 914400
BLUE, LBLUE, YEL = '153898', 'E3EAF7', 'FCB625'
MAP = {'D9692B': BLUE, 'FBE9DD': LBLUE, 'FDECE1': LBLUE, 'F2B48C': '8FA6DB'}
MAP_DARK = {'D9692B': YEL, '1B1F29': BLUE}
CHARTS = {7: ['Picture 6'], 32: ['Picture 14'], 33: ['Picture 18', 'Picture 19', 'Picture 20', 'Picture 21']}
p = Presentation(sys.argv[1]); N = len(p.slides)
def recolor_xml(el, m):
    for c in el.iter(qn('a:srgbClr')):
        v = c.get('val').upper()
        if v in m: c.set('val', m[v])
def recolor_chart(blob):
    im = Image.open(io.BytesIO(blob)); mode = im.mode; a = np.asarray(im.convert('RGBA')).astype(float)
    rgb = a[..., :3]; W = np.array([255., 255, 255])
    out = rgb.copy()
    for o, b in (((217, 105, 43), (21, 56, 152)), ((242, 180, 140), (143, 166, 219))):
        d = np.array(o, float) - W; t = ((rgb - W) @ d) / (d @ d); t = np.clip(t, 0, 1)
        r = np.linalg.norm(rgb - (W + t[..., None] * d), axis=-1); m = (r < 14) & (t > 0.08)
        out[m] = (W + t[..., None] * (np.array(b, float) - W))[m]
    a[..., :3] = out; buf = io.BytesIO(); Image.fromarray(a.astype('uint8'), 'RGBA').save(buf, 'PNG'); buf.seek(0); return buf
def add_pic(s, path, x, y, w, h, back=False, name=None):
    pic = s.shapes.add_picture(path, I(x), I(y), I(w), I(h))
    if name: pic.name = name
    if back:
        tree = s.shapes._spTree; tree.remove(pic._element); tree.insert(2, pic._element)
    return pic
def free(s, x0, y0, x1, y1, skip=()):
    for sh in s.shapes:
        if sh.name in skip or sh.left is None: continue
        a0, b0 = sh.left / E, sh.top / E; a1, b1 = a0 + sh.width / E, b0 + sh.height / E
        if a0 < x1 and a1 > x0 and b0 < y1 and b1 > y0: return False
    return True
report = []
for i, s in enumerate(p.slides, 1):
    dark = i in (1, N)
    recolor_xml(s._element, MAP_DARK if dark else MAP)
    for n in CHARTS.get(i, []):
        pic = [x for x in s.shapes if x.name == n][0]
        _, rid = pic.part.get_or_add_image_part(recolor_chart(pic.image.blob)); pic._element.blipFill.blip.rEmbed = rid
    if dark:
        logos = [x for x in s.shapes if x.shape_type == 13 and x.top / E < 1.2 and x.left / E < 1.5]
        for lg in logos:
            x, y, h = lg.left / E, lg.top / E, lg.height / E
            lg._element.getparent().remove(lg._element)
            add_pic(s, os.path.join(A, 'logo_white.png'), x, y, h * 2500 / 712, h, name='IUH logo')
        continue
    # footer: band + white text, renumbered
    add_pic(s, os.path.join(A, 'footer_band.png'), 0, 7.5 - 13.333 * 90 / 2500, 13.333, 13.333 * 90 / 2500, back=True, name='IUH footer')
    for sh in s.shapes:
        if sh.has_text_frame and sh.top is not None and sh.top / E > 6.85:
            t = sh.text_frame.text
            if 'OCSD' in t or re.search(r'\d+ / \d+', t):
                sh.top = I(7.13)
                for para in sh.text_frame.paragraphs:
                    for r in para.runs:
                        r.text = re.sub(r'\d+ / \d+', f'{i} / {N}', r.text); r.font.color.rgb = RGBColor(255, 255, 255)
    # header: section label becomes a chip; slide title in IUH blue
    labels = []
    for sh in s.shapes:
        if not sh.has_text_frame or sh.top is None: continue
        t = sh.text_frame.text.strip()
        if sh.top / E < 0.55 and sh.left / E < 1.0 and (re.match(r'^\S*\s*\d\d · ', t) or t.isupper()):
            labels.append((sh, t))
        elif 0.55 <= sh.top / E < 0.8 and sh.left / E < 1.0 and sh.width / E > 8:
            for para in sh.text_frame.paragraphs:
                for r in para.runs: r.font.color.rgb = RGBColor.from_string(BLUE)
    LH = 0.42; add_pic(s, os.path.join(A, 'logo_blue.png'), 0.5, 0.14, LH * 2500 / 712, LH, name='IUH logo')
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(2.12), I(0.16), I(2.12), I(0.54)); ln.name = 'IUH divider'
    ln.line.color.rgb = RGBColor.from_string('C9D3EA'); ln.line.width = Pt(1.25)
    for sh, t in labels:
        sh._element.getparent().remove(sh._element)
        m = re.search(r'(\d\d)\s*·\s*(.+)', t)
        num, lab = (m.group(1), m.group(2).strip()) if m else (None, t.strip())
        x = 2.32; H = 0.34; y = 0.18
        w = 0.32 + 0.105 * len(lab) + (0.34 if num else 0)
        pill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(y), I(w), I(H)); pill.name = 'IUH section chip'
        pill.adjustments[0] = 0.5; pill.fill.solid(); pill.fill.fore_color.rgb = RGBColor.from_string(BLUE); pill.line.fill.background(); pill.shadow.inherit = False
        tx = x + 0.14
        if num:
            c = s.shapes.add_shape(MSO_SHAPE.OVAL, I(x + 0.05), I(y + 0.04), I(H - 0.08), I(H - 0.08)); c.name = 'IUH section num'
            c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string(YEL); c.line.fill.background(); c.shadow.inherit = False
            tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            pp = tf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER; r = pp.add_run(); r.text = str(int(num))
            r.font.size = Pt(10); r.font.bold = True; r.font.name = 'Arial'; r.font.color.rgb = RGBColor.from_string(BLUE)
            tx = x + H + 0.04
        tb = s.shapes.add_textbox(I(tx), I(y), I(x + w - tx - 0.08), I(H)); tb.name = 'IUH section label'
        tf = tb.text_frame; tf.margin_left = tf.margin_right = I(0.02); tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = False
        r = tf.paragraphs[0].add_run(); r.text = lab; r.font.size = Pt(10.5); r.font.bold = True; r.font.name = 'Arial'
        r.font.color.rgb = RGBColor(255, 255, 255)
        r._r.get_or_add_rPr().set('spc', '120')
    busy = [x for x in s.shapes if x.top is not None and x.top / E < 0.6 and x.left / E > 6 and x.width / E < 5 and not x.name.startswith('IUH')]
    if not busy:
        add_pic(s, os.path.join(A, 'title_line.png'), 9.25, 0.3, 3.6, 3.6 * 171 / 2500, name='IUH title line')
    else: report.append((i, 'no title line'))
p.save(sys.argv[2])
for r in report: print(r)
print('ok', N)
