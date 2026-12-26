"""TrueType copies of the figure font, so that matplotlib can embed it as a valid Type 42 font.

The style uses TeX Gyre Heros, an OpenType font with CFF outlines.  With pdf.fonttype = 42 matplotlib embeds such a file
under a TrueType label, which PDF checkers reject ("Mismatch between font type and embedded font file").  The outlines are
converted from cubic to quadratic curves (error below 1/2000 em); advance widths and kerning tables are copied unchanged, so the
layout stays the same.  The copies carry the family name "TeX Gyre Heros TT" and are written to .cache/fonts_ttf/ on first use.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

OLD, NEW = "TeX Gyre Heros", "TeX Gyre Heros TT"
OUT = Path(__file__).resolve().parents[2] / ".cache/fonts_ttf"


def convert(src, dst):
    f = TTFont(src); gs, order = f.getGlyphSet(), f.getGlyphOrder(); glyphs = {}
    for g in order:
        p = TTGlyphPen(gs); gs[g].draw(Cu2QuPen(p, 0.5 * f["head"].unitsPerEm / 1000, reverse_direction=True)); glyphs[g] = p.glyph()
    f["loca"] = newTable("loca"); f["glyf"] = t = newTable("glyf"); t.glyphOrder = order; t.glyphs = glyphs
    del f["CFF "]
    t.compile(f)
    for g in order:                                                    # the left side bearing must equal the glyph's xMin
        t[g].recalcBounds(t); f["hmtx"][g] = (f["hmtx"][g][0], getattr(t[g], "xMin", 0) or 0)
    m = f["maxp"]; m.tableVersion = 0x00010000
    for k in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(m, k, 0)
    m.maxZones = 1
    p = f["post"]; p.formatType = 2.0; p.extraNames = []; p.mapping = {}; p.glyphOrder = order
    for n in f["name"].names:
        s = n.toUnicode()
        if n.nameID in (1, 4, 16):
            n.string = s.replace(OLD, NEW).replace("TeXGyreHeros", "TeXGyreHerosTT")
        elif n.nameID == 6:
            n.string = s.replace("TeXGyreHeros", "TeXGyreHerosTT")
    f.sfntVersion = "\x00\x01\x00\x00"; dst.parent.mkdir(parents=True, exist_ok=True); f.save(dst)


def use_truetype():
    """Register the copies and switch the text and formula fonts to them; Type 42 for PDF and PS output."""
    for w in ("normal", "bold"):
        for s in ("normal", "italic"):
            src = Path(fm.findfont(fm.FontProperties(family=OLD, weight=w, style=s), fallback_to_default=False)); dst = OUT / f"{src.stem}-tt.ttf"
            if not dst.exists():
                convert(src, dst)
            fm.fontManager.addfont(str(dst))
    mpl.rcParams["font.sans-serif"] = [NEW if x == OLD else x for x in mpl.rcParams["font.sans-serif"]]
    for k, v in list(mpl.rcParams.items()):
        if k.startswith("mathtext.") and isinstance(v, str) and v.split(":")[0] == OLD:
            mpl.rcParams[k] = v.replace(OLD, NEW)
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
