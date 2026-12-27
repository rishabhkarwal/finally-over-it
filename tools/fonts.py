# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools"]
# ///
"""install the overlay's two fonts on this Mac: Apple's system font, cut to one weight, with digits of equal width

usage: uv run tools/fonts.py
the game finds fonts by name, only in the system's shared folders, and can't pick a weight
the files are Apple's work: keep them on this Mac
"""

import pathlib

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

SOURCE = "/System/Library/Fonts/SFNS.ttf"
FOLDER = pathlib.Path("/Library/Fonts")


def main() -> None:
    for family, weight, size in (("Climb Text", 500, 17), ("Climb Semibold", 640, 28)):
        font = instancer.instantiateVariableFont(
            TTFont(SOURCE), {"wght": weight, "opsz": size, "wdth": 100, "GRAD": 400}
        )
        glyphs = set(font.getGlyphOrder())
        for table in font["cmap"].tables:
            for code, glyph in table.cmap.items():
                if f"{glyph}.tnum" in glyphs:
                    table.cmap[code] = f"{glyph}.tnum"
        font["name"].names = []
        for number, text in ((1, family), (2, "Regular"), (3, family), (4, family), (6, family.replace(" ", ""))):
            font["name"].setName(text, number, 3, 1, 0x409)
            font["name"].setName(text, number, 1, 0, 0)
        out = FOLDER / f"{family.replace(' ', '')}.ttf"
        font.save(out)
        print(out)


main()
