"""v1.24.04: the user's image prompt is used as written."""
from syne.abilities import image_gen as G


def test_svg_prompt_adds_no_style_or_detail():
    p = G.SVG_PROMPT.format(prompt="seorang tua merokok di sawah")
    assert p.endswith("seorang tua merokok di sawah")
    low = p.lower()
    for word in ("detail", "gradient", "shading", "background", "viewbox"):
        assert word not in low


def test_schema_prompt_is_verbatim():
    props = G.ImageGenAbility().get_schema()["function"]["parameters"]["properties"]
    d = props["prompt"]["description"]
    assert "exactly as the user wrote it" in d
    assert "Do not translate" in d
    assert "explicitly asks" in props["style"]["description"]
