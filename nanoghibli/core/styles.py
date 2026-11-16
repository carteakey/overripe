"""Styles: what a restyled image (and, for the video workflows, a Veo clip) should look like.

A style is a name, an image prompt and a video prompt. Every image prompt ends with FAITHFUL, the instruction to keep
the source's composition and invent nothing, so a style only has to say what the result should look like.

Choose one with --style NAME, or bring your own with --style-text "..." or --style-file prompt.txt (FAITHFUL is
appended to those too). Stylized images are cached per style (data/cache/stylized/<style slug>/), so switching
styles never returns another style's cached frames.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

FAITHFUL = (
    "Keep the exact same structural composition, objects, and subjects. "
    "Retain the original color palette, contrast, lighting direction, and framing. "
    "Do not add scenery, objects, or effects that are not already visible in the source image. "
    "CRITICAL: You must follow the source image exactly. Do not hallucinate, invent, or add any new elements, objects, "
    "text, or details that are not explicitly present in the original image. Do not fill in any blanks."
)

DEFAULT_VIDEO = (
    "The camera slowly pans across the scene, retaining the exact structural composition of the frames. "
    "Gentle, ambient movement."
)


@dataclass(frozen=True)
class Style:
    name: str
    image: str          # the full image prompt (style + FAITHFUL)
    video: str          # the Veo prompt for the video workflows

    @property
    def slug(self) -> str:
        """Names the style's cache folder: the preset name, or custom-<hash of the prompt>."""
        return self.name


PRESETS = {
    "painterly": Style(
        "painterly",
        "Repaint this image as a hand-painted illustration, with clean, distinct outlines on characters and objects "
        "and a restrained painted texture. " + FAITHFUL,
        "A gentle, cinematic video in a hand-painted illustration style: clean outlines, soft painted texture, "
        "natural light. " + DEFAULT_VIDEO,
    ),
    "watercolor": Style(
        "watercolor",
        "Repaint this image as a loose watercolor painting, with transparent washes, soft edges and a little paper "
        "texture showing through. " + FAITHFUL,
        "A quiet, cinematic video in a loose watercolor style: transparent washes, soft edges. " + DEFAULT_VIDEO,
    ),
    # The project's original look, kept word for word as an example of a fuller style prompt.
    "ghibli-homage": Style(
        "ghibli-homage",
        "Modify this image into a Studio Ghibli homage. "
        "Keep the exact same structural composition, objects, and subjects, but render it in a beautiful, "
        "hand-drawn anime style reminiscent of classic 90s animation. "
        "Retain the original color palette, contrast, lighting direction, and framing. "
        "Use distinct clean character/object outlines and restrained painted texture. "
        "Do not add extra greenery, grass, trees, flowers, pastoral scenery, blue skies, or magical glow unless those "
        "elements are already visible in the source image. "
        "This is strictly an homage to visualize how things would look in that style. "
        "CRITICAL: You must follow the source image exactly. Do not hallucinate, invent, or add any new elements, "
        "objects, text, or details that are not explicitly present in the original image. Do not fill in any blanks.",
        "A cinematic, haunting video in a Studio Ghibli homage style. "
        "Lush, vibrant watercolor backgrounds, distinct clean character/object outlines, and soft, magical lighting. "
        "The camera slowly pans across the scene, retaining the exact structural composition of the frames. "
        "Gentle, ambient movement. Hand-drawn anime style reminiscent of classic 90s animation.",
    ),
}
DEFAULT = "painterly"


def custom(text: str) -> Style:
    """A style from your own words; FAITHFUL is appended, and the cache folder is named by the prompt's hash."""
    text = " ".join(text.split())
    if not text:
        raise ValueError("an empty style prompt")
    image = f"{text.rstrip('.')}. {FAITHFUL}"
    digest = hashlib.sha256(image.encode()).hexdigest()[:8]
    return Style(f"custom-{digest}", image, f"A cinematic video: {text.rstrip('.')}. {DEFAULT_VIDEO}")


def resolve(name: str | None = None, text: str | None = None, file: str | None = None) -> Style:
    """--style-file wins over --style-text, which wins over --style; with none of them, the default preset."""
    if file:
        with open(file, encoding="utf-8") as f:
            return custom(f.read())
    if text:
        return custom(text)
    key = name or DEFAULT
    if key not in PRESETS:
        raise ValueError(f"unknown style {key!r}; presets: {', '.join(sorted(PRESETS))} (or use --style-text / --style-file)")
    return PRESETS[key]


def scene_prompt(style: Style, description: str = "") -> str:
    """The image prompt for one frame, with the scene's one-line description in front when there is one."""
    return f"The scene contains: {description}. {style.image}" if description else style.image
