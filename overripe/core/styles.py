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
    # The project's original look, kept word for word: restrained, character-forward
    # (on Nano Banana 3 it stylizes subjects while keeping backgrounds grounded/semi-realistic).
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
    # Full-frame Studio Ghibli anime film still: warm, luminous hand-drawn 1990s Miyazaki style
    # where both characters AND the entire background are richly illustrated in watercolor & gouache.
    "ghibli-full": Style(
        "ghibli-full",
        "Transform this entire photo into a warm, luminous 1990s Studio Ghibli anime movie screenshot "
        "(classic Miyazaki film aesthetic). "
        "Both the people AND the entire background — walls, floors, furniture, wood, doors, wall art, "
        "tableware, food, and lighting — must be fully illustrated as hand-drawn 2D animation: "
        "charming hand-drawn anime characters with warm, natural glowing skin tones, expressive eyes, "
        "clean hand-inked outlines, and faithful likenesses, paired with a lush, soft hand-painted "
        "watercolor and gouache anime background with simplified drawn lines, visible painterly brushwork, "
        "and cozy sunlit storybook atmosphere. "
        "Do not hallucinate extra people or unrelated objects.",
        "A warm, luminous 1990s Studio Ghibli 2D anime film scene where both characters and lush gouache-painted "
        "backgrounds move seamlessly together with soft painterly light and gentle ambient motion. " + DEFAULT_VIDEO,
    ),
    # Gamification presets for personal photos, portraits, and environments.
    "pixel-rpg": Style(
        "pixel-rpg",
        "Transform this entire photo into crisp, richly detailed 32-bit era JRPG pixel art "
        "(classic Octopath Traveler / Chrono Trigger / high-craft indie pixel art aesthetic). "
        "Render both subjects and the entire environment on a deliberate, readable pixel grid with clean dark-tinted "
        "pixel outlines, hand-placed dithering, warm atmospheric lighting, and faithful likenesses and proportions. "
        "No blurry anti-aliasing, no UI overlays, and no invented text. " + FAITHFUL,
        "A crisp 32-bit era JRPG pixel-art scene with subtle idle breathing, gentle ambient pixel shimmer, and "
        "faithful pixel-grid motion. " + DEFAULT_VIDEO,
    ),
    "mythic-hades": Style(
        "mythic-hades",
        "Repaint this entire image as dramatic hand-inked mythic action-RPG illustration art "
        "(bold dark comic-ink contour lines, sharp angular cel-shaded shadows, rich jewel-tone highlights, "
        "and painterly brushwork in the visual craft of Supergiant Games' Hades). "
        "Keep every subject's exact likeness, posture, clothing, and setting; do not add UI frames or text. " + FAITHFUL,
        "A dramatic hand-inked mythic action-RPG scene with crisp dark ink contours, rich jewel-tone light, "
        "and subtle atmospheric motion. " + DEFAULT_VIDEO,
    ),
    "cozy-stardew": Style(
        "cozy-stardew",
        "Reimagine this entire image as a warm, charming 16-bit cozy indie RPG scene "
        "(lively storybook pixel-painterly aesthetic with sunlit warm tones, inviting handcrafted textures, "
        "expressive stylized character likenesses, and simplified cozy environmental detail). "
        "No HUD, no text boxes, and no extra people or objects. " + FAITHFUL,
        "A warm, sunlit 16-bit cozy indie RPG scene with gentle breeze and inviting ambient motion. " + DEFAULT_VIDEO,
    ),
    "ps2-cover": Style(
        "ps2-cover",
        "Transform this image into stylized early-2000s PS2-era cel-shaded / painterly action-adventure key art "
        "(clean stylized shading, crisp graphic silhouette contrast, nostalgic console-era atmospheric colour grading, "
        "and expressive hand-painted textures reminiscent of Wind Waker / Shadow of the Colossus / Persona cover art). "
        "No logos, ratings badges, or box-art text. " + FAITHFUL,
        "A stylized early-2000s console-era cel-shaded adventure scene with smooth atmospheric camera drift. " + DEFAULT_VIDEO,
    ),
    "trading-card": Style(
        "trading-card",
        "Repaint this image as full-bleed high-craft fantasy/RPG collectible card illustration art: "
        "richly painted brushwork, crisp focal lighting on the main subject, deep atmospheric separation from the "
        "background, and faithful likeness and wardrobe. Full-bleed artwork only: strictly NO card borders, "
        "NO stat boxes, NO mana symbols, and NO text of any kind. " + FAITHFUL,
        "A full-bleed painterly RPG card illustration with subtle dramatic lighting shimmer and gentle motion. " + DEFAULT_VIDEO,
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
