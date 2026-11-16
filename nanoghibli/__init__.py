"""nanoghibli: restyle images with Gemini image models, in batch, cached and cost-tracked.

The library is nanoghibli.core (client, model catalog, styles, single-image and Batch API restyling, the shared
stylize_scenes engine, costs) and nanoghibli.video (frame extraction, the director, Veo, assembly). The workflows in
nanoghibli.workflows are built on it; `nanoghibli <workflow> --help` runs one.
"""
__version__ = "3.0.0"
