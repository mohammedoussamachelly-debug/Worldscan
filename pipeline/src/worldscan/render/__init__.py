"""Renderers. All share one signature: ``render(gaussians, camera, background)``."""

from worldscan.render.base import Renderer, RenderOutput
from worldscan.render.reference import render_reference

__all__ = ["RenderOutput", "Renderer", "render_reference"]
