"""ComfyUI-Loopy-H3: seamless looping video for MiniMax H3 (fl2va).

Port of Loopy (arXiv 2608.23090, WeChatCV/Loopy): anchored looping shift of
the positional embedding turns the DiT's temporal perception into a circle,
so first==last-frame clips loop seamlessly.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
