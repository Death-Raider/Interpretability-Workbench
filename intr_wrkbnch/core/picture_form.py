"""Form fields of the tools that work on language models and on image models: which side a field belongs to, and how the
pictures of an image model are made."""
from __future__ import annotations

from pydantic import BaseModel, Field

KINDS = ("lm", "unet", "dit")
LM, PICTURE = {"on": "lm"}, {"on": "picture"}          # form fields of one side only


def unset(inp, name: str, value):
    """On an image model: the field as given, else `value` (its default there; the model's own default is the language
    models')."""
    return getattr(inp, name) if name in inp.model_fields_set else value


class _PictureIn(BaseModel):
    """How the pictures are made, on an image model."""
    steps: int = Field(0, ge=0, description="denoising steps of each picture (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = the model's own; image transformers: 256)",
                      json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    seed: int = Field(0, ge=0, description="seed of the first picture; picture i uses seed + i", json_schema_extra=PICTURE)
    record: str = Field("", description="denoising steps to look at, e.g. 5,10 or 4-8 (blank = 4 spread over the run)",
                        json_schema_extra=PICTURE)
