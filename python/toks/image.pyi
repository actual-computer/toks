from os import PathLike
from typing import TypedDict, final

class _ImageInfo(TypedDict):
    size: tuple[int, int]
    grid_thw: tuple[int, int, int]
    n_tokens: int
    shape: tuple[int, ...]

@final
class ImageProcessor:
    @classmethod
    def from_file(cls, path: str | bytes | PathLike[str] | PathLike[bytes], /) -> ImageProcessor: ...
    def inspect(self, data: bytes, /) -> _ImageInfo: ...
    def encode(self, data: bytes, /) -> memoryview: ...
