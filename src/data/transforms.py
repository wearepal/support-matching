from dataclasses import dataclass, field
from functools import partial

import torchvision.transforms as T
import torchvision.transforms.functional as TF

__all__ = ["ImageTformCfg", "random_rot90"]


def random_rot90() -> T.RandomApply:
    return T.RandomApply([partial(TF.rotate, angle=(i * 90)) for i in range(0, 4)])


@dataclass(kw_only=True)
class ImageTformCfg:
    """Transformations of an image, applied in the order of the fields.

    The image is converted to a tensor after the transformations of the PIL image
    (`resize`, `center_crop` and `random_horizontal_flip`) and before the others.
    By default, the image is only normalized with the ImageNet statistics.
    """

    resize: int | None = field(
        default=None, doc="Resize the image so that its smaller edge has this size."
    )
    center_crop: int | None = field(default=None, doc="Crop the centre of the image to this size.")
    random_horizontal_flip: bool = field(
        default=False, doc="Whether to flip the image horizontally at random."
    )
    pad: int | None = field(default=None, doc="Pad the image on all sides by this many pixels.")
    # The defaults are the ImageNet statistics.
    mean: tuple[float, float, float] = field(
        default=(0.485, 0.456, 0.406), doc="Channel-wise mean, for the normalization."
    )
    std: tuple[float, float, float] = field(
        default=(0.229, 0.224, 0.225), doc="Channel-wise standard deviation, for the normalization."
    )

    def build(self) -> T.Compose:
        tforms: list[object] = []
        if self.resize is not None:
            tforms.append(T.Resize(self.resize))
        if self.center_crop is not None:
            tforms.append(T.CenterCrop(self.center_crop))
        if self.random_horizontal_flip:
            tforms.append(T.RandomHorizontalFlip())
        tforms.append(T.ToTensor())
        if self.pad is not None:
            tforms.append(T.Pad(self.pad))
        tforms.append(T.Normalize(mean=self.mean, std=self.std))
        return T.Compose(tforms)
