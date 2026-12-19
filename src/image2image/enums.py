"""Enums."""

import typing as ty
from enum import auto

from image2image_io.enums import ViewType
from napari.utils.misc import StringEnum

ALLOWED_PROJECT_IMPORT_REGISTER_FORMATS = (
    "Any transformation (*.i2r.json *.i2r.toml *.toml);; "
    "Transformation (*.i2r.json);; "
    "Transformation (*.i2r.toml);;"
    "imsmicrolink transformation (*.toml);;"
)
ALLOWED_PROJECT_EXPORT_REGISTER_FORMATS = (
    "Any transformation (*.json *.toml *.xml);; "
    "Transformation (*.i2r.json);; "
    "Transformation (*.i2r.toml);;"
    "MATLAB fusion format (*.xml);;"
)
ALLOWED_PROJECT_VIEWER_FORMATS = (
    "Any projects (*.json *.i2v.json *.i2v.toml);; JSON project (*.i2v.json);; TOML project (*.i2v.toml);;"
)
ALLOWED_PROJECT_CROP_FORMATS = (
    "Any projects (*.i2c.json *.i2c.toml);; JSON project (*.i2c.json);; TOML project (*.i2c.toml);;"
)
ALLOWED_PROJECT_WSIPREP_FORMATS = (
    "Any projects (*.i2wsiprep.json *.i2wsiprep.toml);; "
    "JSON project (*.i2wsiprep.json);; "
    "TOML project (*.i2wsiprep.toml);;"
)
ELASTIX_PROJECT_SUFFIX = ".elastix"
ELASTIX_PROJECT_SUFFIXES = (ELASTIX_PROJECT_SUFFIX, ".wsireg")
ELASTIX_PROJECT_GLOBS = " ".join(f"*{suffix}" for suffix in ELASTIX_PROJECT_SUFFIXES)
ALLOWED_PROJECT_ELASTIX_FORMATS = (
    f"Any projects (*.json *.toml *.i2wsireg.json *.i2wsireg.toml {ELASTIX_PROJECT_GLOBS} *.i2reg *.config.json);; "
    "JSON project (*.json *.i2reg.json);; "
    "TOML project (*.toml *.i2reg.toml);;"
    f"I2Reg project ({ELASTIX_PROJECT_GLOBS} *.i2reg *.config.json);;"
)

ALLOWED_PROJECT_VALIS_FORMATS = (
    "Any projects (*.json *.valis.json *.valis.toml *.valis *.config.json);; "
    "JSON project (*.json *.valis.json);; "
    "TOML project (*.toml *.valis.toml);;"
    "Valis project (*.valis *.config.json);;"
)

ALLOWED_IMAGE_FORMATS = (
    "Any imaging (*.d *.tsf *.tdf *.imzML *.ibd *.sbd *.slx *.data *.metadata.h5 peaks_*.h5 *.npy *.npz *.czi"
    " *.ome.tiff *.tiff *.scn *.tif *.qptiff *.qptiff.raw *.qptiff.intermediate *.svs *.ndpi *.ome.zarr"
    " *.jpg *.jpeg *.png);; "
    "Bruker (*.d *.tsf *.tdf);; "
    "imzML (*.imzML *.ibd);; "
    "SCiLS Lab (*.sbd *.slx);; "
    "ionglow (*.data *.metadata.h5 peaks_*.h5);;"
    "AnnData (*.h5ad);;"
    "Numpy (*.npy *.npz);;"
    "CZI (*.czi);; "
    "TIFF (*.ome.tiff *.tiff *.scn *.tif *.svs *.ndpi *.qptiff *.qptiff.raw *.qptiff.intermediate);; "
    "OME-Zarr (*.ome.zarr);;"
    "JPEG (*.jpg *.jpeg);; "
    "PNG (*.png);;"
)
ALLOWED_IMAGE_FORMATS_WITH_GEOJSON = (
    "Any imaging (*.d *.tsf *.tdf *.imzML *.ibd *.sbd *.slx *.data *.metadata.h5 peaks_*.h5 *.npy *.npz *.czi"
    " *.ome.zarr *.ome.tiff *.tiff *.scn *.tif *.qptiff *.qptiff.raw *.qptiff.intermediate *.svs *.ndpi"
    " *.jpg *.jpeg *.png *.geojson *.json "
    "*.csv *.tsv *.txt *.parquet);; "
    "Bruker (*.d *.tsf *.tdf);; "
    "imzML (*.imzML *.ibd);; "
    "SCiLS Lab (*.sbd *.slx);; "
    "ionglow (*.data *.metadata.h5 peaks_*.h5);;"
    "AnnData (*.h5ad);;"
    "Numpy (*.npy *.npz);;"
    "CZI (*.czi);; "
    "TIFF (*.ome.tiff *.tiff *.scn *.tif *.svs *.ndpi *.qptiff *.qptiff.raw *.qptiff.intermediate);; "
    "OME-Zarr (*.ome.zarr);;"
    "JPEG (*.jpg *.jpeg);; "
    "PNG (*.png);;"
    "GeoJSON (*.geojson *.json);;"
    "Points (*.txt *.tsv *.csv *.parquet);;"
)
ALLOWED_IMAGE_FORMATS_MICROSCOPY_ONLY = (
    "Any microscopy (*.czi *.ome.tiff *.tiff *.scn"
    "*.tif *.qptiff *.qptiff.raw *.qptiff.intermediate *.svs *.ndpi *.jpg"
    " *.jpeg *.png *.geojson *.json);; "
    "CZI (*.czi);; "
    "TIFF (*.ome.tiff *.tiff *.scn *.tif *.svs *.ndpi *.qptiff *.qptiff.raw *.qptiff.intermediate);; "
    "JPEG (*.jpg *.jpeg);; "
    "PNG (*.png);;"
)
ALLOWED_IMAGE_FORMATS_CZI_ONLY = "Any Zeiss CZI (*.czi);;"
ALLOWED_IMAGE_FORMATS_TIFF_ONLY = (
    "Any OME-TIFF (*.ome.tiff *.tiff *.scn *.tif *.svs *.ndpi *.qptiff *.qptiff.raw *.qptiff.intermediate);; "
)
ALLOWED_ELASTIX_FORMATS = (
    "Any imaging (*.czi *.ome.tiff *.tiff *.scn *.tif *.qptiff *.qptiff.raw *.qptiff.intermediate *.svs *.ndpi);; "
    "CZI (*.czi);; "
    "TIFF (*.ome.tiff *.tiff *.scn *.tif *.svs *.ndpi *.qptiff *.qptiff.raw *.qptiff.intermediate);; "
)
ALLOWED_VALIS_FORMATS = (
    "Any imaging (*.czi *.ome.tiff *.tiff *.scn *.tif *.qptiff *.qptiff.raw *.qptiff.intermediate *.svs *.ndpi);; "
    "CZI (*.czi);; "
    "TIFF (*.ome.tiff *.tiff *.scn *.tif *.svs *.ndpi *.qptiff *.qptiff.raw *.qptiff.intermediate);; "
)


class ImageTransformation(StringEnum):
    """Image transformation."""

    EUCLIDEAN = auto()
    SIMILARITY = auto()
    PROJECTIVE = auto()
    AFFINE = auto()


TRANSFORMATION_TRANSLATIONS = {
    ImageTransformation.EUCLIDEAN: "Euclidean",
    ImageTransformation.SIMILARITY: "Similarity",
    ImageTransformation.PROJECTIVE: "Projective",
    ImageTransformation.AFFINE: "Affine",
}


class ViewerOrientation(StringEnum):
    """Viewer orientation."""

    VERTICAL = auto()
    HORIZONTAL = auto()


ORIENTATION_TRANSLATIONS = {
    ViewerOrientation.VERTICAL: "Vertical",
    ViewerOrientation.HORIZONTAL: "Horizontal",
}


VIEW_TYPE_TRANSLATIONS = {
    ViewType.RANDOM: "Random",
    ViewType.OVERLAY: "Overlay",
}


PYRAMID_TO_LEVEL = {
    "-1 (smallest pyramid level)": -1,
    "-2 (second smallest pyramid level)": -2,
    "-3 (third smallest pyramid level)": -3,
    "0 (full resolution image - not recommended)": 0,
}
LEVEL_TO_PYRAMID = {v: k for k, v in PYRAMID_TO_LEVEL.items()}

RegisterFields = ty.Literal["fixed_image", "moving_image", "fixed_points", "moving_points"]
