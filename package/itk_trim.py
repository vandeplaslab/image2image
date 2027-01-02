"""Leave the ITK modules that image2image never loads out of the packaged app.

image2image uses itk only through image2image_reg, for elastix registration and image conversion. Loading everything
that code touches (ParameterObject, ElastixRegistrationMethod, TransformixFilter, Image, ImageBase and the NumPy
bridge) never loads the ITK modules below, about 340 MB of extensions. The image and transform IO modules and
ITKPyUtils are also unused but kept, because ITK loads those on demand by file type. No kept module depends on a
removed one.

The filter is applied in `image2image.spec` to what PyInstaller collected, because several hooks collect itk. The
registration check of `image2image self-test` runs inside every packaged build and fails if a removed module is needed.
"""

from __future__ import annotations

from pathlib import PurePosixPath

UNUSED_MODULES = frozenset(
    {
        "ITKAnisotropicSmoothing",
        "ITKAntiAlias",
        "ITKBiasCorrection",
        "ITKBinaryMathematicalMorphology",
        "ITKClassifiers",
        "ITKColormap",
        "ITKConnectedComponents",
        "ITKCurvatureFlow",
        "ITKDeconvolution",
        "ITKDistanceMap",
        "ITKEigen",
        "ITKFastMarching",
        "ITKImageCompare",
        "ITKImageFrequency",
        "ITKImageFusion",
        "ITKImageLabel",
        "ITKImageNoise",
        "ITKLabelMap",
        "ITKLabelVoting",
        "ITKLevelSets",
        "ITKMathematicalMorphology",
        "ITKMetricsv4",
        "ITKNarrowBand",
        "ITKOptimizersv4",
        "ITKPDEDeformableRegistration",
        "ITKQuadEdgeMeshFiltering",
        "ITKRegionGrowing",
        "ITKRegistrationMethodsv4",
        "ITKSignedDistanceFunction",
        "ITKSuperPixel",
        "ITKTestKernel",
        "ITKVTK",
        "ITKWatersheds",
    }
)


def is_unused_itk_file(destination: str) -> bool:
    """Return whether a bundled file belongs to an unused ITK module.

    An ITK module `X` consists of the extension `itk/_XPython`, its wrapper `itk/XPython.py`, and in
    `itk/Configuration` the files `XConfig.py` (tells itk that the module exists) and `X_snake_case.py`.

    Parameters
    ----------
    destination
        Path of the file inside the packaged app.
    """
    path = PurePosixPath(destination.replace("\\", "/"))
    if "itk" not in path.parts[:-1]:
        return False
    stem = path.name.split(".")[0].removeprefix("_")
    return any(
        stem.endswith(suffix) and stem.removesuffix(suffix) in UNUSED_MODULES
        for suffix in ("Python", "Config", "_snake_case")
    )
