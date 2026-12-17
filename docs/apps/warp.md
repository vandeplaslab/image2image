# Landmark Warp App

The Landmark Warp App aligns one `Moving` image to one `Fixed` image using pairs of landmarks, similar to the
[BigWarp](https://imagej.net/plugins/bigwarp) plugin for Fiji. It extends the [Fiducials App](register.md) with:

- automatic landmark detection, using the fiducial workflow of image2image-reg
- a choice of linear model (`affine` or `similarity`)
- an optional nonlinear correction (`tps` thin-plate spline or `bspline`)
- the residual of every landmark pair, refreshed after each edit
- a live preview of the warped moving image in the `Fixed` view

Launch it with `i2i --tool warp`, from the launcher or from the `Apps` menu of any other app.

!!! warning "Experimental"
    This app is new. Check the results carefully before using them in downstream analysis.

## Simplified workflow

1. Load the `Fixed` and `Moving` images, as in the [Fiducials App](register.md).
2. Click on `Detect landmarks` to find matching landmarks automatically, or place them by hand. Pairs are matched by
   their order: the first fixed point belongs to the first moving point, and so on.
3. Review the landmarks. Move, add or remove them until the residuals and the preview look right. The transformation
   is refitted after every change.
4. Select the `Linear model` and, if the tissue is deformed, a `Nonlinear model`.
5. Click on `Save warp...` to save the transformation and the landmarks.
6. (optional) Export the warped image as an OME-TIFF.

## Landmark detection

`Detect landmarks` finds and matches features in both images in the background, using the same detection, matching and
outlier rejection as the fiducial workflow of image2image-reg. Detected landmarks replace the current ones (you will be
asked to confirm if there are any) and can then be edited like any other point.

- `Detection` - feature detector (`sift` or `orb`) and the maximum number of landmark pairs. Pairs are spread over the
  image when more are found.
- Detection uses the first channel (or the RGB image) and reads the files from disk, so it ignores channel selection
  and the initial rotation or flip of the moving image.

!!! note "Multi-scene files"
    Detection and warped export do not support individual scenes of multi-scene files (for example CZI) yet. Convert the
    scene to OME-TIFF first, for example in the [Convert App](convert.md).

## Models

- `Linear model`
    - `affine` - translation, rotation, scaling and shearing. Needs at least **3** pairs.
    - `similarity` - translation, rotation and uniform scaling only. Useful when there are few landmarks.
- `Nonlinear model` - applied on top of the linear model.
    - `none` - linear model only.
    - `tps` - thin-plate spline. It passes (almost) exactly through every landmark and needs at least **3** pairs.
    - `bspline` - a smooth B-spline grid. It needs at least **24** pairs spread over the image.

All pairs are used for fitting, without outlier rejection, so a single misplaced landmark can bend the result. With too
few pairs for the selected nonlinear model, the linear model is used and a warning is shown. A warning is also shown
when the nonlinear correction folds the image or extrapolates strongly away from the landmarks.

!!! note "Residuals"
    `Landmark residual (moving px)` shows the mean and largest distance between each moving landmark and its fixed
    landmark mapped through the transformation, and the index of the worst pair. The `Show fiducials table...` dialog
    lists the residual of every pair. A thin-plate spline fits the landmarks almost exactly, so small residuals do not
    mean that the alignment is accurate between the landmarks. Check the preview.

## Preview

With a linear model, the moving image is overlaid on the `Fixed` view like in the Fiducials App. With a nonlinear model,
a low-resolution warped copy of the moving image is shown instead and updated after every change.

Point prediction and view synchronization use the linear part of the transformation only.

## Saving and exporting

- `Save warp...` saves two files next to each other:
    - `<name>.transform.json` - the full transformation, including the nonlinear part. It can be loaded with
      `FiducialTransform.load` from image2image-reg.
    - `<name>.landmarks.csv` - the landmark pairs, in pixel coordinates, with their residuals.
- `Load landmarks...` loads landmarks from a CSV saved by this app or by the fiducial workflow of image2image-reg.
- `Export project...` saves an image2image project (`.i2r.json`) that can be used in the other apps. This format only
  stores the **linear** part of the transformation, so you will be warned when a nonlinear model is selected. The
  linear matrix is recomputed from the landmarks, so it can differ slightly from the one shown in the preview.
- `Export transformed image...` writes the moving image, warped with the full transformation, as a tiled OME-TIFF in
  the `Fixed` image grid. It runs in the background and keeps the original data type.

Both `Load landmarks` and `Save warp` are also available in the `File` menu.
