# Landmark Warp App

The Landmark Warp App aligns one `Moving` image to one `Fixed` image using pairs of landmarks, similar to the
[BigWarp](https://imagej.net/plugins/bigwarp) plugin for Fiji. It extends the [Fiducials App](register.md) with:

- automatic landmark detection, using the fiducial workflow of image2image-reg
- a choice of linear (`affine`, `similarity`) or non-linear (`tps` thin-plate spline, `bspline`) models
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
4. Select the `Model`: a linear model, or a non-linear model if the tissue is deformed. Use the `Preview` to check
   the result.
5. Click on `Save warp...` to save the transformation and the landmarks.
6. (optional) Export the warped image as an OME-TIFF.

## Landmark detection

`Detect landmarks` finds and matches features in both images in the background, using the same detection, matching and
outlier rejection as the fiducial workflow of image2image-reg. Detected landmarks replace the current ones (you will be
asked to confirm if there are any) and can then be edited like any other point.

Detection uses the channel selected in `Detection settings` (RGB images use all three colors) and reads the files from
disk, so it ignores the initial rotation or flip of the moving image. It cannot match a mirrored image; place those
landmarks by hand. The `Generate fiducials...` button of the Fiducials App is not shown, as detection replaces it.

### Detection settings

The `Detection settings` panel holds the detection parameters. When detection fails, the panel opens and the error
message suggests which settings to change. The settings and the selected `Model` are remembered between sessions.

- `Detector` - `sift` (slower, more robust) or `orb` (faster).
- `Matcher` - how features are paired between the images.
    - `ratio` - keep a match only if it is clearly better than the second-best one. `Match ratio` sets how much better;
      higher values keep more, but less reliable, matches.
    - `mutual` - keep a match only if both features are each other's best match. Often finds more matches between
      images that look different.
- `Selection` - `neighborhood` keeps matches that agree with their neighbors and tolerates local deformation; `ransac`
  keeps matches that agree with one global linear transform.
- `Fixed channel` and `Moving channel` - the channel of each image used for detection. Pick channels that show the
  same structures, for example DAPI in both images. The choice is reselected for other images that have a channel with
  the same name.
- `Fixed preprocessing` and `Moving preprocessing` - how each image is converted to grayscale: `intensity` (as is),
  `invert` (for example to match a brightfield image with a fluorescence image) or `hematoxylin` (the nuclear stain of
  RGB H&E images).
- `Resolution` - longest side of the downsampled images used for detection. Higher values find finer features but are
  slower.
- `Max features` - maximum number of features detected in each image.
- `RANSAC threshold` - largest distance for a match to agree with the linear transform. Increase it for deformed
  tissue.
- `Min matches` - minimum number of matches that must agree with the linear transform.
- `Max landmarks` - maximum number of landmark pairs. Pairs are spread over the image when more are found.

| Error | What to try |
| --- | --- |
| Too few usable keypoints | Higher `Resolution`, more `Max features`, a different channel or preprocessing |
| Too few candidate matches | Channels that show the same structures, similar-looking preprocessing for both images, `mutual` matcher or higher `Match ratio`, lower `Min matches` |
| Too few matches supported the linear fit | Larger `RANSAC threshold`, lower `Min matches`, `ransac` selection |
| Insufficient spatial coverage | Higher `Resolution`, more `Max features` |

!!! note "Multi-scene files"
    Detection and warped export do not support individual scenes of multi-scene files (for example CZI) yet. Convert the
    scene to OME-TIFF first, for example in the [Convert App](convert.md).

## Models

Select one `Model`. The transformation is refitted after every landmark change.

- `affine (linear)` - translation, rotation, scaling and shearing. Needs at least **3** pairs.
- `similarity (linear)` - translation, rotation and uniform scaling only. Useful when there are few landmarks.
- `tps (non-linear)` - an affine transformation plus a thin-plate spline. It passes (almost) exactly through every
  landmark and needs at least **3** pairs.
- `bspline (non-linear)` - an affine transformation plus a smooth B-spline grid. It needs at least **24** pairs spread
  over the image.

All pairs are used for fitting, without outlier rejection, so a single misplaced landmark can bend the result. With too
few pairs for a non-linear model, only its affine part is used and a warning is shown. A warning is also shown when the
non-linear correction folds the image or extrapolates strongly away from the landmarks.

!!! note "Residuals"
    `Landmark residual (moving px)` shows the mean and largest distance between each moving landmark and its fixed
    landmark mapped through the transformation, and the index of the worst pair. The `Show fiducials table...` dialog
    lists the residual of every pair. A thin-plate spline fits the landmarks almost exactly, so small residuals do not
    mean that the alignment is accurate between the landmarks. Check the preview.

## Preview

Once there are at least 3 landmark pairs, the registered moving image is shown on top of the `Fixed` view and updated
after every change. Turn it on or off with the `Show moving image in fixed view` checkbox under `Preview`, or press
++v++. Press ++e++ and ++q++ to change its opacity.

The text under the checkbox says what the preview shows:

- with a linear model, the moving image overlaid at full resolution, like in the Fiducials App
- with a non-linear model, a warped copy at reduced resolution. Exported images use full resolution.
- while a landmark has no pair, the last complete fit

Point prediction and view synchronization use the linear part of the transformation only.

## Saving and exporting

- `Save warp...` saves two files next to each other:
    - `<name>.transform.json` - the full transformation, including the nonlinear part. It can be loaded with
      `FiducialTransform.load` from image2image-reg.
    - `<name>.landmarks.csv` - the landmark pairs, in pixel coordinates, with their residuals.
- `Load landmarks...` loads landmarks from a CSV saved by this app or by the fiducial workflow of image2image-reg.
- `Export project...` saves an image2image project (`.i2r.json`) that can be used in the other apps. This format only
  stores the **linear** part of the transformation, so you will be warned when a nonlinear model is selected. The
  linear part is the same as in the preview and in `Save warp...`.
- `Export transformed image...` writes the moving image, warped with the full transformation, as a tiled OME-TIFF in
  the `Fixed` image grid. It runs in the background and keeps the original data type.

Both `Load landmarks` and `Save warp` are also available in the `File` menu.
