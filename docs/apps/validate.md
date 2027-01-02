# Registration Validation and Deformation Analysis

Validate compares aligned images or imported registrations using independent landmarks, corresponding region masks, and local deformation
diagnostics. A study holds any number of images, and any two different images can be compared. Each pair keeps separate
annotations, registrations, and results. Open **Validate App** from the launcher, or run:

```bash
i2i --tool validate
i2i --tool validate --project_dir comparison.i2validate.json
```

Register's **Tools > Validate registration...** saves a frozen registration snapshot before opening Validate.
Completed Elastix projects have a **Validate...** action in Runner. Validation does not refit registrations or rewrite
their settings. Valis, 3D images, and external transform formats are not supported.

## Set up a comparison

1. Use **Load images...** in **Inputs**, or drop files on the window, to load every image of the study at once. No
   registration project is needed for images that are already aligned in the same physical coordinate space.
   To organize the list, select images, choose **Set group...** and enter a name such as `Slide 1`. Groups are labels
   only and do not affect which images can be paired. Click a column header to sort the images by name, group, spacing,
   or size.
2. Add registrations with **Add fiducial registration (.i2r)...** or **Add image2image-reg project...**, below
   **Load images...**. Their images are loaded and their image pairs are listed with them. A Register export must contain
   one fixed image and one moving image. A completed Elastix project adds every registration path, including paths to
   different fixed images; duplicates and failed paths are reported. Native image paths, calibration, and reader settings
   must agree with images already loaded. When a pair has several registrations, choose one under **Registration**.

   To compare other images, choose them in the **Fixed** and **Moving** cards, then use **Add pair**. Loading images does
   not create pairs. An image can be fixed in one pair and moving in another, for example when serial sections are
   registered to each other and every section has its own registered modalities. An image cannot be compared with itself.

   Select a row of **Image pairs** to open that pair with its own annotations, results, and viewer settings. Click a
   column header to sort the pairs. **Remove pair** removes the selected pair and keeps its images. It asks first if
   annotations, registrations, or results would be lost. The **Status** column states how a pair is compared:

   - **Registered**: through an imported registration, which applies only to its own pair and direction.
   - **Already aligned**: directly in calibrated physical space. This is an assumption; check it in the viewers.
   - **No registration**: one of the images needs a registration to be aligned, but none is stored for this pair. Add one,
     or choose **Compare as aligned** if the two images already match.

   **Swap fixed and moving** also swaps landmarks and masks and clears the results of the pair. Registered pairs keep the
   direction of their registration. If a registration is added to a pair listed the other way round, that pair is turned
   to match it. Two images registered in both directions are listed once per direction, each with its own annotations and
   results. Adding a pair that is already listed in reverse opens it in its existing direction.
   Swapping ends running localization trials, keeping the completed ones, and discards a running landmark detection.
3. Choose the image channels to display. Fixed and moving viewers are stacked vertically with resizable panels.
   RGB images offer **RGB**, **R**, **G**, and **B** display choices; new RGB imports start in full color.
   Their image toolbars open layer controls for contrast, gamma, opacity, and colormap. Display adjustments do not
   change measurements. Saved registration calibration takes precedence; otherwise confirm the X/Y spacing and origin
   before loading. Calibration source and confirmation are retained in the saved study and reports.
   The edit icon above the image list updates the spacing and origin of the selected image. The change applies to every
   pair using it, annotations stay attached to the same native pixels, and imported transforms are expressed in the
   updated coordinate system. The delete icon removes the selected images and their pairs without deleting source files.
   Validate first lists the pairs whose annotations or results would be lost.
4. In **Analysis**, the requested analysis downsample applies to the selected pair's diagnostic images, masks, and deformation maps;
   a four-million-pixel cap limits the common fixed-image grid. Landmark calculations use native physical coordinates.
   Native RGB/channel display is independent of the saved scalar analysis channel used for magenta/green overlap
   diagnostics and exported figures. Changing native display does not invalidate numerical results.
5. Save the study as `.i2validate.json` to retain annotations, exclusions, mask geometry, candidates, and settings.
   Older studies open with the same pairs, with their images grouped as `Fixed` and `Moving`. Studies saved now cannot be
   opened by earlier versions of the app. Every listed pair is stored, including pairs without annotations.
   Changed or missing inputs are reported when reopening. Re-add a changed candidate to accept its new definition.

## Independent landmarks

In **Landmarks**, choose **Add pair**, click the fixed image, then the corresponding location in the moving image.
Enable **Edit landmarks in the viewers** to drag existing markers, or edit coordinates in the table. The image layer
is selected for image controls by default, and is restored after adding a pair. Selecting a row focuses its location.
**Link physical view centers and zoom** keeps both viewers on the same physical region and magnification. Disable it
for independent navigation while annotating images in different native frames. Uncheck **Use** to exclude a pair;
use **Note** to explain the exclusion.
Native viewers use lazy image pyramids, retaining the full-resolution level for zooming. Large images without stored
pyramids receive lazy display levels. The analysis downsample does not reduce native viewer detail. Coordinates,
image layers, landmarks, and scalebars use `um`, including images with different X/Y spacing and nonzero origins.

CSV imports use these columns:

```csv
id,fixed_x,fixed_y,moving_x,moving_y
landmark-1,120,240,122,238
landmark-2,310,170,307,174
```

Select `px` for coordinates in each image's native pixel grid, or `um` for physical coordinates. X is the column axis,
Y is the row axis, and pixel coordinate zero is the center of the first pixel. The table and views always use `um`.
CSV export includes all coordinates and the names of both images. A file that names them in the opposite order can be
imported with its fixed and moving coordinates exchanged, and a file that names other images is rejected; remove both name
columns to import it anyway. Exclusions and notes are retained in the session and full report.

Validation evaluates the fixed-to-moving map `G` and reports `G(fixed) - moving` in the **moving physical frame**.
For image-only comparisons, `G` is the identity mapping: residuals are the direct differences between the calibrated
landmark coordinates. Validation landmarks are not used to fit a transform. All distance summaries, region overlap,
coverage and identity-map diagnostics can be calculated directly. Original fitting residuals and historical registration
deformation are unavailable without the original registration; an identity Jacobian is not evidence of no past deformation.
Each row includes X/Y residuals and Euclidean distance. Summaries include count, mean, median, RMS, 95th percentile,
and maximum. The evaluated count and eligible count remain visible when a transform cannot evaluate every landmark.

Known fitting points are never automatically copied into validation. Reuse of a fitting landmark from any candidate
excludes that landmark from the shared validation set. Otherwise, independence is user-declared: the application cannot
know whether an externally supplied point was previously used to tune a registration. Landmark errors describe sampled
locations and are not interpolated into a claim of accuracy across unmeasured tissue.

The **Validation errors** view includes a visible legend and summary beside the image. Point colors encode positional
error in `um`, with a numeric colorbar shared across registration candidates for the current pair. Cyan arrows run
from observed moving landmarks to their predicted positions at actual physical length. Optional point labels show
each landmark ID and error. The native moving image provides context; its intensity is not an error measurement.
The legend explains missing or excluded evidence, and zero error remains distinct from an unavailable measurement.

Landmarks belong to one pair. When another pair has points on one of the current images, **Reuse points...** in
**Landmarks** shows them one at a time in the shared image, and you click only the counterpart in the other image.
Press **S** to skip a point or **Esc** to stop; the remaining points can be reused later. A reused point keeps its ID and
note, so the same feature can be followed across pairs. Automatic and excluded points are not offered. Existing bounds and
known-fitting exclusions continue to apply, and the points of the other pair are not changed.

Register's existing aggregate value is labeled **Fitting error - root-sum-square**. Its numerical definition is unchanged.
It grows with the number of fitted landmarks and is not independent validation accuracy. Validate reports fitting
statistics separately, in its common moving physical frame. Elastix projects without original fitting landmarks show
that evidence as unavailable.

## Corresponding masks

The **Region overlap (optional)** tab evaluates how well corresponding anatomical segmentations overlap after
registration. It is optional evidence alongside landmarks, rather than a required registration step.
Load a fixed and moving binary or integer-label mask. Confirm each mask's pixel spacing and origin in `um`.
Masks matching the native image shape default to that image's geometry. Select corresponding anatomical labels in the
table; matching positive IDs detected in a sampled preview are proposed automatically. Add small regions or unmatched IDs
explicitly. Label zero is background. This version loads masks; it does not create segmentations.
Mask overlays appear on the native viewers while this tab is selected. A missing second mask disables overlap scores
while allowing landmark, fitting, and deformation measurements to run.

The moving mask is sampled onto the shared fixed grid using nearest-neighbor interpolation. Dice, IoU, and areas are
reported per label correspondence. Both-empty regions are unavailable; one-empty regions score zero. A coarse grid can
miss small regions. Moving content outside the fixed analysis field is clipped, and source-field coverage is reported.
The fixed, moving, and joint mask coverage fractions identify incomplete mask fields of view.
Choose a finer analysis grid when evaluating small structures.

## Deformation maps

The signed Jacobian is the determinant of the derivative of the complete **fixed-to-moving** map in physical units.
For positive determinants, the **moving-to-fixed area ratio** is its reciprocal:

- Ratio 1, or log2 ratio 0: unchanged local area.
- Positive log2 ratio: local expansion when mapping moving tissue into fixed space.
- Negative log2 ratio: local compression in that direction.
- Nonpositive Jacobian: orientation reversal or singularity. This can include intentional reflections and is not
  automatically classified as tissue folding.

Maps include global affine scaling, not just the nonlinear residual. Derivative boundaries, non-finite results, and
regions without source coverage are unavailable. Sampling resolution limits the spatial detail that can be diagnosed.
These maps describe the registration deformation and do not by themselves establish biological deformation.

## Analysis and export

**Analyze all**, at the top of **Analysis**, evaluates pairs sequentially in the background and records pair failures
separately. It skips pairs without a registration, landmarks, or masks, and pairs whose status is **No registration**. Use **Cancel** beside it to stop a run. Editing evidence invalidates that
pair's results; results for other pairs remain available. If the open pair was skipped, a measured pair is opened.

Choose the pair to view with **Image pair**, at the top of **Landmarks**, **Region overlap (optional)** and **Analysis**, or
step through the pairs with the arrows beside it. **Landmarks** offers every pair listed in **Inputs**. The other two tabs
offer the open pair and the pairs that have registrations, landmarks, masks, or results. The list shows which pairs were
analyzed, failed, or have no registration. Switching pairs restores their annotations and results.

**Analysis** separates independent landmark accuracy, original fitting residuals, optional region overlap, and deformation
statistics. Only images, plots, tables and columns with values are shown; **Not measured** lists the others with the
evidence they need. The **Nonpositive Jacobian** map is offered only if such values exist. Pairs compared as already aligned
have no fitting or deformation results. Before an analysis, the viewers keep showing the native images.
Registrations without validation landmarks can still
show fitting statistics and deformation; fitting residuals are not independent accuracy. Use the candidate and map
selectors to inspect image overlap, point residuals, mask disagreements, signed Jacobians, and area change.
Residual distances use the moving physical frame in `um`. No universal pass/fail threshold is applied.
Help bubbles beside the map selector, measurement tables, and downsample control explain interpretation and unavailable evidence.

**Export report...**, at the bottom of **Analysis**, creates a new directory containing:

- A self-contained `report.html` with an overview tab and one tab per image pair. Each pair opens with its landmark
  error, followed by a table of what was measured, maps beside their measurements, input calibration, and settings.
  On the landmark map, switch the background image, change the arrow length, or select a landmark to highlight it in
  the table and direction plot. Methods are explained under **How this is measured**, and in an appendix when printed.
- A paginated `report.pdf` with the same measurements and figures as one continuous document: every image pair in turn,
  then an appendix with the methods.
- Combined `summary.csv`, `landmarks.csv`, and `masks.csv`, with pair identifiers and the names of both images.
- `results.json` and a copy of the versioned validation study, including pair failures.
- A subdirectory per analyzed pair containing its HTML and PDF reports, candidate PNG figures, and compressed NPZ
  numerical maps.

**Include source directory paths in reports** is off by default. Source references then retain filenames without
directory components throughout HTML, PDF, JSON, CSV, and figure labels, including paths in notes and failure messages.
Generated links and numerical map references remain relative to the report directory. The live study is unchanged;
the exported study copy contains filenames, numbered where they repeat, and needs its source files located again before reuse. Filenames,
annotations, and image content remain visible, so this option does not anonymize the underlying data.
Enable the checkbox when full source paths are needed for provenance or reopening the exported study.
The Python export functions accept `include_paths=False` for the same omission; their default preserves full paths.

Measurements remain separate for each image pair; errors are not pooled across pairs.
Unused pairs are left out of the report.

NPZ arrays use YX indexing. `spacing_xy_um` and `origin_xy_um` describe their physical grid. `valid`, `coverage`, and
`nonpositive` distinguish usable derivatives, source coverage, and nonpositive determinants. Numerical values remain
available independently of the display colors. Transform definitions are fingerprinted by content; large image inputs
are fingerprinted by file size and modification time. Reports also retain image geometry and software versions.
