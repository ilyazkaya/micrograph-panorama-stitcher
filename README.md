# Micrograph panorama stitcher

Combine selected microscopy TIFF tiles into an ImageJ-calibrated 3D TIFF
and a 2D Z-average TIFF. A grayscale PNG provides a quick 2D preview.

## Run the real retinal example

![Original stitching and optional brightness correction](demo/retinal_panorama.png)

The eight TIFFs in [demo/tiles](demo/tiles) are the actual retinal Z-stacks
used for this example, with lossless compression. Each has a matching
`.txt` sidecar containing the six placement and calibration fields from
the original acquisition; unrelated acquisition metadata is not included.

Run these commands from this folder with Python 3.10 or later:

    python -m pip install -r requirements.txt
    python demo/run_demo.py
    python demo/run_demo.py --mode corrected

The runner passes the eight TIFF paths to the stitcher, which finds the
matching text files automatically. In `demo_output`, open
`panorama_2d.tiff` or `panorama_3d.tiff` in Fiji. Corrected files use the
`panorama_corrected` prefix. Both modes also produce a PNG preview.

## Use your own tiles

Pass the TIFFs for **one panorama** explicitly. The program does not
search recording folders, group cells or access spreadsheets.
Each tile must be a grayscale unsigned 16-bit XY image or Z-stack, with a
UTF-8 key/value acquisition `.txt` sidecar next to it. These files are
written by default when saving Z-stack acquisitions from Dr. Jamie
Boyd's **twoPhoton** software for Igor Pro on the recording setup used
here. See [Jain et al. (2020), Methods](https://doi.org/10.7554/eLife.52949)
for the acquisition software and its original IgorExchange project link.
The Python stitcher reads the sidecars; it does not require Igor Pro
or twoPhoton to be installed. For example, the sidecar for
`Scan_150_ch1.tif` is `Scan_150.txt`. The required fields are `Xpos`,
`Ypos`, `XpixSize` and `YpixSize`, in metres. `Zpos` is the stack centre
and `ZstepSize` is its step in metres. When omitted, Z position defaults
to zero and a missing or zero step falls back to 1 µm, as in the original
workflow. Supply the actual Z metadata for correctly positioned stacks.
Select tiles with the same XY sampling and orientation; the program
uses stage coordinates, not feature-based registration.

## Modes

- **Legacy (default):** positions tiles on the original XY grid, averages
  their Z projections for the 2D output, and equally averages overlaps.
  The 3D output interpolates individual tiles onto a common Z grid and
  fills wholly missing planes as before. Both TIFFs retain the historical
  256-count floor. This preserves the study stitching behavior.
- **Corrected (opt-in):** estimates each tile's slowly varying background
  from the 25th percentile in blocks of roughly 64 px on its Z average.
  It interpolates between block centres, subtracts the same XY map at
  every depth, and blends overlaps with a 48 px linear edge taper.
  The mode changes intensities, not geometry or calibration. It was
  **not used for the reported study analyses**; it is intended to make
  tracing easier, not for quantitative fluorescence measurements. It
  does not correct multiplicative gain differences or misalignment.
  Broad or very dim structures may be attenuated; compare against the
  legacy export when in doubt.

Corrected outputs have a separate filename prefix and cannot overwrite
legacy exports. All files go into the directory selected with `-o`.
See `python stitch_cell_panoramas.py --help` for options.

## Tests

Run `python -m unittest discover -s tests -v`. The suite exercises
tile placement, overlap averaging, Z interpolation, brightness correction,
unchanged output geometry, TIFF calibration and overwrite protection.

## License

The software is licensed under GPL-3.0-only. The demonstration images are included for reproduction of the example and are not covered by the software license.
