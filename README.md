# MWIR Ship Signature Viewer

## Overview

MWIR Ship Signature Viewer is an interactive private/restricted research software tool for 3D visualisation and analysis of ship mid-wave infrared signature fields. The packaged release focuses on baseline functional software verification with a lightweight local dataset.

The viewer supports temperature fields, leave-side radiance, sensor-side radiance, sea-surface interaction, plume-related visualisation, and MWIR 3-5 um radiance-field viewing. Static regional and adaptive water-mist full strategy datasets are not included in this minimum GitHub release.

## Key Features

- 3D ship mesh and sea-surface visualisation.
- MWIR 3-5 um radiance-field viewing.
- Support for temperature, leave-side radiance, and sensor-side radiance datasets.
- Baseline functional test data packaged under `software_test/`.
- Interactive Dash/Plotly controls.
- Spectral-response and atmosphere-related radiance visualisation when required files are present.
- Export/visualisation utilities where supported by the script.
- Adaptive/static strategy controls can remain visible, but compatible authorised external files are required for those comparisons.

## Installation

```text
python -m venv .venv
```

Windows:

```text
.venv\Scripts\activate
```

Linux/macOS:

```text
source .venv/bin/activate
```

Install dependencies:

```text
pip install -r requirements.txt
```

## Usage

```text
python viewer/mwir_ship_signature_viewer.py
```

The Dash app starts locally and can be accessed through the browser address shown in the terminal.

For the packaged baseline functional check, use the upload controls to load the files under `software_test/`:

- `software_test/model.nas`
- `software_test/sea_surface_wideY_narrowX_waves_with_wake_minusX.nas`
- `software_test/Tem/result_modify_pid7_9_10_shipdriven_v2.csv`
- `software_test/Leave/leave_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv`
- `software_test/Sensor/sensor_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv`

## Packaged Test And Resource Files

This release includes only the viewer program, minimal baseline runtime resources, and a lightweight baseline `software_test/` dataset for functional software verification.

Static regional and adaptive water-mist full strategy datasets are not included. To compare adaptive/static strategies, authorised users must provide compatible local temperature, radiance, fog-atmosphere, metadata, and DSD files separately.

Full scientific validation requires authorised project data and is outside the scope of the packaged smoke test.

## Repository Structure

```text
mwir_ship_signature_viewer_release/
  README.md
  requirements.txt
  .gitignore
  FILE_MANIFEST.md
  viewer/
    mwir_ship_signature_viewer.py
    [minimal baseline runtime resources]
  software_test/
    model.nas
    sea_surface_wideY_narrowX_waves_with_wake_minusX.nas
    Tem/result_modify_pid7_9_10_shipdriven_v2.csv
    Leave/leave_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv
    Sensor/sensor_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv
  tests/
    test_import_and_syntax.py
```

## Testing

```text
python tests/test_import_and_syntax.py
```

The smoke test checks syntax, confirms Dash server launch is protected by the `__main__` guard, imports the viewer without launching Dash, verifies the packaged baseline test files, and confirms excluded adaptive/static full strategy files are absent. It is not a full scientific validation.

## Data And Access Note

This repository contains only the packaged lightweight baseline test/resource files needed for software checking. Restricted full-scale ship geometry, institutional simulation data, UAV data, extended infrared radiance datasets, adaptive/static water-mist strategy datasets, and internal calibration data must be managed separately according to project and institutional requirements.

## Citation

If this software is used in academic work, please cite the associated manuscript once available.

## Contact

Yan Cao  
School of Computer Science and Engineering  
Xi'an Technological University  
Email: caoyan@xatu.edu.cn
