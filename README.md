# Software Demonstrator | Shear Cutting – Collar Drawing

A desktop tool (Tkinter GUI) built on trained neural-network surrogate models of a
combined shear-cutting / collar-drawing process. It lets you

- **predict** the circumferential strain at the collar edge (`segment_1..3_strain`) for
  process and tool parameters you type in or set with sliders,
- **optimize the tool design**: search, within adjustable bounds, for the parameters that
  minimize a chosen strain output,
- view and export the **punch geometry** (2D profile and 3D view) reconstructed from the
  Chebyshev coefficients `c0..c8`,
- show **explainability** information (SHAP summary plots and a short description of each
  parameter; the descriptions are in German).

This folder is self-contained: the models, images and GUI theme it needs are included.

## Requirements

- **Python 3.12** Tkinter is part of the standard python.org installer for Windows and macOS; on Linux it may need to be
  installed separately, e.g. `sudo apt install python3-tk`.
- The Python packages listed in `requirements.txt`.

## Installation

Open a terminal in this folder and create a virtual environment with the packages:

Windows (PowerShell):

```powershell
py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

## Starting the tool

Windows (PowerShell):

```powershell
venv\Scripts\python.exe find_best_inputs_gui_V3.py
```

Linux / macOS:

```bash
venv/bin/python find_best_inputs_gui_V3.py
```

## Quick start

1. Choose the **Input set** (top left):
   - *16 Inputs (detailed)* – 7 process/tool parameters plus the 9 Chebyshev coefficients
     `c0..c8` describing the punch contour (default),
   - *9 Inputs (simple)* – 9 process/tool parameters.
2. Click **Load model**. The path of the bundled model matching the selected input set is
   already filled in. Loading is needed again after switching the input set.
3. **Prediction** tab: set the values (entry fields or sliders), optionally pick a
   predefined punch **Profile**, and click **Predict**.
4. **Tool design optimization** tab: adjust the min/max bounds, choose the optimization
   target and the maximum number of iterations, then click **Optimize tool design**. The
   best parameters found are written back into the Prediction tab.
5. Tick **Explainability** to show the SHAP plot for the selected target.
6. Use the **Export** buttons to save the parameters or the punch geometry (CSV / ASCII).

## Contents

| Path | Content |
| --- | --- |
| `find_best_inputs_gui_V3.py` | The tool (start this file) |
| `requirements.txt` | Required Python packages |
| `models/04_05/` | Model and SHAP plots for the 9-input set |
| `models/10_07_chab/` | Model and SHAP plots for the 16-input set |
| `data/Tool_images/` | Images shown in the GUI and the predefined punch profiles |
| `Azure-ttk-theme-main/` | GUI theme (Azure ttk theme by rdbende, MIT license, see its `LICENSE`) |

All paths are resolved relative to `find_best_inputs_gui_V3.py`, so the folder can be
moved or renamed as a whole, but its internal structure must stay as it is.
