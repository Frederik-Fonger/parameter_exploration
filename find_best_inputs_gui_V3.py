"""
GUI for the MLP surrogate models used in find_best_inputs.py.

Lets the user:
- type in input values and see the model's predicted outputs
- run an L-BFGS-B search for the best inputs, with
  user-adjustable bounds, minimizing a chosen output
- switch between the two input sets used in find_best_inputs.py:
  9 physical/geometric inputs, or 7 physical inputs + 9 spline coefficients
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from numpy.polynomial.chebyshev import Chebyshev
from PIL import Image, ImageTk
from scipy.optimize import minimize

# All resources (images, theme, models) are resolved relative to this file, so
# the tool folder can be moved or copied anywhere as a whole.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "Tool_images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
INPUT_DESCRIPTION_SVG = os.path.join(DATA_DIR, "Parameter-Dashboard-V2.svg")
INPUT_DESCRIPTION_PNG_CACHE = os.path.join(DATA_DIR, "Parameter-Dashboard-V2.png")
PUNCHING_PNG = os.path.join(DATA_DIR, "3-punching.png")
DRAWING_PNG = os.path.join(DATA_DIR, "4-drawing.png")

# Domain the c0..c8 spline coefficients were fitted on (see
# chebyshev-reconstruction.py), i.e. poly_cheb = Chebyshev(coeffs, domain=CHEBYSHEV_DOMAIN).
# numpy.polynomial.chebyshev.Chebyshev affinely maps this domain to its
# internal [-1, 1] window before evaluating the series, so evaluating the
# coefficients directly with chebval(x, coeffs) for x in [-1, 1] (as this GUI
# used to) skips that mapping and reconstructs the wrong curve.
CHEBYSHEV_DOMAIN = (0.0, 6.5)

# Predefined punch/die profiles: display name -> "file" value in
# PREDEFINED_PROFILES_CSV that holds that profile's fitted c0..c8.
PREDEFINED_PROFILES_CSV = os.path.join(DATA_DIR, "20260702-MLP-input-coeff-cheb.csv")
PREDEFINED_PROFILE_DXF_FILES = {
    "HALBKUGEL": "03_STEMPEL_HALBKUGEL-2D.dxf",
    "KON 60": "03_STEMPEL_KON_60-2D.dxf",
    "KON 75": "03_STEMPEL_KON_75-2D.dxf",
    "PAR": "03_STEMPEL_PAR-2D.dxf",
    "RADIUS 10": "03_STEMPEL_RADIUS10-2D.dxf",
    "RADIUS 30": "03_STEMPEL_RADIUS30-2D.dxf",
}

SHAP_FILE_MAP = {
    "segment_1_strain": "shap_summary_segment_1_strain.png",
    "segment_2_strain": "shap_summary_segment_2_strain.png",
    "segment_3_strain": "shap_summary_segment_3_strain.png",
}

CHEBYSHEV_PHYSICAL_TEXT = (
    "Chebyshev coefficient used to parameterize the tool's active surface. "
    "It affects the local contour of the drawing punch and thus the "
    "material flow during collar drawing."
)

FEATURE_EXPLANATIONS = {

    "u_S": {
        "interpretation":
            "High values reduce strain. Low values increase the predicted circumferential strain.",
        "physical":
            "u_S describes the absolute clearance (in mm) between the cutting punch and the die. Small cutting clearances lead to a higher, usually desired, clean-cut (burnished) portion, but locally increase work hardening due to increasing plastic deformation."
    },

    "s_0": {
        "interpretation":
            "High values lead to higher predicted circumferential strains.",
        "physical":
            "The sheet thickness s_0 determines the amount of material available during collar drawing. With increasing sheet thickness, more material is redistributed in the thickness direction, so that expanding the collar is associated with higher strain at the collar edge."
    },

    "r_St1": {
        "interpretation":
            "Larger values tend to increase the circumferential strain.",
        "physical":
            "r_St1 describes the punch edge radius at the cutting edge and typically increases with tool wear. A larger radius changes the cut edge produced during shear cutting. The resulting lower cut-edge quality carries over into the subsequent collar drawing process and leads to higher circumferential strains at the collar edge."
    },

    "R": {
        "interpretation":
            "High values increase strain.",
        "physical":
            "The coefficient R describes the friction between tool and sheet during collar drawing. Increasing friction hinders the material flow, which increases the local strain at the collar edge. Typical values are 0.08 to 0.12 for well-lubricated and 0.12 to 0.15 for dry conditions."
    },

    "D_M2": {
        "interpretation":
            "High values reduce the predicted circumferential strain.",
        "physical":
            "The drawing clearance u_Z measures the gap between punch and die during collar drawing. A distinction is made between narrow (u_Z < s_0) and wide (u_Z >= s_0) drawing clearances. As the drawing clearance increases, material flow is eased and the local strain at the collar edge is reduced. Small drawing clearances, in contrast, load the material more heavily and increase the circumferential strain."
    },

    "r_M2": {
        "interpretation":
            "Only minor influence on the predicted circumferential strain.",
        "physical":
            "The die radius r_M2 determines how the material is deflected around the die. Since the critical strain occurs at the free collar edge, its influence on the circumferential strain is comparatively small."
    },

    "k_f": {
        "interpretation":
            "Only minor influence on the predicted circumferential strain.",
        "physical":
            "k_f scales the flow curve of the material. Within the parameter range considered, changes in material strength affect the circumferential strain much less than the investigated tool and geometry parameters."
    },

    "c0": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c1": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c2": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c3": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c4": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c5": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c6": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c7": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    },

    "c8": {
        "interpretation":
            "Affects the shape of the tool's active surface.",
        "physical":
            CHEBYSHEV_PHYSICAL_TEXT
    }
}


def _cheb_coeff_names(feature_names: list[str]) -> list[str]:
    """Names among feature_names that are Chebyshev coefficients c0, c1, ...,
    in coefficient order (order matters: chebval treats them as c0*T0 + c1*T1 + ...).
    """
    return [n for n in feature_names if len(n) >= 2 and n[0] == "c" and n[1:].isdigit()]

def _load_predefined_profiles() -> dict[str, list[float]]:
    """Load the predefined punch/die profiles' fitted c0..c8 Chebyshev
    coefficients from PREDEFINED_PROFILES_CSV, keyed by display name.
    """
    df = pd.read_csv(PREDEFINED_PROFILES_CSV, index_col="file")
    coeff_cols = [f"c{i}" for i in range(9)]
    return {
        name: df.loc[filename, coeff_cols].tolist()
        for name, filename in PREDEFINED_PROFILE_DXF_FILES.items()
        if filename in df.index
    }

def _find_inkscape() -> str | None:
    """Locate the Inkscape executable used to rasterize the input-description
    SVG. Tkinter/Pillow cannot render SVG text reliably on their own (Tk's
    nanosvg-based SVG support silently drops <text> elements), so Inkscape is
    used to export a PNG instead, which is then displayed like any other
    image.
    """
    found = shutil.which("inkscape")
    if found:
        return found
    if sys.platform != "win32":
        return None
    for pattern in (
        r"C:\Program Files\Inkscape\bin\inkscape.exe",
        r"C:\Program Files\Inkscape\inkscape.exe",
        r"C:\Program Files (x86)\Inkscape\bin\inkscape.exe",
        r"C:\Program Files (x86)\Inkscape\inkscape.exe",
    ):
        matches = sorted(glob.glob(pattern), reverse=True)
        if matches:
            return matches[0]
    return None

def _ensure_description_png() -> str:
    """Rasterize INPUT_DESCRIPTION_SVG to INPUT_DESCRIPTION_PNG_CACHE via
    Inkscape, reusing the cached PNG as long as it is newer than the SVG.
    """
    if (
        os.path.isfile(INPUT_DESCRIPTION_PNG_CACHE)
        and os.path.getmtime(INPUT_DESCRIPTION_PNG_CACHE)
        >= os.path.getmtime(INPUT_DESCRIPTION_SVG)
    ):
        return INPUT_DESCRIPTION_PNG_CACHE

    inkscape = _find_inkscape()
    if inkscape is None:
        raise RuntimeError(
            "Inkscape is required to render Parameter-Dashboard-V2.svg and "
            "was not found on PATH or in its usual install location:\n"
            "https://inkscape.org/release"
        )
    subprocess.run(
        [
            inkscape,
            INPUT_DESCRIPTION_SVG,
            "--export-type=png",
            f"--export-filename={INPUT_DESCRIPTION_PNG_CACHE}",
            "--export-width=920",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return INPUT_DESCRIPTION_PNG_CACHE

@dataclass(frozen=True)
class ModeConfig:
    label: str
    feature_names: list[str]
    bounds: list[tuple[float, float]]
    target_names: list[str]
    default_model_path: str
    default_maxiter: int

PHYSICAL_MODE = ModeConfig(
    label="9 Inputs (simple)",
    feature_names=["s_0", "k_f", "R", "r_St1", "u_S", "hoehe", "laenge", "r_M2", "D_M2"],
    bounds=[
        (1.5, 1.7),
        (90, 110),
        (0.1, 0.35),
        (0.001, 0.2),
        (0.5, 2.5),
        (1, 11),
        (5, 13),
        (0.2, 1.6),
        (1, 1.9),
    ],
    target_names=[
        "segment_1_strain",
        "segment_2_strain",
        "segment_3_strain",
    ],
    default_model_path=os.path.join(MODELS_DIR, "04_05", "best_model.joblib"),
    default_maxiter=200,
)

SPLINE_MODE = ModeConfig(
    label="16 Inputs (detailed)",
    feature_names=[
        "s_0", "k_f", "R", "r_St1", "u_S", "r_M2", "D_M2",
        "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8",
    ],
    bounds=[
        (1.55, 1.65),
        (94, 106),
        (0.15, 0.3),
        (0.01, 0.1),
        (1, 2),
        (0.15, 0.3),
        (1.3, 1.7),
        (6.93, 9.53),
        (-4.22, -0.73),
        (-1.02, -0.41),
        (-0.34, 0.25),
        (-0.19, -0.04),
        (-0.15, -0.04),
        (-0.08, -0.03),
        (-0.05, 0),
        (-0.06, -0.02),
    ],
    target_names=["segment_1_strain", "segment_2_strain", "segment_3_strain"],
    default_model_path=os.path.join(MODELS_DIR, "10_07_chab", "best_model.joblib"),
    default_maxiter=800,
)

MODES = [PHYSICAL_MODE, SPLINE_MODE]

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        theme_path = os.path.join(
            BASE_DIR,
            "Azure-ttk-theme-main",
            "azure.tcl"
        )

        self.tk.call("source", theme_path)
        self.tk.call("set_theme", "light")
        self.title("Software-Demonstrator | Scherschneiden-Kragenziehen")
        self.geometry("1200x1100")
        try:
            self.state("zoomed")
        except tk.TclError:
            # "zoomed" only exists on Windows/macOS; keep the default size elsewhere.
            pass

        self.model = None
        self.mode = SPLINE_MODE
        self.output_names: list[str] = list(self.mode.target_names)
        self.mode_var = tk.StringVar(value=self.mode.label)
        self.model_path_var = tk.StringVar(value=self.mode.default_model_path)
        self.model_status_var = tk.StringVar(value="No model loaded")
        self.maxiter_var = tk.StringVar(value=str(self.mode.default_maxiter))
        self.target_var = tk.StringVar()
        self.profile_var = tk.StringVar(value="")

        self.material_var = tk.StringVar(value="1.0984")
        self.d0_var = tk.StringVar(value="6.0")
        self.d1_var = tk.StringVar(value="13.0")
        self.d2_var = tk.StringVar(value="")
        self.h_var = tk.StringVar(value="")

        self.a_var = tk.StringVar(value="-")
        self.show_axes_var = tk.BooleanVar(value=True)
        self.show_explainability_var = tk.BooleanVar(value=False)
        self.d0_var.trace_add("write", self._update_expansion_ratio)
        self.d1_var.trace_add("write", self._update_expansion_ratio)

        self._update_expansion_ratio()

        try:
            self.predefined_profiles = _load_predefined_profiles()
        except Exception as exc:
            self.predefined_profiles = {}
            print(f"Warning: failed to load predefined profiles: {exc}", file=sys.stderr)

        self.value_vars: dict[str, tk.StringVar] = {}
        self.low_vars: dict[str, tk.StringVar] = {}
        self.high_vars: dict[str, tk.StringVar] = {}
        self.predict_sliders = {}

        # Scrollbarer Hauptbereich

        container = ttk.Frame(self)
        container.pack(fill="both", expand=True)

        self.main_canvas = tk.Canvas(
            container,
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            container,
            orient="vertical",
            command=self.main_canvas.yview
        )

        self.main_canvas.configure(
            yscrollcommand=scrollbar.set
        )

        def _on_mousewheel(event):
            self.main_canvas.yview_scroll(
                int(-1 * (event.delta / 120)*3),
                "units"
            )

        self.main_canvas.bind(
            "<MouseWheel>",
            _on_mousewheel
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.main_canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.main_frame = ttk.Frame(self.main_canvas)

        self.canvas_window = self.main_canvas.create_window(
            (0, 0),
            window=self.main_frame,
            anchor="nw"
        )

        self.main_frame.bind(
            "<Configure>",
            lambda e: self.main_canvas.configure(
                scrollregion=self.main_canvas.bbox("all")
            )
        )

        self.main_canvas.bind(
            "<Configure>",
            lambda e: self.main_canvas.itemconfig(
                self.canvas_window,
                width=e.width
            )
        )

        self._build_layout()
        self._build_feature_table()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_layout(self):
        model_frame = ttk.LabelFrame(self.main_frame, text="Model")
        model_frame.pack(fill="x", padx=10, pady=(5, 5))

        self.main_content_frame = ttk.Frame(self.main_frame)

        self.main_content_frame.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=5
        )

        self.main_content_frame.columnconfigure(
            0,
            weight=6
        )

        self.main_content_frame.columnconfigure(
            1,
            weight=0
        )

        self.main_content_frame.rowconfigure(
            0,
            weight=1
        )

        ttk.Entry(model_frame, textvariable=self.model_path_var).pack(
            side="left", fill="x", expand=True, padx=(8, 5), pady=8
        )
        ttk.Button(model_frame, text="Browse...", command=self._browse_model).pack(
            side="left", padx=5, pady=8
        )
        ttk.Button(model_frame, text="Load model", style='Accent.TButton', command=self._load_model).pack(
            side="left", padx=(5, 8), pady=8
        )
        ttk.Label(model_frame, textvariable=self.model_status_var).pack(
            side="left", padx=(10, 8)
        )

        content_frame = ttk.Frame(self.main_content_frame)

        content_frame.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        content_frame.rowconfigure(0, weight=1)
        content_frame.columnconfigure(0, weight=1)

        content_frame.columnconfigure(
            0,
            weight=2,
            uniform="cols"
        )

        content_frame.columnconfigure(
            1,
            weight=3,
            uniform="cols"
        )

        self.explainability_frame = ttk.LabelFrame(
            self.main_content_frame,
            text="Explainability"
        )

        self.explainability_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(10, 0)
        )

        self.explainability_frame.grid_remove()

        self.shap_container = ttk.Frame(
            self.explainability_frame
        )

        self.shap_container.pack(
            side="top",
            anchor="n",
            pady=10
        )

        self.explanation_container = ttk.Frame(
            self.explainability_frame
        )

        self.explanation_container.pack(
            side="top",
            anchor="n"
        )

        #self.explanation_container.pack_propagate(False)

        self.shap_label = ttk.Label(
            self.shap_container
        )

        self.shap_label.pack()

        self._shap_photo = None

        ttk.Label(
            self.explanation_container,
            text="Feature"
        ).pack(
            anchor="w",
            padx=8,
            pady=(10, 2)
        )

        self.feature_explanation_var = tk.StringVar()

        self.feature_combo = ttk.Combobox(
            self.explanation_container,
            textvariable=self.feature_explanation_var,
            state="readonly",
        )

        self.feature_combo.pack(
            fill="x",
            padx=8
        )

        self.feature_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self._update_feature_explanation()
        )

        ttk.Label(
            self.explanation_container,
            text="Interpretation"
        ).pack(
            anchor="w",
            padx=8,
            pady=(10, 2)
        )

        self.interpretation_text = tk.Text(
            self.explanation_container,
            height=4,
            wrap="word"
        )

        self.interpretation_text.pack(
            fill="x",
            padx=8
        )

        ttk.Label(
            self.explanation_container,
            text="Physical meaning"
        ).pack(
            anchor="w",
            padx=8,
            pady=(10, 2)
        )

        self.physical_text = tk.Text(
            self.explanation_container,
            height=5,
            wrap="word"
        )

        self.physical_text.pack(
            fill="both",
            expand=True,
            padx=8,
            pady=(0, 8)
        )

        content_frame.rowconfigure(0, weight=0)  # Geometry
        content_frame.rowconfigure(1, weight=1)  # Prediction / Description
        content_frame.rowconfigure(2, weight=1)  # Punch
        content_frame.rowconfigure(3, weight=1)  # Description

        left_content_frame = ttk.Frame(content_frame)
        left_content_frame.columnconfigure(0, weight=3)
        left_content_frame.columnconfigure(1, weight=2)

        left_content_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        content_frame.grid_columnconfigure(0, weight=2, uniform="cols")
        content_frame.grid_columnconfigure(1, weight=3, uniform="cols")

        process_frame = ttk.LabelFrame(
            left_content_frame,
            text="Initialization"
        )

        process_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )
        mode_frame = ttk.LabelFrame(
            left_content_frame,
            text="Input set"
        )

        mode_frame.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        for m in MODES:
            ttk.Radiobutton(
                mode_frame,
                text=m.label,
                value=m.label,
                variable=self.mode_var,
                command=self._on_mode_change,
            ).pack(
                anchor="w",
                padx=8,
                pady=4
            )
        ttk.Separator(
            mode_frame,
            orient="horizontal"
        ).pack(
            fill="x",
            pady=5
        )

        ttk.Checkbutton(
            mode_frame,
            text="Explainability",
            variable=self.show_explainability_var,
            command=self._toggle_explainability
        ).pack(
            anchor="w",
            padx=8,
            pady=4
        )

        geometry_frame = ttk.LabelFrame(
            content_frame,
            text="Geometry"
        )

        geometry_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(10, 0)
        )

        img_container = ttk.Frame(geometry_frame)
        img_container.pack(padx=2, pady=2)

        self.blank_label = ttk.Label(img_container)
        self.blank_label.pack(
            side="left",
            padx=10
        )
        self.collar_label = ttk.Label(img_container)
        self.collar_label.pack(
            side="left",
            padx=10
        )

        blank_img = Image.open(
            os.path.join(DATA_DIR, "1-pre-hole-transparent.png")
        )

        blank_img.thumbnail((330, 330), Image.LANCZOS)

        self.blank_photo = ImageTk.PhotoImage(blank_img)

        self.blank_label.configure(
            image=self.blank_photo
        )

        collar_img = Image.open(
            os.path.join(DATA_DIR, "2-collar-transparent.png")
        )

        collar_img.thumbnail((330, 330), Image.LANCZOS)

        self.collar_photo = ImageTk.PhotoImage(collar_img)

        self.collar_label.configure(
            image=self.collar_photo
        )

        process_left = ttk.Frame(process_frame)
        process_left.pack(side="left", fill="y", padx=10, pady=2)

        process_right = ttk.Frame(process_frame)
        process_right.pack(side="right", padx=10, pady=8)

        ttk.Label(process_left, text="Feature", font=("", 9, "bold")
        ).grid(row=0, column=0, padx=8, pady=4, sticky="w")

        ttk.Label(process_left, text="Value", font=("", 9, "bold")
        ).grid(row=0, column=1, padx=8, pady=4, sticky="w")

        ttk.Label(process_left, text="Unit", font=("", 9, "bold")
        ).grid(row=0, column=2, padx=(0, 8), pady=4, sticky="w")

        ttk.Combobox(process_left, textvariable=self.material_var, values=["1.0984"], width=10,
        ).grid(row=1, column=1)

        ttk.Label(process_left, text="Material").grid(row=1, column=0, padx=8, pady=2, sticky="w")

        ttk.Label(process_left, text="d_0").grid(
            row=2, column=0, padx=8, pady=2, sticky="w"
        )
        ttk.Entry(
            process_left,
            textvariable=self.d0_var,
            width=10,
            state="disabled",
        ).grid(
            row=2, column=1, padx=8, pady=2
        )

        ttk.Label(
            process_left,
            text="mm"
        ).grid(
            row=2, column=2, padx=(0, 8), pady=2, sticky="w"
        )

        ttk.Label(process_left, text="d_1").grid(
            row=3, column=0, padx=8, pady=2, sticky="w"
        )
        ttk.Entry(
            process_left,
            textvariable=self.d1_var,
            width=10,
            state="disabled",
        ).grid(
            row=3, column=1, padx=8, pady=2
        )
        ttk.Label(process_left, text="mm").grid(
            row=3, column=2, padx=(0, 8), pady=2, sticky="w"
        )

        # ttk.Label(process_left, text="a").grid(
        #     row=6, column=0, padx=8, pady=2, sticky="w"
        # )

        # self.a_entry = ttk.Entry(
        #     process_left,
        #     textvariable=self.a_var,
        #     width=10,
        #     state="disabled"
        # )

        # self.a_entry.grid(
        #     row=6, column=1, padx=8, pady=2
        # )

        # ttk.Label(process_left, text="-").grid(
        #     row=6, column=2, padx=(0, 8), pady=2, sticky="w"
        # )

        # ttk.Label(process_left, text="d_2").grid(
        #     row=4, column=0, padx=8, pady=2, sticky="w"
        # )
        # ttk.Entry(
        #     process_left,
        #     textvariable=self.d2_var,
        #     width=14,
        # ).grid(
        #     row=4, column=1, padx=8, pady=2
        # )

        # ttk.Label(process_left, text="h").grid(
        #     row=4, column=0, padx=8, pady=2, sticky="w"
        # )
        # ttk.Entry(
        #     process_left,
        #     textvariable=self.h_var,
        #     width=14,
        # ).grid(
        #     row=4, column=1, padx=8, pady=2
        # )

        self.action_notebook = ttk.Notebook(content_frame)

        self.action_notebook.grid(
            row=1,
            column=0,
            rowspan=2,
            sticky="nsew",
            padx=(0, 10),
            pady=(2, 0)
        )
        description_frame = ttk.LabelFrame(
            content_frame,
            text="Input description"
        )

        curve_frame = ttk.LabelFrame(
            content_frame,
            text="Punch parametrization"
        )
        # Kept so it can be hidden for input sets without c0..c8 (see
        # _update_curve_frame_visibility).
        self.curve_frame = curve_frame
        self.description_frame = description_frame

        description_frame.grid(
            row=1,
            column=1,
            sticky="nsew",
            padx=(10, 0),
            pady=(10, 0)
        )

        curve_frame.grid(
            row=2,
            column=1,
            sticky="nsew",
            padx=(10, 0),
            pady=(10, 0)
        )

        predict_tab = ttk.Frame(self.action_notebook)
        self.action_notebook.add(predict_tab, text="Prediction")

        predict_table_container = ttk.Frame(predict_tab)
        predict_table_container.pack(fill="both", expand=True)

        predict_canvas = tk.Canvas(predict_table_container, highlightthickness=0)
        predict_scrollbar = ttk.Scrollbar(
            predict_table_container, orient="vertical", command=predict_canvas.yview
        )
        self.predict_table_frame = ttk.Frame(predict_canvas)
        self.predict_table_frame.grid_columnconfigure(0, minsize=60)
        self.predict_table_frame.bind(
            "<Configure>", lambda e: predict_canvas.configure(scrollregion=predict_canvas.bbox("all"))
        )
        predict_canvas.create_window((20, 10), window=self.predict_table_frame, anchor="nw")
        predict_canvas.configure(yscrollcommand=predict_scrollbar.set)
        predict_canvas.pack(side="left", fill="both", expand=True)
        predict_scrollbar.pack(side="right", fill="y")

        predict_actions = ttk.Frame(predict_tab)
        predict_actions.pack(fill="x", pady=(8, 0))
        self.predict_btn = ttk.Button(predict_actions, text="Predict", style='Accent.TButton', command=self._predict, width=20)
        self.predict_btn.pack(side="left")

        optimize_tab = ttk.Frame(self.action_notebook)
        self.action_notebook.add(optimize_tab, text="Tool design optimization")

        optimize_table_container = ttk.Frame(optimize_tab)
        optimize_table_container.pack(fill="both", expand=True)

        optimize_canvas = tk.Canvas(optimize_table_container, highlightthickness=0)
        optimize_scrollbar = ttk.Scrollbar(
            optimize_table_container, orient="vertical", command=optimize_canvas.yview
        )
        self.optimize_table_frame = ttk.Frame(optimize_canvas)
        self.optimize_table_frame.grid_columnconfigure(0, minsize=60)
        self.optimize_table_frame.bind(
            "<Configure>", lambda e: optimize_canvas.configure(scrollregion=optimize_canvas.bbox("all"))
        )
        optimize_canvas.create_window((20, 10), window=self.optimize_table_frame, anchor="nw")
        optimize_canvas.configure(yscrollcommand=optimize_scrollbar.set)
        optimize_canvas.pack(side="left", fill="both", expand=True)
        optimize_scrollbar.pack(side="right", fill="y")

        optimize_actions = ttk.Frame(optimize_tab)
        optimize_actions.pack(fill="x", pady=(8, 0), padx=8)

        ttk.Label(
            optimize_actions,
            text="Optimization target:"
        ).grid(
            row=0,
            column=1,
            sticky="w",
            padx=(10, 0)
        )

        ttk.Label(
            optimize_actions,
            text="Max. iterations:"
        ).grid(
            row=0,
            column=2,
            sticky="w",
            padx=(10, 0)
        )

        self.optimize_btn = ttk.Button(
            optimize_actions,
            text="Optimize tool design",
            style='Accent.TButton',
            command=self._optimize
        )

        self.optimize_btn.grid(
            row=1,
            column=0,
            sticky="w"
        )

        self.target_combo = ttk.Combobox(
            optimize_actions,
            textvariable=self.target_var,
            state="readonly",
            width=16
        )

        self.target_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self._update_shap_plot()
        )

        self.target_combo.grid(
            row=1,
            column=1,
            sticky="ew",
            padx=(10, 0)
        )

        ttk.Entry(
            optimize_actions,
            textvariable=self.maxiter_var,
            width=10
        ).grid(
            row=1,
            column=2,
            sticky="w",
            padx=(10, 0)
        )

        description_frame.configure(width=720)

        # Placing the Input description images (3 and 4)
        image_frame = ttk.Frame(description_frame)
        image_frame.pack(padx=8, pady=8)

        self.punching_label = ttk.Label(image_frame)
        self.punching_label.pack(side="left", padx=(0, 5))

        self.drawing_label = ttk.Label(image_frame)
        self.drawing_label.pack(side="left", padx=(5, 0))

        self._load_description_images()
        self._load_description_images()

        curve_container = ttk.Frame(curve_frame)
        curve_container.pack(fill="both", expand=True)

        curve_left = ttk.Frame(curve_container)
        curve_left.pack(side="left", fill="both", expand=True)

        curve_right = ttk.Frame(curve_container)
        curve_right.pack(side="right", fill="both")
        curve_left.configure(width=220)
        curve_right.configure(width=320)

        self.render_figure = Figure(figsize=(4, 3), dpi=100)
        self.render_figure.patch.set_alpha(0.0)

        self.render_figure.subplots_adjust(
            left=0,
            right=1,
            bottom=0,
            top=1
        )

        self.render_ax = self.render_figure.add_subplot(
            111,
            projection="3d"
        )
        self.render_ax.set_position(
            [0.0, 0.0, 1.0, 1.0]
        )
        
        style = ttk.Style()
        style.configure(
            "TEntry",
            padding=1
        )

        style.configure(
            ".",
            font=("Segoe UI", 9)
        )

        bg = style.lookup("TFrame", "background")
        self.render_canvas = FigureCanvasTkAgg(
            self.render_figure,
            master=curve_right
        )
        self.render_canvas.get_tk_widget().configure(
            bg=bg,
            highlightthickness=0,
            borderwidth=0
        )

        self.render_canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=8,
            pady=(4, 4)
        )
        ttk.Checkbutton(
            curve_right,
            text="Show axes",
            variable=self.show_axes_var,
            command=self._refresh_plots
        ).pack(
            anchor="se",
            pady=(0, 4)
        )

        self.curve_figure = Figure(figsize=(0.5, 3.0), dpi=100)
        self.curve_ax = self.curve_figure.add_subplot(111)
        self.curve_figure.patch.set_alpha(0.0)

        self.curve_line, = self.curve_ax.plot([], [])
        self.curve_ax.set_facecolor("white")

        self.symmetry_line = self.curve_ax.axvline(
            x=0,
            color="gray",
            linestyle="--",
            linewidth=0.8
        )

        self.symmetry_line.set_visible(False)

        self.curve_ax.set_xlim(-0.5, 7.0)
        self.curve_ax.set_ylim(1.0, 11.5)
        self.curve_ax.set_aspect("equal")

        self.curve_ax.set_xlabel("x-axis [mm]", fontsize=8)
        self.curve_ax.set_ylabel("y-axis [mm]", fontsize=8)

        self.curve_ax.tick_params(labelsize=7)

        self.curve_canvas = FigureCanvasTkAgg(
            self.curve_figure,
            master=curve_left
        )

        self.curve_canvas.get_tk_widget().configure(
            bg=bg,
            highlightthickness=0,
            borderwidth=0
        )

        self.curve_canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=8,
            pady=(4, 4)
        )

        results_frame = ttk.LabelFrame(self.main_frame, text="Results")
        results_frame.pack(fill="both", expand=True, padx=10, pady=(5, 10))
        self.results_text = tk.Text(results_frame, height=8, wrap="word", state="disabled")
        self.results_text.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        export_frame = ttk.Frame(results_frame)
        export_frame.pack(
            side="right",
            fill="y",
            padx=(5, 5),
            pady=8
        )

        ttk.Button(
            export_frame,
            text="Export Parameters",
            style='Accent.TButton',
            command=self._export_parameters_csv
        ).pack(fill="x", pady=(0, 5))

        ttk.Button(
            export_frame,
            text="Export Geometry CSV",
            command=self._export_curve_csv
        ).pack(fill="x", pady=5)

        ttk.Button(
            export_frame,
            text="Export Geometry ASCII",
            command=self._export_curve_ascii
        ).pack(fill="x", pady=5)

        self.results_figure = Figure(figsize=(3.2, 2.5), dpi=100)
        self.results_ax = self.results_figure.add_subplot(111)
        self.results_canvas = FigureCanvasTkAgg(self.results_figure, master=results_frame)
        self.results_canvas.get_tk_widget().pack(side="right", fill="y", padx=(0, 8), pady=8)
        self._update_results_chart(None)

    def _update_feature_combo(self):

        display_names = [
            self._display_name(name)
            for name in self.mode.feature_names
        ]

        self.feature_combo["values"] = display_names

        if display_names:

            self.feature_explanation_var.set(
                display_names[0]
            )

            self._update_feature_explanation()

    def _update_feature_explanation(self):

        feature_display = self.feature_explanation_var.get()

        feature = next(
            (
                name
                for name in self.mode.feature_names
                if self._display_name(name) == feature_display
            ),
            feature_display
        )    

        self.interpretation_text.delete(
            "1.0",
            "end"
        )

        self.physical_text.delete(
            "1.0",
            "end"
        )

        info = FEATURE_EXPLANATIONS.get(
            feature,
            {
                "interpretation": "No interpretation available.",
                "physical": "No physical description available."
            }
        )

        self.interpretation_text.insert(
            "1.0",
            info["interpretation"]
        )

        self.physical_text.insert(
            "1.0",
            info["physical"]
        )

    def _update_shap_plot(self):

        if self.model is None:
            return

        target_name = self.target_var.get()

        shap_dir = os.path.join(
            os.path.dirname(self.model_path_var.get()),
            "shap"
        )

        filename = SHAP_FILE_MAP.get(target_name)

        if filename is None:
            return

        image_path = os.path.join(
            shap_dir,
            filename
        )

        if not os.path.isfile(image_path):
            self.shap_label.configure(
                text=f"Missing SHAP plot:\n{filename}",
                image=""
            )
            return

        img = Image.open(image_path)

        img.thumbnail(
            (420, 600),
            Image.LANCZOS
        )

        image_width = img.width + 40

        self.explanation_container.configure(
            width=image_width,
            height=300
        )

        self.explanation_container.pack_propagate(False)

        self._shap_photo = ImageTk.PhotoImage(img)

        self.shap_label.configure(
            image=self._shap_photo,
            text=""
        )

    def _export_parameters_csv(self):

        try:
            row = self._read_input_row()
        except Exception as exc:
            messagebox.showerror(
                "Export",
                str(exc)
            )
            return

        file_path = filedialog.asksaveasfilename(
            title="Export Parameters",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )

        if not file_path:
            return

        df = pd.DataFrame(
            list(row.items()),
            columns=["Parameter", "Value"]
        )

        df.to_csv(
            file_path,
            index=False
        )

        messagebox.showinfo(
            "Export",
            "Parameter export completed."
        )

    def _current_chebyshev_curve(self):

        coeffs = [
            float(self.value_vars[name].get())
            for name in self._cheb_names
        ]

        poly_cheb = Chebyshev(
            coeffs,
            domain=CHEBYSHEV_DOMAIN
        )

        x = np.linspace(
            CHEBYSHEV_DOMAIN[0],
            CHEBYSHEV_DOMAIN[1],
            150
        )

        y = poly_cheb(x)

        i_max = np.argmax(y)

        if i_max > 0:

            left_min = np.min(y[:i_max])

            if left_min < y[i_max]:

                y[:i_max] = y[i_max]

        return x, y

    def _export_curve_csv(self):

        if not self._cheb_names:
            messagebox.showwarning(
                "Export",
                "No Chebyshev coefficients available."
            )
            return

        file_path = filedialog.asksaveasfilename(
            title="Export Geometry CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )

        if not file_path:
            return

        x, y = self._current_chebyshev_curve()

        pd.DataFrame({
            "x_mm": x,
            "y_mm": y
        }).to_csv(
            file_path,
            index=False
        )

        messagebox.showinfo(
            "Export",
            "Punch geometry export completed."
        )

    def _export_curve_ascii(self):

        if not self._cheb_names:
            messagebox.showwarning(
                "Export",
                "No Chebyshev coefficients available."
            )
            return

        file_path = filedialog.asksaveasfilename(
            title="Export Geometry ASCII",
            defaultextension=".txt",
            filetypes=[
                ("Text files", "*.txt"),
                ("All files", "*.*")
            ]
        )

        if not file_path:
            return

        x, y = self._current_chebyshev_curve()

        with open(
            file_path,
            "w",
            encoding="utf-8"
        ) as f:

            for xi, yi in zip(x, y):

                f.write(
                    f"{xi:.6f} {yi:.6f}\n"
                )

        messagebox.showinfo(
            "Export",
            "Punch geometry export completed."
        )

    def _update_expansion_ratio(self, *_):
        try:
            d0 = float(self.d0_var.get())
            d1 = float(self.d1_var.get())

            if d0 > 0:
                self.a_var.set(f"{d1 / d0:.4f}")
            else:
                self.a_var.set("-")

        except ValueError:
            self.a_var.set("-")

    def _refresh_plots(self):
        self._update_curve_plot()
    
    def _toggle_explainability(self):

        if self.show_explainability_var.get():

            self.explainability_frame.grid(
                row=0,
                column=1,
                sticky="nsew",
                padx=(10, 0)
            )

            self.explainability_frame.master.columnconfigure(
                1,
                weight=2
            )

        else:

            self.explainability_frame.grid_remove()

            self.explainability_frame.master.columnconfigure(
                1,
                weight=0
            )

    def _get_unit(self, name: str) -> str:
        units = {
            "s_0": "mm",
            "R": "-",
            "r_St1": "mm",
            "hoehe": "mm",
            "laenge": "mm",
            "r_M2": "mm",
            "k_f": "%",
            "u_S": "mm",
            "D_M2": "mm",
        }
    
        if name.startswith("c") and name[1:].isdigit():
            return "-"

        return units.get(name, "-")
    def _display_name(self, name: str) -> str:
        labels = {
            "D_M2": "u_Z",
        }
        return labels.get(name, name)

    def _build_feature_table(self):
        for frame in (self.predict_table_frame, self.optimize_table_frame):
            for child in frame.winfo_children():
                child.destroy()
        self.value_vars.clear()
        self.low_vars.clear()
        self.high_vars.clear()
        self._cheb_names = _cheb_coeff_names(self.mode.feature_names)
        self._update_curve_frame_visibility()

        ttk.Label(self.predict_table_frame, text="Feature", font=("", 9, "bold")).grid(
            row=0, column=0, padx=(0, 8), pady=4, sticky="w"
        )
        ttk.Label(self.predict_table_frame, text="Value", font=("", 9, "bold")).grid(
            row=0, column=1, padx=(0, 8), pady=4, sticky="w"
        )

        ttk.Label(self.predict_table_frame, text="Unit", font=("", 9, "bold")).grid(
            row=0, column=2, padx=8, pady=4, sticky="w"
        )
        ttk.Label(self.predict_table_frame, text="", font=("", 9, "bold")).grid(
            row=0, column=3, padx=8, pady=4, sticky="w"
        )
        for col, text in enumerate(["Feature", "Min. Value", "Max. Value"]):
            ttk.Label(self.optimize_table_frame, text=text, font=("", 9, "bold")).grid(
                row=0, column=col, padx=(0, 8), pady=4, sticky="w"
            )
        ttk.Label(
            self.optimize_table_frame,
            text="Unit",
            font=("", 9, "bold")
        ).grid(
            row=0,
            column=3,
            padx=(8, 8),
            pady=4,
            sticky="w"
        )
        for row, (name, (low, high)) in enumerate(
            zip(self.mode.feature_names, self.mode.bounds), start=1
        ):
            row_offset = 0

            if self._cheb_names:
                first_cheb_index = self.mode.feature_names.index("c0") + 1

                if row >= first_cheb_index:
                    row_offset = 1

                if row == first_cheb_index:
                    ttk.Separator(
                        self.predict_table_frame,
                        orient="horizontal"
                    ).grid(
                        row=row,
                        column=0,
                        columnspan=4,
                        sticky="ew",
                        pady=(8, 2)
                    )

                    ttk.Separator(
                        self.optimize_table_frame,
                        orient="horizontal"
                    ).grid(
                        row=row,
                        column=0,
                        columnspan=4,
                        sticky="ew",
                        pady=(8, 2)
                    )


            mid = (low + high) / 2
            value_var = tk.StringVar(value=f"{mid:g}")
            low_var = tk.StringVar(value=f"{low:g}")
            high_var = tk.StringVar(value=f"{high:g}")
            self.value_vars[name] = value_var
            self.low_vars[name] = low_var
            self.high_vars[name] = high_var
            if name in self._cheb_names:
                value_var.trace_add("write", lambda *_args: self._update_curve_plot())

            ttk.Label(
                self.predict_table_frame,
                text=self._display_name(name)
            ).grid(
                row=row + row_offset,
                column=0,
                padx=(0, 8),
                pady=2,
                sticky="w"
            )

            predict_entry = ttk.Entry(
                self.predict_table_frame,
                textvariable=value_var,
                width=14
            )

            predict_entry.grid(
                row=row + row_offset,
                column=1,
                padx=(0, 8),
                pady=2
            )
            ttk.Label(self.predict_table_frame, text=self._get_unit(name)).grid(
                row=row + row_offset, column=2, padx=8, pady=2, sticky="w"
            )

            slider = ttk.Scale(
                self.predict_table_frame,
                from_=low,
                to=high,
                orient="horizontal",
                length=100
            )

            slider.set(mid)
            
            def on_slider(val, var=value_var):
                var.set(f"{float(val):.4f}")

            slider.configure(command=on_slider)
            
            slider.grid(
                row=row + row_offset,
                column=3,
                padx=8,
                pady=2,
                sticky="ew"
            )

            self.predict_sliders[name] = slider

            ttk.Label(
                self.optimize_table_frame,
                text=self._display_name(name)
            ).grid(
                row=row + row_offset,
                column=0,
                padx=(0, 8),
                pady=2,
                sticky="w"
            )
            ttk.Entry(self.optimize_table_frame, textvariable=low_var, width=14).grid(
                row=row + row_offset, column=1, padx=(0, 8), pady=2
            )
            ttk.Entry(self.optimize_table_frame, textvariable=high_var, width=14).grid(
                row=row + row_offset, column=2, padx=(0, 8), pady=2
            )
            ttk.Label(
                self.optimize_table_frame,
                text=self._get_unit(name)
            ).grid(
                row=row + row_offset,
                column=3,
                padx=8,
                pady=2,
                sticky="w"
            )

        if self._cheb_names:
            profile_row = len(self.mode.feature_names) + 4

            ttk.Label(
                self.predict_table_frame,
                text="Profile"
            ).grid(
                row=profile_row,
                column=0,
                padx=(0, 8),
                pady=(10, 2),
                sticky="w"
            )

            self.profile_combo = ttk.Combobox(
                self.predict_table_frame,
                textvariable=self.profile_var,
                values=list(self.predefined_profiles.keys()),
                width=14,
                state="readonly" if self.predefined_profiles else "disabled"
            )

            self.profile_combo.grid(
                row=profile_row,
                column=1,
                columnspan=2,
                sticky="w",
                pady=(10, 2)
            )

            self.profile_combo.bind(
                "<<ComboboxSelected>>",
                self._on_profile_selected
            )

        self.target_combo["values"] = self.mode.target_names
        self.target_combo["values"] = self.mode.target_names
        default_target_index = min(2, len(self.mode.target_names) - 1)
        self.target_var.set(self.mode.target_names[default_target_index])

        self.profile_var.set("")

        self._update_curve_plot()

    def _update_curve_frame_visibility(self):
        """Show the punch geometry panel only for input sets that contain the
        Chebyshev coefficients c0..c8. The physical-only set has no geometry
        parameters, so the panel would have nothing to show.

        When hidden, rows 1 and 2 keep the heights they have with the panel
        shown (minsize), so the Prediction / optimization notebook next to them
        stays the same size, and the input description stretches over both
        rows to fill the space."""
        content_frame = self.curve_frame.master
        if self._cheb_names:
            content_frame.rowconfigure(1, minsize=0)
            content_frame.rowconfigure(2, minsize=0)
            self.description_frame.grid_configure(rowspan=1)
            self.curve_frame.grid()
        else:
            self.update_idletasks()
            # + 10 for each frame's top pady
            row1 = self.description_frame.winfo_reqheight() + 10
            row2 = self.curve_frame.winfo_reqheight() + 10
            self.curve_frame.grid_remove()
            self.description_frame.grid_configure(rowspan=2)
            content_frame.rowconfigure(1, minsize=row1)
            content_frame.rowconfigure(2, minsize=row2)

    def _update_curve_plot(self):
        """Redraw the punch/die profile curve reconstructed from the c0..c8
        Chebyshev coefficients, using whatever values are currently in the
        input table. Matches the reconstruction in chebyshev-reconstruction.py:
        a numpy Chebyshev series fitted on CHEBYSHEV_DOMAIN (not the raw
        [-1, 1] window). Only shown for the spline input set, which has these
        coefficients; the physical input set does not.
        """

        for text in self.curve_ax.texts[:]:
            text.remove()

        if not self._cheb_names:
            self.symmetry_line.set_visible(False)
            self.curve_ax.axis("off")
            self.curve_ax.text(
                0.5, 0.5,
                "No spline coefficients (c0..c8)\nin this input set",
                ha="center", va="center", transform=self.curve_ax.transAxes,
                fontsize=9, color="gray",
            )
            self.curve_canvas.draw_idle()
            return

        coeffs = []
        for name in self._cheb_names:
            raw = self.value_vars[name].get().strip()
            try:
                coeffs.append(float(raw))
            except ValueError:
                self.curve_ax.axis("off")
                self.curve_ax.text(
                    0.5, 0.5,
                    f"Invalid value for '{name}'",
                    ha="center", va="center", transform=self.curve_ax.transAxes,
                    fontsize=9, color="gray",
                )
                self.curve_canvas.draw_idle()
                return
            
        self.curve_ax.set_axis_on()
        self.symmetry_line.set_visible(True)

        x, y = self._current_chebyshev_curve()

        self.curve_line.set_data(x, y)
        self.curve_ax.relim()
        self.curve_ax.autoscale_view()

        self.curve_figure.subplots_adjust(
            left=0.1,
            right=1.0,
            top=0.98,
            bottom=0.15
        )
        self.curve_canvas.draw_idle()
        self._update_3d_plot(x, y)

    def _update_3d_plot(self, x, y):

        self.render_ax.clear()
        self.render_ax.set_facecolor("none")

        phi = np.linspace(
            0,
            2 * np.pi,
            60
        )

        R, Phi = np.meshgrid(x, phi)

        X = R * np.cos(Phi)
        Y = np.tile(y, (len(phi), 1))
        Z = R * np.sin(Phi)

        self.render_ax.plot_surface(
            X,
            Y,
            Z,
            color="lightsteelblue",
            # cmap="viridis",
            edgecolor="none"
        )
        self.render_ax.view_init(
            elev=-60,
            azim=90
        )

        if self.show_axes_var.get():
            self.render_ax.set_axis_on()
            self.render_ax.set_xlabel("X")
            self.render_ax.set_ylabel("Y")
            self.render_ax.set_zlabel("Z")
        else:
            self.render_ax.set_axis_off()

        x_range = np.max(X) - np.min(X)
        y_range = np.max(Y) - np.min(Y)
        z_range = np.max(Z) - np.min(Z)

        self.render_ax.set_box_aspect(
            (x_range, y_range, z_range)
        )
        margin = 0.2

        self.render_ax.set_xlim(
            np.min(X) - margin,
            np.max(X) + margin
        )

        self.render_ax.set_ylim(
            np.min(Y) - margin,
            np.max(Y) + margin
        )

        self.render_ax.set_zlim(
            np.min(Z) - margin,
            np.max(Z) + margin
        )
        self.render_canvas.draw_idle()

    def _on_profile_selected(self, event=None):
        """Fill the c0..c8 value fields with a predefined profile's fitted
        coefficients. Setting each StringVar triggers the "write" trace set
        up in _build_feature_table, which redraws the curve.
        """
        coeffs = self.predefined_profiles.get(self.profile_var.get())
        if coeffs is None:
            return
        for name, value in zip(self._cheb_names, coeffs):
            self.value_vars[name].set(f"{value:.4f}")

    def _load_description_images(self):
        try:
            punching_img = Image.open(PUNCHING_PNG)
            punching_img.thumbnail((320, 320), Image.LANCZOS)

            drawing_img = Image.open(DRAWING_PNG)
            drawing_img.thumbnail((320, 320), Image.LANCZOS)

        except Exception as exc:
            self.punching_label.configure(
                text=f"Could not load images.\n\nReason: {exc}"
            )
            return

        self._punching_photo = ImageTk.PhotoImage(punching_img)
        self._drawing_photo = ImageTk.PhotoImage(drawing_img)

        self.punching_label.configure(
            image=self._punching_photo,
            text=""
        )

        self.drawing_label.configure(
            image=self._drawing_photo,
            text=""
        )

    # ------------------------------------------------------------------
    # Mode / model handling
    # ------------------------------------------------------------------
    def _on_mode_change(self):
        self.mode = next(m for m in MODES if m.label == self.mode_var.get())
        self.model_path_var.set(self.mode.default_model_path)
        self.maxiter_var.set(str(self.mode.default_maxiter))
        self.model = None
        self.output_names = list(self.mode.target_names)
        self.model_status_var.set("No model loaded")
        self._build_feature_table()
        self._update_results_chart(None)
        self._update_feature_combo()

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Select model file",
            filetypes=[("Joblib model", "*.joblib"), ("All files", "*.*")],
        )
        if path:
            self.model_path_var.set(path)

    def _load_model(self):
        path = self.model_path_var.get().strip()
        if not path:
            messagebox.showerror("Load model", "Please enter a path to a .joblib model file.")
            return
        if not os.path.isfile(path):
            self.model = None
            self.model_status_var.set("Model file not found")
            messagebox.showerror(
                "Load model",
                "No file exists at this path:\n\n"
                f"{path}\n\n"
                "Check that the path is correct (including the drive letter and "
                "file name) and that the file is reachable from this computer.",
            )
            return
        try:
            model = joblib.load(path)
        except Exception as exc:
            self.model = None
            self.model_status_var.set("Failed to load model")
            messagebox.showerror(
                "Load model",
                "The file was found but could not be loaded as a model.\n\n"
                f"Path: {path}\n"
                f"Reason: {exc}",
            )
            return

        self.model = model
        self.model_status_var.set(f"Model loaded ({os.path.basename(path)})")

        self._calibrate_outputs()
        self._update_feature_combo()
        self._update_shap_plot()

    def _calibrate_outputs(self):
        """Run one prediction with the current inputs to detect how many outputs
        the loaded model actually has, and label the target dropdown accordingly.

        The previously selected target is kept if it still makes sense (same
        name, or failing that the same position in the list) so that loading a
        model does not silently change what you were about to minimize unless
        the new model genuinely no longer has that output.
        """
        previous_selection = self.target_var.get()
        previous_names = self.output_names
        previous_index = previous_names.index(previous_selection) if previous_selection in previous_names else None

        try:
            row = self._read_input_row()
            df = pd.DataFrame([row], columns=self.mode.feature_names)
            prediction = self.model.predict(df)[0]
        except Exception as exc:
            self.output_names = list(self.mode.target_names)
            self.target_combo["values"] = self.output_names
            self._update_feature_combo()
            self._update_feature_combo()
            self._update_results_chart(None)
            messagebox.showwarning(
                "Load model",
                "The model loaded, but a test prediction with it failed.\n\n"
                f"This usually means the model does not match the selected input "
                f"set ('{self.mode.label}'). Double-check that you picked the "
                f"right input set for this model file.\n\n"
                f"Reason: {exc}",
            )
            return

        if len(prediction) == len(self.mode.target_names):
            self.output_names = list(self.mode.target_names)
        else:
            self.output_names = [f"output_{i}" for i in range(len(prediction))]

        self.target_combo["values"] = self.output_names
        self._update_results_chart(prediction)

        if previous_selection in self.output_names:
            self.target_var.set(previous_selection)
        elif previous_index is not None and previous_index < len(self.output_names):
            self.target_var.set(self.output_names[previous_index])
        else:
            default_index = min(2, len(self.output_names) - 1)
            self.target_var.set(self.output_names[default_index])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _log(self, message: str):
        self.results_text.configure(state="normal")
        self.results_text.insert("end", message + "\n")
        self.results_text.configure(state="disabled")
        self.results_text.see("end")

    def _read_input_row(self) -> dict[str, float]:
        values = {}
        for name in self.mode.feature_names:
            raw = self.value_vars[name].get().strip()
            if not raw:
                raise ValueError(f"The value for '{name}' is empty. Please enter a number.")
            try:
                values[name] = float(raw)
            except ValueError:
                raise ValueError(
                    f"'{raw}' is not a valid number for the value of '{name}'."
                ) from None
        return values

    def _read_bounds(self) -> list[tuple[float, float]]:
        bounds = []
        for name in self.mode.feature_names:
            raw_low = self.low_vars[name].get().strip()
            raw_high = self.high_vars[name].get().strip()
            try:
                low = float(raw_low)
            except ValueError:
                raise ValueError(
                    f"'{raw_low}' is not a valid number for the lower bound of '{name}'."
                ) from None
            try:
                high = float(raw_high)
            except ValueError:
                raise ValueError(
                    f"'{raw_high}' is not a valid number for the upper bound of '{name}'."
                ) from None
            if low > high:
                raise ValueError(
                    f"The lower bound ({low:g}) is greater than the upper bound "
                    f"({high:g}) for '{name}'. The lower bound must not exceed the "
                    f"upper bound."
                )
            bounds.append((low, high))
        return bounds

    def _format_prediction(self, prediction) -> str:
        names = self.output_names if len(self.output_names) == len(prediction) else [
            f"output_{i}" for i in range(len(prediction))
        ]
        return "\n".join(f"  {name}: {value:.4f}" for name, value in zip(names, prediction))

    def _update_results_chart(self, prediction) -> None:
        """Redraw the bar chart of predicted strain values next to the
        results text. Called with prediction=None to show a placeholder
        before any prediction has been made.
        """
        self.results_ax.clear()

        if prediction is None or len(self.output_names) != len(prediction):
            self.results_ax.axis("off")
            self.results_ax.text(
                0.5, 0.5, "No prediction yet",
                ha="center", va="center", transform=self.results_ax.transAxes,
                fontsize=9, color="gray",
            )
            self.results_canvas.draw_idle()
            return

        label_map = {
            "segment_1_strain": "s_1",
            "segment_2_strain": "s_2",
            "segment_3_strain": "s_3",
        }
        
        positions = range(len(prediction))
        bars = self.results_ax.bar(positions, prediction, color="#4C72B0")
        self.results_ax.bar_label(bars, fmt="%.4f", fontsize=7, padding=2)
        self.results_ax.set_ylim(top=1.05, bottom=0.6)
        self.results_ax.axhline(0, color="black", linewidth=0.8)
        self.results_ax.set_xticks(list(positions))
        self.results_ax.set_xticklabels([label_map.get(name, name) for name in self.output_names], rotation=0, ha="center", fontsize=7)
        self.results_ax.set_title("", fontsize=9)
        self.results_ax.tick_params(axis="y", labelsize=7)
        self.results_ax.margins(y=0.15)
        self.results_figure.tight_layout()
        self.results_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _predict(self):
        if self.model is None:
            messagebox.showerror("Predict", "Please load a model first (see the 'Model' section at the top).")
            return
        try:
            row = self._read_input_row()
        except ValueError as exc:
            messagebox.showerror("Predict", str(exc))
            return

        df = pd.DataFrame([row], columns=self.mode.feature_names)
        try:
            prediction = self.model.predict(df)[0]
        except Exception as exc:
            messagebox.showerror(
                "Predict",
                "The model could not produce a prediction for these inputs.\n\n"
                f"This can happen if the loaded model does not match the selected "
                f"input set ('{self.mode.label}'). Double-check that you picked "
                f"the right input set for this model file.\n\n"
                f"Reason: {exc}",
            )
            return

        self._log("Prediction:\n" + self._format_prediction(prediction))
        self._update_results_chart(prediction)

    def _optimize(self):
        if self.model is None:
            messagebox.showerror("Tool design optimization", "Please load a model first (see the 'Model' section at the top).")
            return
        try:
            bounds = self._read_bounds()
        except ValueError as exc:
            messagebox.showerror("Tool design optimization", str(exc))
            return
        try:
            maxiter = int(self.maxiter_var.get().strip())
            if maxiter <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Tool design optimization",
                "'Max iterations' must be a whole number greater than 0.",
            )
            return

        target_name = self.target_var.get()
        if not target_name or target_name not in self.output_names:
            messagebox.showerror(
                "Tool design optimization",
                "Please choose a valid target to minimize from the dropdown.",
            )
            return
        target_index = self.output_names.index(target_name)
        feature_names = self.mode.feature_names

        self.predict_btn.configure(state="disabled")
        self.optimize_btn.configure(state="disabled")
        self._log(f"Searching for best inputs (minimizing '{target_name}')...")

        def objective(x):
            df = pd.DataFrame([x], columns=feature_names)
            return self.model.predict(df)[0, target_index]

        # x0 = np.array([(low + high) / 2 for low, high in bounds])
        x0 = np.array([50] * len(feature_names))

        def worker():
            try:
                result = minimize(
                    objective,
                    x0,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": maxiter},
                )
                error = None
            except Exception as exc:
                result = None
                error = exc
            self.after(0, lambda: self._on_optimize_done(result, error, target_name))

        threading.Thread(target=worker, daemon=True).start()

    def _on_optimize_done(self, result, error, target_name):
        self.predict_btn.configure(state="normal")
        self.optimize_btn.configure(state="normal")

        if error is not None:
            messagebox.showerror(
                "Tool design optimization",
                "The search failed while asking the model for predictions.\n\n"
                f"This can happen if the loaded model does not match the selected "
                f"input set ('{self.mode.label}').\n\n"
                f"Reason: {error}",
            )
            self._log(f"Search failed: {error}")
            return

        for name, value in zip(self.mode.feature_names, result.x):
            self.value_vars[name].set(f"{value:.4f}")

        df = pd.DataFrame([result.x], columns=self.mode.feature_names)
        prediction = self.model.predict(df)[0]

        lines = [f"Best inputs found (minimized '{target_name}' = {result.fun:.4f}):"]
        lines += [f"  {name}: {value:.4f}" for name, value in zip(self.mode.feature_names, result.x)]
        lines.append("Predicted outputs at best inputs:")
        lines.append(self._format_prediction(prediction))
        self._log("\n".join(lines))
        self._update_results_chart(prediction)

if __name__ == "__main__":
    App().mainloop()