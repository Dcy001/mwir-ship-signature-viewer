#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive MWIR ship infrared signature visualisation and analysis tool based
on Dash and Plotly.

Run:
  python viewer/mwir_ship_signature_viewer.py
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

try:
    import comm  # type: ignore

    class _V4DashDummyComm:
        def on_msg(self, *args, **kwargs): return None
        def send(self, *args, **kwargs): return None
        def close(self, *args, **kwargs): return None

    comm.create_comm = lambda *args, **kwargs: _V4DashDummyComm()
except Exception:
    pass

from dash import Dash, dcc, html, Input, Output, State, ctx, callback_context, no_update
from dash.exceptions import PreventUpdate

# -----------------------------
# Global Data
# -----------------------------
class GlobalDataManager:
    def __init__(self):
        self.mesh_data = None
        self.sea_mesh_data = None
        self.datasets = {"temp": None, "leave": None, "sensor": None}
        self.scheme_datasets = {
            "base": {"temp": None, "leave": None, "sensor": None},
            "adaptive": {"temp": None, "leave": None, "sensor": None},
            "static": {"temp": None, "leave": None, "sensor": None},
        }
        self.scheme_times = {"base": None, "adaptive": None, "static": None}
        self.mesh_filename = "Not loaded"
        self.sea_filename = "Not loaded"
        self.filenames = {"temp": "Not loaded", "leave": "Not loaded", "sensor": "Not loaded"}
        self.scheme_filenames = {
            "base": {"temp": "Not loaded", "leave": "Not loaded", "sensor": "Not loaded"},
            "adaptive": {"temp": "Not loaded", "leave": "Not loaded", "sensor": "Not loaded"},
            "static": {"temp": "Not loaded", "leave": "Not loaded", "sensor": "Not loaded"},
        }
        self.times = []
        self.sea_temp_values = None
        self.sea_temp_times = None
        self.sea_temp_global = (np.nan, np.nan)
        self.sea_leave_values = None
        self.sea_sensor_values = None
        self.sea_glint_values = None
        self.sea_leave_global = (np.nan, np.nan)
        self.sea_sensor_global = (np.nan, np.nan)
        self.sea_glint_global = (np.nan, np.nan)
        self.sea_ship_dist_fac = None
        self.sea_elem_normals = None
        self.sea_centroids_m = None
        self.sea_scale_factor = 1.0
        self.sea_level_m = np.nan
        # Wake-tuning controls (runtime-adjustable from UI)
        self.wake_mix_gain_scale = 1.0
        self.wake_hot_scale = 1.0
        self.wake_eps_delta = 0.03
        self.wake_last_diag = {}
        self.wake_ref_last_diag = {}
        self.wake_runtime_rebuilt_last = False
        # Sea -> ship feedback writeback (added to ship datasets at runtime)
        self.ship_fb_temp = None
        self.ship_fb_leave = None
        self.ship_fb_sensor = None
        # Natural-environment time series (TAITherm export)
        self.env_df = None
        self.env_times = None
        self.env_filename = "Not loaded"

        # MWIR (3-5 um) spectral chain inputs (optional; for plume radiance)
        self.rsr_w_um = None
        self.rsr_R = None
        self.rsr_filename = "Not loaded"
        self.atmos_times = None
        self.atmos_lambda_um = None
        self.atmos_tau = None
        self.atmos_Lpath = None
        self.atmos_Ldown = None
        self.atmos_filename = "Not loaded"
        self.atmos_profiles = {}
        self.atmos_base_filename = "Not loaded"
        self.atmos_fog_adaptive_filename = "Not loaded"
        self.atmos_fog_static_filename = "Not loaded"

        # Precomputed MWIR cache: response-weighted integrals + Planck lookup
        self.mwir = None
        self.mwir_base = None
        self.mwir_fog_adaptive = None
        self.mwir_fog_static = None
        # Packaged MWIR resource dependencies and mode isolation.
        self.v4_mode = "strict"
        self.v4_paths = {}
        self.v4_atmos_meta = {}
        self.v4_atmos_meta_by_scheme = {}
        self.v4_solar_df = None
        self.v4_water_nk_df = None
        self.v4_ship_frame_meta = {}
        self.v4_ship_pose_df = None
        self.v4_ship_pose_times = None
        self.v4_current_df = None
        self.v4_current_times = None
        self.v4_wake_params = {}
        self.v4_foam_props = {}
        self.v4_ship_optics_df = None
        self.v4_ship_brdf_df = None
        self.v4_ship_brdf_by_pid = {}
        self.v4_sea_optics = {}
        self.v4_water_transport = {}
        self.v4_exhaust_df = None
        self.v4_exhaust_times = None
        self.v4_stack_geometry = {}
        self.v4_plume_kappa = {}
        self.v4_builtin_status = "MWIR resources not loaded"
        self.v4_glint_time_hint = None
        self.v4_rsr_duplicate_count = 0
        self.v4_time_alignment_mode = "strict"
        self.ship_elem_pid_map = {}
        self.ship_elem_pid_array = None
        self.ship_glint_last_diag = {}
        self.plume_temp_source_last_diag = {}
        self.fog_strategy = "none"
        self.fog_overlay_enable = False
        self.ship_wet_brdf_enable = False
        self.wet_brdf_last_diag = {}
        self.fog_zone_last_diag = {}
        self.builtin_file_last_diag = {}
        self.v4_builtin_resource_bindings = {}
        self.fog_dsd_by_scheme = {}
        self.fog_summary_df = None
        self.fog_optical_diag_df = None
        self.optional_strategy_status = ""
        self._sea_runtime_signature = None
        self._wetness_cache = {}
        self._ship_zone_cache = None

G_DATA = GlobalDataManager()

V4_ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = V4_ROOT.parent
V4_SEARCH_ROOTS = (
    V4_ROOT,
    RELEASE_ROOT,
    RELEASE_ROOT / "software_test",
    RELEASE_ROOT / "software_test" / "Tem",
    RELEASE_ROOT / "software_test" / "Leave",
    RELEASE_ROOT / "software_test" / "Sensor",
)
V4_DEFAULT_FILES = {
    "solar": ("solar_spectral_irradiance.csv",),
    "water_nk": ("water_nk_3_5um.csv",),
    "ship_frame": ("ship_frame_meta_final.json",),
    "pose": ("ship_pose_timeseries_final.csv",),
    "current": ("surface_current_timeseries_final.csv",),
    "wake": ("wake_source_params_final.json",),
    "foam": ("foam_optical_thermal_props_final.json",),
    "ship_optics": ("ship_surface_optics_3_5um_final.csv",),
    "ship_brdf": ("ship_surface_brdf_3_5um_pid_expanded.csv", "ship_surface_brdf_3_5um_pid_expanded(1).csv", "ship_surface_brdf_3_5um_pid_expanded (1).csv"),
    "sea_optics": ("sea_surface_optics_3_5um_final.json",),
    "water_transport": ("water_transport_props_3_5um_final.json",),
    "exhaust": ("exhaust_source_timeseries_final.csv",),
    "stack": ("stack_outlet_geometry_final.json",),
    "plume_kappa": ("plume_mwir_effective_kappa_final.json",),
    "env": ("enviroment.csv",),
    "rsr": ("Spectral response curves.csv",),
}

BUILTIN_RESOURCE_BINDINGS = {
    "mapping.name_elem": {
        "exact": ("model_name_elem_mapping_v1.csv",),
        "fallback": (),
    },
    "brdf.ship": {
        "exact": ("ship_surface_brdf_3_5um_pid_expanded.csv",),
        "fallback": ("ship_surface_brdf_3_5um_pid_expanded(1).csv", "ship_surface_brdf_3_5um_pid_expanded (1).csv"),
    },
    "fog.mod.summary": {
        "exact": ("fog_on_atmos_modification_summary_v6.csv",),
        "fallback": (),
    },
    "fog.optical.diag": {
        "exact": ("fog_on_atmos_optical_depth_diagnostics_v6.csv",),
        "fallback": (),
    },
    "base": {
        "temp": {
            "exact": ("result_modify_pid7_9_10_shipdriven_v2.csv",),
            "fallback": ("result_modify_pid7_9_10_shipdriven_v2 (1).csv", "result_modify_pid7_9_10_shipdriven_v2 (2).csv"),
        },
        "leave": {
            "exact": ("leave_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv",),
            "fallback": ("leave_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3 (1).csv", "leave_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3 (2).csv"),
        },
        "sensor": {
            "exact": ("sensor_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv",),
            "fallback": ("sensor_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3 (1).csv", "sensor_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3 (2).csv"),
        },
        "atmos": {
            "exact": ("atmos_timevarying_spectral_3_5um_param_regen.csv",),
            "fallback": ("atmos_timevarying_spectral_3_5um_param_regen (1).csv", "atmos_timevarying_spectral_3_5um_param_regen (2).csv"),
        },
        "meta": {
            "exact": ("atmos_timevarying_spectral_3_5um_param_regen_final.meta.json",),
            "fallback": ("atmos_timevarying_spectral_3_5um_param_regen (1)_final.meta.json", "atmos_timevarying_spectral_3_5um_param_regen (2)_final.meta.json"),
        },
    },
    "adaptive": {
        "temp": {
            "exact": ("spray_after_surface_temperature_estimate_V10_2_sc_hullfilm_reinforced.csv",),
            "fallback": (),
        },
        "leave": {
            "exact": ("leave_radiance_3_5um_RSR_timevarying_spectral_adaptive_dual_loop_v6.csv",),
            "fallback": (),
        },
        "sensor": {
            "exact": ("sensor_radiance_3_5um_RSR_timevarying_spectral_adaptive_dual_loop_v6.csv",),
            "fallback": (),
        },
        "atmos": {
            "exact": ("atmos_timevarying_spectral_3_5um_param_regen_fog_on_adaptive_dual_loop_v6.csv",),
            "fallback": (),
        },
        "meta": {
            "exact": ("atmos_timevarying_spectral_3_5um_param_regen_fog_on_adaptive_dual_loop_v6.meta.json",),
            "fallback": (),
        },
        "dsd": {
            "exact": ("fog_inferred_dsd_adaptive_dual_loop_v6.csv",),
            "fallback": (),
        },
    },
    "static": {
        "temp": {
            "exact": ("spray_after_surface_temperature_static_zoned_mapping_corrected_weaker.csv",),
            "fallback": (),
        },
        "leave": {
            "exact": ("leave_radiance_3_5um_RSR_timevarying_spectral_static_regional_baseline_v6.csv",),
            "fallback": (),
        },
        "sensor": {
            "exact": ("sensor_radiance_3_5um_RSR_timevarying_spectral_static_regional_baseline_v6.csv",),
            "fallback": (),
        },
        "atmos": {
            "exact": ("atmos_timevarying_spectral_3_5um_param_regen_fog_on_static_regional_baseline_v6.csv",),
            "fallback": (),
        },
        "meta": {
            "exact": ("atmos_timevarying_spectral_3_5um_param_regen_fog_on_static_regional_baseline_v6.meta.json",),
            "fallback": (),
        },
        "dsd": {
            "exact": ("fog_inferred_dsd_static_regional_baseline_v6.csv",),
            "fallback": (),
        },
    },
}

FOG_STRATEGY_TO_SCHEME = {
    "none": "base",
    "adaptive": "adaptive",
    "static": "static",
}

def _v4_candidate_paths(name: str):
    seen = set()
    for root in V4_SEARCH_ROOTS:
        p = (Path(root) / str(name)).resolve()
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        yield p


def _v4_find_file(name: str) -> Optional[Path]:
    for p in _v4_candidate_paths(name):
        if p.exists():
            return p
    return None


def _v4_resolve_file(key: str) -> Path:
    for name in V4_DEFAULT_FILES[key]:
        p = _v4_find_file(name)
        if p is not None:
            return p
    raise FileNotFoundError(f"Missing required local resource '{key}'; tried {V4_DEFAULT_FILES[key]}")


def resolve_required_file(logical_name: str, exact_candidates, fallback_candidates=None) -> Dict[str, Any]:
    exact_candidates = tuple(str(x) for x in (exact_candidates or ()))
    fallback_candidates = tuple(str(x) for x in (fallback_candidates or ()))
    tried = []
    for match_kind, candidates in (("exact", exact_candidates), ("fallback", fallback_candidates)):
        for name in candidates:
            tried.append(name)
            p = _v4_find_file(str(name))
            if p is not None:
                warning = ""
                if match_kind != "exact":
                    warning = f"{logical_name} resolved via fallback candidate '{name}'"
                info = {
                    "logical_name": str(logical_name),
                    "path": p,
                    "resolved_filename": p.name,
                    "match_kind": match_kind,
                    "requested_candidates": list(exact_candidates),
                    "fallback_candidates": list(fallback_candidates),
                    "warning": warning,
                }
                G_DATA.builtin_file_last_diag[str(logical_name)] = {
                    "resolved_filename": p.name,
                    "match_kind": match_kind,
                    "requested_candidates": list(exact_candidates),
                    "fallback_candidates": list(fallback_candidates),
                    "warning": warning,
                }
                return info
    raise FileNotFoundError(
        f"Required resource '{logical_name}' not found. exact={list(exact_candidates)} fallback={list(fallback_candidates)} tried={tried}"
    )


def resolve_optional_file(logical_name: str, exact_candidates, fallback_candidates=None) -> Optional[Dict[str, Any]]:
    try:
        return resolve_required_file(logical_name, exact_candidates, fallback_candidates)
    except FileNotFoundError as exc:
        exact_candidates = tuple(str(x) for x in (exact_candidates or ()))
        fallback_candidates = tuple(str(x) for x in (fallback_candidates or ()))
        G_DATA.builtin_file_last_diag[str(logical_name)] = {
            "resolved_filename": "Not available",
            "match_kind": "missing",
            "requested_candidates": list(exact_candidates),
            "fallback_candidates": list(fallback_candidates),
            "warning": str(exc),
        }
        return None

def _v4_read_csv(path: Path, **kwargs) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except Exception as exc:
            last = exc
    raise ValueError(f"Cannot read {path.name}: {last}")

def _v4_pick_col(df: pd.DataFrame, choices, contains=None, required=True):
    cols = list(df.columns)
    lows = {c: str(c).strip().lower() for c in cols}
    for choice in choices or []:
        want = str(choice).strip().lower()
        for c in cols:
            if lows[c] == want:
                return c
    for needle in contains or []:
        n = str(needle).lower()
        for c in cols:
            if n in lows[c]:
                return c
    if required:
        raise KeyError(f"Missing column {choices or contains}; actual={cols[:12]}")
    return None

def _v4_parse_times(series) -> pd.DatetimeIndex:
    out = pd.to_datetime(series, errors="coerce")
    if out.isna().all():
        raise ValueError("V4 time parsing failed")
    return pd.DatetimeIndex(out)

def _v4_time_index(ref_times, query_times, mode: Optional[str] = None) -> np.ndarray:
    mode = str(mode or getattr(G_DATA, "v4_time_alignment_mode", "strict")).lower()
    ref = pd.DatetimeIndex(ref_times)
    qry = pd.DatetimeIndex(query_times)
    if mode == "strict":
        mp = {pd.Timestamp(t).to_datetime64(): i for i, t in enumerate(ref)}
        idx = []
        for t in qry:
            key = pd.Timestamp(t).to_datetime64()
            if key not in mp:
                raise ValueError(f"V4 strict time alignment failed at {t}")
            idx.append(mp[key])
        return np.asarray(idx, dtype=int)
    out = ref.get_indexer(qry, method="nearest").astype(int)
    if np.any(out < 0):
        raise ValueError("V4 relaxed nearest time alignment failed")
    return out

def _v4_norm(v, axis=-1):
    arr = np.asarray(v, dtype=float)
    n = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(n, 1e-12)

# -----------------------------
# Color Scales
# -----------------------------
IR_COLOR_SCALES = {
    "WhiteHot": [[0.0, "rgb(0,0,0)"], [1.0, "rgb(255,255,255)"]],
    "IronRed": [[0.0, "rgb(0,0,0)"], [0.15, "rgb(30,0,60)"], [0.3, "rgb(113,0,172)"], [0.45, "rgb(219,0,0)"], [0.6, "rgb(255,100,0)"], [0.75, "rgb(255,210,0)"], [1.0, "rgb(255,255,255)"]],
    "Lava": [[0.0, "rgb(0,0,0)"], [0.2, "rgb(50,0,0)"], [0.4, "rgb(160,0,0)"], [0.6, "rgb(255,80,0)"], [0.8, "rgb(255,200,0)"], [1.0, "rgb(255,255,255)"]],
    "HotIron": [[0.0, "rgb(0,0,255)"], [0.5, "rgb(128,0,128)"], [1.0, "rgb(255,0,0)"]],
    "Medical": [[0.0, "rgb(0,0,0)"], [0.1, "rgb(0,0,255)"], [0.25, "rgb(0,255,255)"], [0.5, "rgb(0,255,0)"], [0.75, "rgb(255,255,0)"], [1.0, "rgb(255,0,0)"]],
    "Arctic": [[0.0, "rgb(0,0,60)"], [0.2, "rgb(0,60,180)"], [0.4, "rgb(0,180,255)"], [0.6, "rgb(150,150,150)"], [0.8, "rgb(255,200,50)"], [1.0, "rgb(255,50,50)"]],
    "BlueWhiteRed": [[0.00, "rgb(8,20,188)"], [0.10, "rgb(46,59,208)"], [0.22, "rgb(95,109,228)"], [0.34, "rgb(148,157,241)"], [0.46, "rgb(207,212,248)"], [0.53, "rgb(246,246,248)"], [0.63, "rgb(248,224,230)"], [0.75, "rgb(252,182,192)"], [0.86, "rgb(255,126,142)"], [1.00, "rgb(255,0,0)"]],
    "Isotherm": [[0.0, "rgb(0,0,0)"], [0.7, "rgb(255,255,255)"], [0.71, "rgb(255,0,0)"], [1.0, "rgb(255,0,0)"]]
}

# -----------------------------
# Plume helpers (colorscale sampling)
# -----------------------------
def _parse_rgb(s: str):
    m = re.match(r"rgb\((\d+),(\d+),(\d+)\)", s.replace(' ', ''))
    if not m:
        return (220, 220, 220)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))

def _sample_colorscale(scale, u: float):
    """scale: Plotly colorscale like [[pos,'rgb(r,g,b)'],...]; u in [0,1]."""
    u = float(np.clip(u, 0.0, 1.0))
    if not scale:
        return (220, 220, 220)
    # ensure sorted
    pts = sorted([(float(p), c) for p, c in scale], key=lambda x: x[0])
    if u <= pts[0][0]:
        return _parse_rgb(pts[0][1])
    if u >= pts[-1][0]:
        return _parse_rgb(pts[-1][1])
    for (p0, c0), (p1, c1) in zip(pts[:-1], pts[1:]):
        if p0 <= u <= p1:
            t = 0.0 if p1 == p0 else (u - p0) / (p1 - p0)
            r0, g0, b0 = _parse_rgb(c0)
            r1, g1, b1 = _parse_rgb(c1)
            r = int(round(r0 + (r1 - r0) * t))
            g = int(round(g0 + (g1 - g0) * t))
            b = int(round(b0 + (b1 - b0) * t))
            return (r, g, b)
    return _parse_rgb(pts[-1][1])

def rgb_from_cmap(cmap_name: str, u: float, alpha: float = 1.0) -> str:
    """Return an rgba() string sampled from a named palette (0<=u<=1).
    Used by plume particles so the colouring matches the ship variable palette.
    """
    name = str(cmap_name or "").strip()
    if name not in IR_COLOR_SCALES:
        name = "IronRed" if "IronRed" in IR_COLOR_SCALES else next(iter(IR_COLOR_SCALES))
    rgb = _sample_colorscale(IR_COLOR_SCALES[name], float(u))
    a = float(np.clip(alpha, 0.0, 1.0))
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{a:.4f})"

MESH_LIGHTING_FLAT = dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=1.0, fresnel=0.0)

# Physical sun-glint gate (no empirical daytime-strength threshold):
# enable glint when the sun is above horizon and direct beam is positive.
GLINT_ENABLE_MAX_SUN_ZENITH_DEG = 90.0
GLINT_ENABLE_MIN_DIRECT_BEAM_WM2 = 0.0

# -----------------------------
# Parsing
# -----------------------------
def parse_nastran_buffer(content_stream, unit: str = "auto"):
    node_xyz = {}
    quad_elems = {}
    tri_elems = {}
    for raw in content_stream:
        line = raw.strip()
        if not line or line.startswith("$"): continue
        if line.startswith("GRID"):
            parts = [p.strip() for p in line.split(",")]
            try: node_xyz[int(parts[1])] = (float(parts[3]), float(parts[4]), float(parts[5]))
            except: continue
        elif line.startswith("CQUAD4"):
            parts = [p.strip() for p in line.split(",")]
            try: quad_elems[int(parts[1])] = (int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6]))
            except: continue
        elif line.startswith("CTRIA3"):
            parts = [p.strip() for p in line.split(",")]
            try: tri_elems[int(parts[1])] = (int(parts[3]), int(parts[4]), int(parts[5]))
            except: continue

    if not node_xyz: raise ValueError("No GRID nodes.")
    all_nodes = sorted(node_xyz.keys())
    verts = np.array([node_xyz[n] for n in all_nodes], dtype=float)
    nid_to_vid = {nid: i for i, nid in enumerate(all_nodes)}
    elem_ids = sorted(list(set(quad_elems.keys()) | set(tri_elems.keys())))
    elem_centroids = np.zeros((len(elem_ids), 3), dtype=float)
    tri_i, tri_j, tri_k, tri_parent = [], [], [], []

    for idx, eid in enumerate(elem_ids):
        if eid in quad_elems:
            v = [nid_to_vid[x] for x in quad_elems[eid]]
            tri_i.extend([v[0], v[0]]); tri_j.extend([v[1], v[2]]); tri_k.extend([v[2], v[3]])
            tri_parent.extend([eid, eid])
            elem_centroids[idx, :] = verts[v, :].mean(axis=0)
        else:
            v = [nid_to_vid[x] for x in tri_elems[eid]]
            tri_i.append(v[0]); tri_j.append(v[1]); tri_k.append(v[2])
            tri_parent.append(eid)
            elem_centroids[idx, :] = verts[v, :].mean(axis=0)
    return (verts, np.array(tri_i), np.array(tri_j), np.array(tri_k), np.array(tri_parent), np.array(elem_ids), elem_centroids)


def _parse_nastran_elem_pid_map(lines) -> Dict[int, int]:
    """Parse shell element property IDs without changing the mesh tuple."""
    out: Dict[int, int] = {}
    for raw in lines:
        line = str(raw).strip()
        if not line or line.startswith("$"):
            continue
        if line.startswith(("CQUAD4", "CTRIA3")):
            parts = [p.strip() for p in line.split(",")]
            try:
                out[int(parts[1])] = int(parts[2])
            except Exception:
                continue
    return out


def _v4_update_ship_pid_array():
    if G_DATA.mesh_data is None:
        G_DATA.ship_elem_pid_array = None
        G_DATA._ship_zone_cache = None
        return None
    elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    if not G_DATA.ship_elem_pid_map:
        candidate_paths = list(_v4_candidate_paths(str(G_DATA.mesh_filename))) + list(_v4_candidate_paths("model.nas"))
        for p in candidate_paths:
            if p.exists():
                try:
                    G_DATA.ship_elem_pid_map = _parse_nastran_elem_pid_map(p.read_text(encoding="utf-8", errors="ignore").splitlines())
                    break
                except Exception:
                    pass
    G_DATA.ship_elem_pid_array = np.array([int(G_DATA.ship_elem_pid_map.get(int(eid), -1)) for eid in elem_ids], dtype=int)
    G_DATA._ship_zone_cache = None
    G_DATA._wetness_cache = {}
    return G_DATA.ship_elem_pid_array

def build_wireframe_edges(tri_i, tri_j, tri_k, verts):
    edges = set()
    for a, b, c in zip(tri_i, tri_j, tri_k):
        edges.add(tuple(sorted((a, b)))); edges.add(tuple(sorted((b, c)))); edges.add(tuple(sorted((c, a))))
    xs, ys, zs = [], [], []
    for a, b in edges:
        xs.extend([verts[a,0], verts[b,0], None]); ys.extend([verts[a,1], verts[b,1], None]); zs.extend([verts[a,2], verts[b,2], None])
    return np.array(xs), np.array(ys), np.array(zs)


def _fill_cell_nans_simple(cell_vals: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    """Fill NaN cell values for rendering to avoid Mesh3d holes."""
    arr = np.asarray(cell_vals, dtype=float).copy()
    bad = ~np.isfinite(arr)
    if not np.any(bad):
        return arr
    good = np.isfinite(arr)
    if np.any(good):
        fill_v = float(np.nanmedian(arr[good]))
    else:
        fill_v = float(fallback)
    arr[bad] = fill_v
    return arr


def _fill_cell_nans_neighbor(cell_vals: np.ndarray, tri_i, tri_j, tri_k, n_verts: int, max_iter: int = 10, fallback: float = 0.0) -> np.ndarray:
    """Fill NaN cells from neighboring triangles (via shared vertices)."""
    arr = np.asarray(cell_vals, dtype=float).copy()
    if arr.size < 1:
        return arr
    finite = np.isfinite(arr)
    if np.all(finite):
        return arr

    n_v = int(max(n_verts, int(np.max([np.max(tri_i), np.max(tri_j), np.max(tri_k)]) + 1)))
    for _ in range(int(max_iter)):
        miss = ~finite
        if not np.any(miss):
            break
        v_sum = np.zeros((n_v,), dtype=float)
        v_cnt = np.zeros((n_v,), dtype=float)
        if np.any(finite):
            fv = arr[finite]
            np.add.at(v_sum, tri_i[finite], fv)
            np.add.at(v_sum, tri_j[finite], fv)
            np.add.at(v_sum, tri_k[finite], fv)
            np.add.at(v_cnt, tri_i[finite], 1.0)
            np.add.at(v_cnt, tri_j[finite], 1.0)
            np.add.at(v_cnt, tri_k[finite], 1.0)
        else:
            break

        vi = v_cnt[tri_i]
        vj = v_cnt[tri_j]
        vk = v_cnt[tri_k]
        si = np.where(vi > 0, v_sum[tri_i] / np.maximum(vi, 1e-12), 0.0)
        sj = np.where(vj > 0, v_sum[tri_j] / np.maximum(vj, 1e-12), 0.0)
        sk = np.where(vk > 0, v_sum[tri_k] / np.maximum(vk, 1e-12), 0.0)
        cnt_tri = (vi > 0).astype(float) + (vj > 0).astype(float) + (vk > 0).astype(float)
        est = (si + sj + sk) / np.maximum(cnt_tri, 1.0)
        upd = miss & (cnt_tri > 0)
        if not np.any(upd):
            break
        arr[upd] = est[upd]
        finite[upd] = True

    if not np.all(finite):
        arr = _fill_cell_nans_simple(arr, fallback=fallback)
    return arr


def _fill_vertex_nans_from_mesh(vertex_vals: np.ndarray, tri_i, tri_j, tri_k, max_iter: int = 6, fallback: float = 0.0) -> np.ndarray:
    """Diffuse finite neighbours into NaN vertices to prevent missing patches."""
    arr = np.asarray(vertex_vals, dtype=float).copy()
    if arr.size < 1:
        return arr
    finite = np.isfinite(arr)
    if np.all(finite):
        return arr

    if np.any(finite):
        fill_v = float(np.nanmedian(arr[finite]))
    else:
        fill_v = float(fallback)
    arr[~finite] = fill_v

    u_idx = np.concatenate([tri_i, tri_j, tri_k, tri_j, tri_k, tri_i])
    v_idx = np.concatenate([tri_j, tri_k, tri_i, tri_i, tri_j, tri_k])

    for _ in range(int(max_iter)):
        miss = ~finite
        if not np.any(miss):
            break
        src_ok = finite[v_idx]
        if not np.any(src_ok):
            break
        n_sum = np.zeros(arr.shape[0], dtype=float)
        n_cnt = np.zeros(arr.shape[0], dtype=float)
        np.add.at(n_sum, u_idx[src_ok], arr[v_idx][src_ok])
        np.add.at(n_cnt, u_idx[src_ok], 1.0)
        upd = miss & (n_cnt > 0)
        if not np.any(upd):
            break
        arr[upd] = n_sum[upd] / n_cnt[upd]
        finite[upd] = True

    if not np.all(finite):
        arr[~finite] = fill_v
    return arr


def _apply_filmic_tone(values: np.ndarray, cmin: float, cmax: float, lift: float = 0.12, gamma: float = 0.78, contrast: float = 1.10, shoulder: float = 0.16) -> np.ndarray:
    """
    Filmic tone remap in [cmin, cmax] to lift shadows and preserve highlights.
    This is display-only mapping for cinematic readability.
    """
    arr = np.asarray(values, dtype=float).copy()
    ok = np.isfinite(arr)
    if not np.any(ok):
        return arr
    c0 = float(cmin)
    c1 = float(cmax)
    if (not np.isfinite(c0)) or (not np.isfinite(c1)) or c1 <= c0:
        return arr

    u = np.clip((arr[ok] - c0) / max(c1 - c0, 1e-12), 0.0, 1.0)
    # shadow lift
    u = np.clip((u + float(lift)) / (1.0 + float(lift)), 0.0, 1.0)
    # mild contrast around mid gray
    mid = 0.5
    u = np.clip((u - mid) * float(contrast) + mid, 0.0, 1.0)
    # soft shoulder compression near highlights
    sh = float(np.clip(shoulder, 1e-4, 0.85))
    u = u / (u + sh * (1.0 - u) + 1e-12)
    # gamma (<1 brightens mids)
    u = np.power(np.clip(u, 0.0, 1.0), float(np.clip(gamma, 0.45, 1.3)))
    arr[ok] = c0 + u * (c1 - c0)
    return arr

def parse_csv_buffer(content_stream, elem_ids_mesh):
    df = pd.read_csv(content_stream)
    if df.shape[0] < 2 or "Time" not in df.columns: raise ValueError("Invalid CSV")
    meta_row = df.iloc[0].to_dict()
    df = df.iloc[1:].reset_index(drop=True)
    times = pd.to_datetime(df["Time"], errors="coerce")
    if times.isna().any(): times = pd.to_datetime(df["Time"].astype(str), format="%b %d, %Y %H:%M:%S", errors="coerce")
    cols = [f"Elem {eid}" for eid in elem_ids_mesh]
    vals = df.reindex(columns=cols).to_numpy(dtype=float)
    gmin, gmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    return pd.DatetimeIndex(times), vals, meta_row, gmin, gmax



def parse_env_csv_buffer(content_stream):
    """Parse TAITherm Natural Environment Export (comment lines start with '#')."""
    df = pd.read_csv(content_stream, comment="#")
    if df.shape[0] < 1:
        raise ValueError("Invalid Env CSV")
    # Normalise column names
    cols = {c: c.strip() for c in df.columns}
    df.rename(columns=cols, inplace=True)
    if "Date" not in df.columns:
        # Try common alternatives
        for c in df.columns:
            if c.lower() in ("time", "datetime", "date_time"):
                df.rename(columns={c: "Date"}, inplace=True)
                break
    if "Date" not in df.columns:
        raise ValueError("Env CSV missing Date column")
    times = pd.to_datetime(df["Date"], errors="coerce")
    if times.isna().any():
        times = pd.to_datetime(df["Date"].astype(str), errors="coerce")
    if times.isna().all():
        raise ValueError("Env CSV Date parsing failed")
    df.insert(0, "__time__", times)
    df = df.sort_values("__time__").reset_index(drop=True)
    return pd.DatetimeIndex(df["__time__"]), df



# -----------------------------
# MWIR (3-5 um) plume radiance helpers (optional)
# -----------------------------
_H = 6.62607015e-34
_C = 299792458.0
_KB = 1.380649e-23

def planck_B_lambda_um(lam_um: np.ndarray, T_K: np.ndarray) -> np.ndarray:
    """
    Spectral radiance B_lambda in [W m^-2 sr^-1 um^-1]
    lam_um: array of wavelengths in um
    T_K: temperature in Kelvin (broadcastable)
    """
    lam_m = lam_um * 1e-6
    a = 2.0 * _H * _C**2 / (lam_m**5)
    b = _H * _C / (lam_m * _KB * np.maximum(T_K, 1.0))
    expb = np.exp(np.clip(b, 1e-9, 700.0))
    B_per_m = a / (expb - 1.0)
    return B_per_m * 1e-6  # per um


_SEA_BB_TEMP_GRID_C = None
_SEA_BB_BAND_GRID = None


def _sea_band_blackbody_from_temp_c(temp_c: np.ndarray, mwir_cache=None, time_idx: Optional[int] = None) -> np.ndarray:
    """
    3-5 um response-weighted blackbody radiance.
    If MWIR cache exists, use its exact response; else use flat response integration.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    t_flat = t.reshape(-1)
    out = np.full_like(t_flat, np.nan, dtype=np.float64)
    valid = np.isfinite(t_flat)
    if not np.any(valid):
        return out.reshape(t.shape)

    if mwir_cache is not None and isinstance(mwir_cache, dict) and mwir_cache.get("B_band_grid") is not None:
        Tgrid = np.asarray(mwir_cache["Tgrid"], dtype=np.float64)
        Bgrid = np.asarray(mwir_cache["B_band_grid"], dtype=np.float64)
        Tv = t_flat[valid]
        out[valid] = np.interp(Tv, Tgrid, Bgrid)
        return out.reshape(t.shape)

    global _SEA_BB_TEMP_GRID_C, _SEA_BB_BAND_GRID
    if _SEA_BB_TEMP_GRID_C is None or _SEA_BB_BAND_GRID is None:
        Tgrid = np.arange(-20.0, 80.0 + 0.05, 0.1, dtype=np.float64)
        lam = np.linspace(3.0, 5.0, 161, dtype=np.float64)
        q = np.empty_like(lam)
        q[0] = 0.5 * (lam[1] - lam[0])
        q[-1] = 0.5 * (lam[-1] - lam[-2])
        q[1:-1] = 0.5 * (lam[2:] - lam[:-2])
        B = planck_B_lambda_um(lam[None, :], (Tgrid + 273.15)[:, None])
        _SEA_BB_TEMP_GRID_C = Tgrid
        _SEA_BB_BAND_GRID = (B * q[None, :]).sum(axis=1)

    Tv = t_flat[valid]
    out[valid] = np.interp(Tv, _SEA_BB_TEMP_GRID_C, _SEA_BB_BAND_GRID)
    return out.reshape(t.shape)


def parse_rsr_csv_buffer(content_stream):
    """
    Parse spectral response curve R(lambda).
    Tolerates the common TAITherm-style export where the first row is metadata.
    Returns (w_um, R) sorted by wavelength.
    """
    df = pd.read_csv(content_stream)
    if df.shape[0] < 3:
        raise ValueError("Invalid RSR CSV (too few rows).")
    # Prefer first two columns after skipping one metadata row
    sub = df.iloc[1:, :2].copy()
    sub.columns = ["w_um", "R"]
    sub["w_um"] = pd.to_numeric(sub["w_um"], errors="coerce")
    sub["R"] = pd.to_numeric(sub["R"], errors="coerce")
    sub = sub.dropna()
    w = sub["w_um"].to_numpy(dtype=np.float64)
    R = sub["R"].to_numpy(dtype=np.float64)
    if w.size < 10:
        # fall back: try any numeric columns
        num = df.apply(pd.to_numeric, errors="coerce")
        cand_cols = [c for c in num.columns if num[c].notna().sum() > 10]
        if len(cand_cols) >= 2:
            w = num[cand_cols[0]].dropna().to_numpy(dtype=np.float64)
            R = num[cand_cols[1]].dropna().to_numpy(dtype=np.float64)
    tmp = pd.DataFrame({"w": w, "R": R}).replace([np.inf, -np.inf], np.nan).dropna()
    G_DATA.v4_rsr_duplicate_count = int(len(tmp) - tmp["w"].nunique())
    if G_DATA.v4_rsr_duplicate_count:
        tmp = tmp.groupby("w", as_index=False)["R"].mean()
    idx = np.argsort(tmp["w"].to_numpy(dtype=np.float64))
    w = tmp["w"].to_numpy(dtype=np.float64)[idx]
    R = np.clip(tmp["R"].to_numpy(dtype=np.float64)[idx], 0.0, np.inf)
    return w, R


def parse_atmos_spectral_buffer(content_stream):
    """
    Parse time-varying spectral atmosphere CSV.
    Accepts either 'Date' or 'Time' column name (auto-compatible), plus:
      lambda_um (or any column containing 'lambda'), tau, Lpath, Ldown
    Returns:
      times (DatetimeIndex), lam (np.ndarray), tau_mat, Lpath_mat, Ldown_mat (each [nt, nl]).
    """
    df = pd.read_csv(content_stream)
    if df.shape[0] < 10:
        raise ValueError("Invalid atmosphere CSV (too few rows).")

    def pick_col(candidates, contains=None):
        cols = list(df.columns)
        low = {c: str(c).strip().lower() for c in cols}
        if candidates:
            for want in candidates:
                for c in cols:
                    if low[c] == want:
                        return c
        if contains:
            for c in cols:
                if contains in low[c]:
                    return c
        return None

    c_time = pick_col(["date", "time", "datetime", "date_time"], None)
    if c_time is None:
        # try more relaxed
        for c in df.columns:
            if str(c).strip().lower() in ("date", "time", "datetime", "date_time"):
                c_time = c
                break
    if c_time is None:
        raise ValueError("Atmosphere CSV missing Date/Time column.")

    c_lam = pick_col(["lambda_um"], "lambda")
    if c_lam is None:
        c_lam = pick_col(["w_um", "wavelength_um", "wavelength"], "wave")
    if c_lam is None:
        raise ValueError("Atmosphere CSV missing lambda (um) column.")

    c_tau = pick_col(["tau"], "tau")
    if c_tau is None:
        raise ValueError("Atmosphere CSV missing tau column.")

    c_Lpath = pick_col(["lpath_w_m2_sr_um", "lpath"], "lpath")
    if c_Lpath is None:
        raise ValueError("Atmosphere CSV missing Lpath column.")

    c_Ldown = pick_col(["ldown_w_m2_sr_um", "ldown"], "ldown")
    if c_Ldown is None:
        raise ValueError("Atmosphere CSV missing Ldown column.")

    out = df[[c_time, c_lam, c_tau, c_Lpath, c_Ldown]].copy()
    out.columns = ["Time", "lambda_um", "tau", "Lpath", "Ldown"]
    out["Time"] = pd.to_datetime(out["Time"], errors="coerce")
    if out["Time"].isna().all():
        raise ValueError("Atmosphere CSV Time parsing failed.")
    out["lambda_um"] = pd.to_numeric(out["lambda_um"], errors="coerce")
    out["tau"] = pd.to_numeric(out["tau"], errors="coerce")
    out["Lpath"] = pd.to_numeric(out["Lpath"], errors="coerce")
    out["Ldown"] = pd.to_numeric(out["Ldown"], errors="coerce")
    out = out.dropna()

    out = out.sort_values(["Time", "lambda_um"]).reset_index(drop=True)
    times = np.array(sorted(out["Time"].unique()), dtype="datetime64[ns]")
    lam = np.sort(out["lambda_um"].unique()).astype(np.float64)

    nt, nl = len(times), len(lam)
    if len(out) != nt * nl:
        raise ValueError(f"Atmosphere grid incomplete: rows={len(out)}, expected={nt * nl}")
    pv_tau = out.pivot(index="Time", columns="lambda_um", values="tau").reindex(index=pd.to_datetime(times), columns=lam)
    pv_lp = out.pivot(index="Time", columns="lambda_um", values="Lpath").reindex(index=pd.to_datetime(times), columns=lam)
    pv_ld = out.pivot(index="Time", columns="lambda_um", values="Ldown").reindex(index=pd.to_datetime(times), columns=lam)
    tau_mat = pv_tau.to_numpy(dtype=np.float64)
    Lpath_mat = pv_lp.to_numpy(dtype=np.float64)
    Ldown_mat = pv_ld.to_numpy(dtype=np.float64)
    if not (np.isfinite(tau_mat).all() and np.isfinite(Lpath_mat).all() and np.isfinite(Ldown_mat).all()):
        raise ValueError("Atmosphere grid has missing cells after strict pivot.")

    return pd.DatetimeIndex(times), lam, tau_mat, Lpath_mat, Ldown_mat


def build_mwir_cache(rsr_w_um, rsr_R, atmos_times, lam, tau_mat, Lpath_mat, Ldown_mat,
                     Tgrid_step_C=1.0, Tmin_C=-20.0, Tmax_C=700.0, atmos_meta: Optional[dict] = None):
    """
    Precompute response-weighted MWIR integrals and Planck lookup.
    Returns a dict used by plume rendering.
    """
    if rsr_w_um is None or rsr_R is None or atmos_times is None:
        return None
    lam = lam.astype(np.float64)
    # response on lambda grid
    R_lam = np.interp(lam, rsr_w_um, rsr_R, left=0.0, right=0.0).astype(np.float64)
    if not np.any(R_lam > 0):
        raise ValueError("RSR response has no overlap with atmosphere lambda grid.")
    meta = dict(atmos_meta or {})
    ldown_sem = str(meta.get("ldown_semantics", "radiance")).lower().strip()
    Ldown_use = np.asarray(Ldown_mat, dtype=np.float64) / math.pi if ldown_sem == "irradiance" else np.asarray(Ldown_mat, dtype=np.float64)

    # trapezoid-like weights via half-step (works for non-uniform lambda)
    q = np.empty_like(lam)
    if lam.size < 2:
        raise ValueError("Atmosphere lambda grid is too small.")
    q[0] = (lam[1] - lam[0]) / 2.0
    q[-1] = (lam[-1] - lam[-2]) / 2.0
    q[1:-1] = (lam[2:] - lam[:-2]) / 2.0
    band_weight = R_lam * q  # integrates X(lambda) * R(lambda) d(lambda) over 3-5 um

    # temperature grid
    Tgrid = np.arange(Tmin_C, Tmax_C + 0.5 * Tgrid_step_C, Tgrid_step_C).astype(np.float64)
    TK = (Tgrid + 273.15)[:, None]
    lam_um = lam[None, :]
    B_table = planck_B_lambda_um(lam_um, TK)  # [nT, nL]
    B_band_grid = (B_table @ band_weight)     # [nT]

    # time-only integrals
    I_Lpath = (Lpath_mat * band_weight).sum(axis=1)              # [nt]
    I_Ldown = (Ldown_use * band_weight).sum(axis=1)              # [nt]
    I_tauLdown = (tau_mat * Ldown_use * band_weight).sum(axis=1) # [nt]

    # time-dependent tauB(T): integral[tau(lambda,t) * B(lambda,T) * R(lambda) d(lambda)]
    nt = tau_mat.shape[0]
    nT = Tgrid.size
    I_tauB_grid = np.empty((nt, nT), dtype=np.float64)
    for ti in range(nt):
        v = tau_mat[ti, :] * band_weight
        I_tauB_grid[ti, :] = (B_table @ v)

    return {
        "times": atmos_times,
        "lam": lam,
        "Tgrid": Tgrid,
        "Tmin": float(Tgrid[0]),
        "Tstep": float(Tgrid_step_C),
        "B_band_grid": B_band_grid,
        "I_Lpath": I_Lpath,
        "I_Ldown": I_Ldown,
        "I_tauLdown": I_tauLdown,
        "I_tauB_grid": I_tauB_grid,
        "band_weight": band_weight,
        "R_lam": R_lam,
        "ldown_semantics": ldown_sem,
        "response_semantics": str(meta.get("response_semantics", "rsr_radiance_weight")),
        "meta": meta,
    }


def _load_builtin_atmos_profile(scheme: str) -> Dict[str, Any]:
    bind = BUILTIN_RESOURCE_BINDINGS[str(scheme)]
    atmos_info = resolve_required_file(f"{scheme}.atmos", bind["atmos"]["exact"], bind["atmos"].get("fallback"))
    meta_info = resolve_required_file(f"{scheme}.meta", bind["meta"]["exact"], bind["meta"].get("fallback"))
    with open(meta_info["path"], "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(atmos_info["path"], "r", encoding="utf-8", errors="ignore") as f:
        times, lam, tau, lpath, ldown = parse_atmos_spectral_buffer(f)
    profile = {
        "scheme": str(scheme),
        "times": pd.DatetimeIndex(times),
        "lam": np.asarray(lam, dtype=float),
        "tau": np.asarray(tau, dtype=float),
        "Lpath": np.asarray(lpath, dtype=float),
        "Ldown": np.asarray(ldown, dtype=float),
        "filename": atmos_info["resolved_filename"],
        "meta_filename": meta_info["resolved_filename"],
        "meta": meta,
    }
    G_DATA.atmos_profiles[str(scheme)] = profile
    G_DATA.v4_atmos_meta_by_scheme[str(scheme)] = meta
    if str(scheme) == "base":
        G_DATA.atmos_times = profile["times"]
        G_DATA.atmos_lambda_um = profile["lam"]
        G_DATA.atmos_tau = profile["tau"]
        G_DATA.atmos_Lpath = profile["Lpath"]
        G_DATA.atmos_Ldown = profile["Ldown"]
        G_DATA.atmos_filename = profile["filename"]
        G_DATA.atmos_base_filename = profile["filename"]
        G_DATA.v4_atmos_meta = meta
    elif str(scheme) == "adaptive":
        G_DATA.atmos_fog_adaptive_filename = profile["filename"]
    elif str(scheme) == "static":
        G_DATA.atmos_fog_static_filename = profile["filename"]
    return profile


def _load_builtin_scheme_dataset(scheme: str, key: str, elem_ids, force: bool = False):
    scheme = str(scheme)
    key = str(key)
    current = G_DATA.scheme_datasets.get(scheme, {}).get(key)
    if (not force) and current is not None:
        return current
    bind = BUILTIN_RESOURCE_BINDINGS[scheme][key]
    info = resolve_required_file(f"{scheme}.{key}", bind["exact"], bind.get("fallback"))
    with open(info["path"], "r", encoding="utf-8-sig", errors="ignore") as f:
        times, vals, _meta, gmin, gmax = parse_csv_buffer(f, elem_ids)
    label = {"temp": "Temp", "leave": "Leave", "sensor": "Sensor"}[key]
    unit = _dataset_unit_for_key(key)
    ds = Dataset(label, unit, vals, gmin, gmax)
    G_DATA.scheme_datasets[scheme][key] = ds
    G_DATA.scheme_filenames[scheme][key] = info["resolved_filename"]
    if G_DATA.scheme_times.get(scheme) is None:
        G_DATA.scheme_times[scheme] = pd.DatetimeIndex(times)
    return ds


def _ensure_builtin_scheme_datasets_loaded(force: bool = False) -> Tuple[bool, str]:
    if G_DATA.mesh_data is None:
        return False, "Ship mesh not loaded; packaged baseline CSV parsing deferred."
    elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    optional_missing = []
    try:
        for scheme in ("base", "adaptive", "static"):
            G_DATA.scheme_times[scheme] = None if force else G_DATA.scheme_times.get(scheme)
            try:
                for key in ("temp", "leave", "sensor"):
                    ds = _load_builtin_scheme_dataset(scheme, key, elem_ids, force=force)
                    if scheme == "base" and G_DATA.datasets.get(key) is None:
                        G_DATA.datasets[key] = ds
                        G_DATA.filenames[key] = G_DATA.scheme_filenames[scheme][key]
            except FileNotFoundError as exc:
                if scheme == "base":
                    raise
                optional_missing.append(f"{scheme} datasets not available")
                for key in ("temp", "leave", "sensor"):
                    G_DATA.scheme_datasets[scheme][key] = None
                    G_DATA.scheme_filenames[scheme][key] = "Not available"
                    G_DATA.builtin_file_last_diag[f"{scheme}.{key}"] = {
                        "resolved_filename": "Not available",
                        "match_kind": "missing",
                        "requested_candidates": list(BUILTIN_RESOURCE_BINDINGS[scheme][key]["exact"]),
                        "fallback_candidates": list(BUILTIN_RESOURCE_BINDINGS[scheme][key].get("fallback", ())),
                        "warning": str(exc),
                    }
                G_DATA.scheme_times[scheme] = None
                continue
            if G_DATA.scheme_times.get(scheme) is None:
                G_DATA.scheme_times[scheme] = G_DATA.times if G_DATA.times is not None else None
        if G_DATA.times is None or len(G_DATA.times) < 1:
            G_DATA.times = G_DATA.scheme_times.get("base")
        msg = "Baseline dataset ready"
        if optional_missing:
            msg += "; optional strategy resources unavailable: " + ", ".join(optional_missing)
        return True, msg
    except Exception as exc:
        return False, f"Baseline dataset error: {type(exc).__name__}: {exc}"


def _load_fog_sidecars():
    summary_info = resolve_optional_file(
        "fog.mod.summary",
        BUILTIN_RESOURCE_BINDINGS["fog.mod.summary"]["exact"],
        BUILTIN_RESOURCE_BINDINGS["fog.mod.summary"].get("fallback"),
    )
    optical_info = resolve_optional_file(
        "fog.optical.diag",
        BUILTIN_RESOURCE_BINDINGS["fog.optical.diag"]["exact"],
        BUILTIN_RESOURCE_BINDINGS["fog.optical.diag"].get("fallback"),
    )
    G_DATA.fog_summary_df = _v4_read_csv(summary_info["path"]) if summary_info else None
    G_DATA.fog_optical_diag_df = _v4_read_csv(optical_info["path"]) if optical_info else None
    for scheme in ("adaptive", "static"):
        bind = BUILTIN_RESOURCE_BINDINGS[scheme]["dsd"]
        info = resolve_optional_file(f"{scheme}.dsd", bind["exact"], bind.get("fallback"))
        if info is None:
            G_DATA.fog_dsd_by_scheme[scheme] = pd.DataFrame()
            continue
        df = _v4_read_csv(info["path"])
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        G_DATA.fog_dsd_by_scheme[scheme] = df


def _v4_load_builtin_dependencies(force: bool = False) -> Tuple[bool, str]:
    if (
        (not force)
        and G_DATA.mwir_base is not None
        and G_DATA.env_df is not None
        and G_DATA.v4_solar_df is not None
        and G_DATA.v4_ship_brdf_df is not None
    ):
        _ensure_builtin_scheme_datasets_loaded(force=False)
        return True, G_DATA.v4_builtin_status
    try:
        G_DATA.builtin_file_last_diag = {}
        paths = {k: _v4_resolve_file(k) for k in V4_DEFAULT_FILES}
        brdf_info = resolve_required_file(
            "brdf.ship",
            BUILTIN_RESOURCE_BINDINGS["brdf.ship"]["exact"],
            BUILTIN_RESOURCE_BINDINGS["brdf.ship"].get("fallback"),
        )
        mapping_info = resolve_required_file(
            "mapping.name_elem",
            BUILTIN_RESOURCE_BINDINGS["mapping.name_elem"]["exact"],
            BUILTIN_RESOURCE_BINDINGS["mapping.name_elem"].get("fallback"),
        )
        paths["ship_brdf"] = brdf_info["path"]
        paths["mapping.name_elem"] = mapping_info["path"]
        G_DATA.v4_paths = paths
        G_DATA.v4_builtin_resource_bindings = BUILTIN_RESOURCE_BINDINGS

        G_DATA.v4_solar_df = _v4_read_csv(paths["solar"])
        G_DATA.v4_water_nk_df = _v4_read_csv(paths["water_nk"])
        with open(paths["ship_frame"], "r", encoding="utf-8") as f:
            G_DATA.v4_ship_frame_meta = json.load(f)
        G_DATA.v4_ship_pose_df = _v4_read_csv(paths["pose"])
        G_DATA.v4_ship_pose_times = _v4_parse_times(G_DATA.v4_ship_pose_df[_v4_pick_col(G_DATA.v4_ship_pose_df, ["Time_local", "Time", "Date"])])
        G_DATA.v4_current_df = _v4_read_csv(paths["current"])
        G_DATA.v4_current_times = _v4_parse_times(G_DATA.v4_current_df[_v4_pick_col(G_DATA.v4_current_df, ["Time_local", "Time", "Date"])])
        with open(paths["wake"], "r", encoding="utf-8") as f:
            G_DATA.v4_wake_params = json.load(f)
        with open(paths["foam"], "r", encoding="utf-8") as f:
            G_DATA.v4_foam_props = json.load(f)
        G_DATA.v4_ship_optics_df = _v4_read_csv(paths["ship_optics"])
        brdf = _v4_read_csv(paths["ship_brdf"])
        required = ["pid", "brdf_model", "specular_fraction", "roughness", "F0_3_5um_eff", "use_ship_glint"]
        missing = [c for c in required if c not in brdf.columns]
        if missing:
            raise ValueError(f"Ship BRDF CSV missing columns: {missing}")
        G_DATA.v4_ship_brdf_df = brdf
        G_DATA.v4_ship_brdf_by_pid = {int(row["pid"]): row.to_dict() for _, row in brdf.iterrows() if pd.notna(row.get("pid"))}
        with open(paths["sea_optics"], "r", encoding="utf-8") as f:
            G_DATA.v4_sea_optics = json.load(f)
        with open(paths["water_transport"], "r", encoding="utf-8") as f:
            G_DATA.v4_water_transport = json.load(f)
        G_DATA.v4_exhaust_df = _v4_read_csv(paths["exhaust"])
        G_DATA.v4_exhaust_times = _v4_parse_times(G_DATA.v4_exhaust_df[_v4_pick_col(G_DATA.v4_exhaust_df, ["Time_local", "Time", "Date"])])
        with open(paths["stack"], "r", encoding="utf-8") as f:
            G_DATA.v4_stack_geometry = json.load(f)
        with open(paths["plume_kappa"], "r", encoding="utf-8") as f:
            G_DATA.v4_plume_kappa = json.load(f)
        with open(paths["env"], "r", encoding="utf-8", errors="ignore") as f:
            G_DATA.env_times, G_DATA.env_df = parse_env_csv_buffer(f)
        G_DATA.env_filename = paths["env"].name
        with open(paths["rsr"], "r", encoding="utf-8", errors="ignore") as f:
            G_DATA.rsr_w_um, G_DATA.rsr_R = parse_rsr_csv_buffer(f)
        G_DATA.rsr_filename = paths["rsr"].name

        base_profile = _load_builtin_atmos_profile("base")
        G_DATA.mwir_base = build_mwir_cache(
            G_DATA.rsr_w_um, G_DATA.rsr_R,
            base_profile["times"], base_profile["lam"], base_profile["tau"], base_profile["Lpath"], base_profile["Ldown"],
            atmos_meta=base_profile["meta"],
        )
        optional_msgs = []
        for scheme in ("adaptive", "static"):
            try:
                profile = _load_builtin_atmos_profile(scheme)
                cache = build_mwir_cache(
                    G_DATA.rsr_w_um, G_DATA.rsr_R,
                    profile["times"], profile["lam"], profile["tau"], profile["Lpath"], profile["Ldown"],
                    atmos_meta=profile["meta"],
                )
                if scheme == "adaptive":
                    G_DATA.mwir_fog_adaptive = cache
                else:
                    G_DATA.mwir_fog_static = cache
            except FileNotFoundError as exc:
                if scheme == "adaptive":
                    G_DATA.atmos_fog_adaptive_filename = "Not available"
                    G_DATA.mwir_fog_adaptive = None
                else:
                    G_DATA.atmos_fog_static_filename = "Not available"
                    G_DATA.mwir_fog_static = None
                optional_msgs.append(f"{scheme} atmosphere not available")
                G_DATA.builtin_file_last_diag[f"{scheme}.atmos"] = {
                    "resolved_filename": "Not available",
                    "match_kind": "missing",
                    "requested_candidates": list(BUILTIN_RESOURCE_BINDINGS[scheme]["atmos"]["exact"]),
                    "fallback_candidates": list(BUILTIN_RESOURCE_BINDINGS[scheme]["atmos"].get("fallback", ())),
                    "warning": str(exc),
                }
            except Exception as exc:
                optional_msgs.append(f"{scheme} atmosphere unavailable: {type(exc).__name__}")
        G_DATA.mwir = G_DATA.mwir_base
        _load_fog_sidecars()
        ds_ok, ds_msg = _ensure_builtin_scheme_datasets_loaded(force=force)
        G_DATA.optional_strategy_status = "; ".join(optional_msgs)
        G_DATA.v4_builtin_status = (
            f"MWIR resources OK: env={G_DATA.env_filename}, rsr={G_DATA.rsr_filename}, "
            f"base.atmos={G_DATA.atmos_base_filename}, adaptive.atmos={G_DATA.atmos_fog_adaptive_filename}, "
            f"static.atmos={G_DATA.atmos_fog_static_filename}, ship_brdf={paths['ship_brdf'].name}, "
            f"mapping={paths['mapping.name_elem'].name}, baseline_csvs={'ready' if ds_ok else 'deferred'}, detail={ds_msg}"
        )
        if optional_msgs:
            G_DATA.v4_builtin_status += " | " + "; ".join(optional_msgs)
        return True, G_DATA.v4_builtin_status
    except Exception as exc:
        G_DATA.v4_builtin_status = f"MWIR resource error: {type(exc).__name__}: {exc}"
        return False, G_DATA.v4_builtin_status


def _normalize_fog_strategy(value) -> str:
    v = str(value or "none").strip().lower()
    if v in ("adaptive", "fog_adaptive", "fog-on-adaptive"):
        return "adaptive"
    if v in ("static", "fog_static", "fog-on-static"):
        return "static"
    return "none"


def _normalize_toggle_on(value) -> bool:
    v = str(value or "off").strip().lower()
    return v in ("1", "true", "on", "yes", "enabled")


def _sync_fog_controls(fog_mode=None, wet_ship_brdf=None):
    G_DATA.fog_strategy = _normalize_fog_strategy(fog_mode)
    G_DATA.fog_overlay_enable = G_DATA.fog_strategy in ("adaptive", "static")
    wet_req = _normalize_toggle_on(wet_ship_brdf)
    G_DATA.ship_wet_brdf_enable = bool(wet_req and G_DATA.fog_overlay_enable)


def _strategy_resources_available(scheme: str) -> bool:
    scheme = str(scheme or "base").lower()
    if scheme == "base":
        return True
    if _get_scheme_mwir(scheme) is None:
        return False
    datasets = G_DATA.scheme_datasets.get(scheme) or {}
    return all(datasets.get(key) is not None for key in ("temp", "leave", "sensor"))


def _get_active_scheme() -> str:
    strategy = _normalize_fog_strategy(getattr(G_DATA, "fog_strategy", "none"))
    if not bool(getattr(G_DATA, "fog_overlay_enable", False)):
        G_DATA.optional_strategy_status = ""
        return "base"
    scheme = FOG_STRATEGY_TO_SCHEME.get(strategy, "base")
    if scheme != "base" and not _strategy_resources_available(scheme):
        G_DATA.optional_strategy_status = f"{scheme} resources not available in this release; using baseline resources"
        return "base"
    G_DATA.optional_strategy_status = ""
    return scheme


def _get_scheme_mwir(scheme: str):
    scheme = str(scheme or "base").lower()
    if scheme == "adaptive":
        return G_DATA.mwir_fog_adaptive
    if scheme == "static":
        return G_DATA.mwir_fog_static
    return G_DATA.mwir_base


def _get_active_mwir():
    return _get_scheme_mwir(_get_active_scheme())


def _get_scheme_dataset(key: str, scheme: str = "base"):
    scheme = str(scheme or "base").lower()
    ds = (G_DATA.scheme_datasets.get(scheme) or {}).get(str(key))
    if ds is not None:
        return ds
    return G_DATA.datasets.get(str(key))


def _get_active_dataset(key: str):
    return _get_scheme_dataset(str(key), _get_active_scheme())


def _get_scheme_times(scheme: str):
    scheme = str(scheme or "base").lower()
    t = G_DATA.scheme_times.get(scheme)
    if t is not None and len(t) > 0:
        return pd.DatetimeIndex(t)
    if G_DATA.times is not None and len(G_DATA.times) > 0:
        return pd.DatetimeIndex(G_DATA.times)
    return None


def _get_active_times():
    return _get_scheme_times(_get_active_scheme())


def _get_scheme_filename(key: str, scheme: Optional[str] = None) -> str:
    scheme = str(scheme or _get_active_scheme()).lower()
    name = (G_DATA.scheme_filenames.get(scheme) or {}).get(str(key))
    if name and name != "Not loaded":
        return name
    return str(G_DATA.filenames.get(str(key), "Not loaded"))


def _get_active_atmos_profile():
    return G_DATA.atmos_profiles.get(_get_active_scheme()) or G_DATA.atmos_profiles.get("base")


def _get_base_atmos_profile():
    return G_DATA.atmos_profiles.get("base")


def _set_base_dataset_from_upload(key: str, ds, times, filename: str):
    key = str(key)
    G_DATA.datasets[key] = ds
    G_DATA.filenames[key] = str(filename)
    if times is not None:
        G_DATA.times = pd.DatetimeIndex(times)
        G_DATA.scheme_times["base"] = pd.DatetimeIndex(times)
    G_DATA.scheme_datasets["base"][key] = ds
    G_DATA.scheme_filenames["base"][key] = str(filename)
    G_DATA._sea_runtime_signature = None
    G_DATA._wetness_cache = {}


def _set_base_atmos_profile_from_upload(times, lam, tau, lpath, ldown, filename: str, meta: Optional[dict] = None):
    meta_use = dict(meta or G_DATA.v4_atmos_meta_by_scheme.get("base", G_DATA.v4_atmos_meta or {}))
    profile = {
        "scheme": "base",
        "times": pd.DatetimeIndex(times),
        "lam": np.asarray(lam, dtype=float),
        "tau": np.asarray(tau, dtype=float),
        "Lpath": np.asarray(lpath, dtype=float),
        "Ldown": np.asarray(ldown, dtype=float),
        "filename": str(filename),
        "meta_filename": G_DATA.atmos_base_filename,
        "meta": meta_use,
    }
    G_DATA.atmos_profiles["base"] = profile
    G_DATA.v4_atmos_meta_by_scheme["base"] = meta_use
    G_DATA.v4_atmos_meta = meta_use
    G_DATA.atmos_times = profile["times"]
    G_DATA.atmos_lambda_um = profile["lam"]
    G_DATA.atmos_tau = profile["tau"]
    G_DATA.atmos_Lpath = profile["Lpath"]
    G_DATA.atmos_Ldown = profile["Ldown"]
    G_DATA.atmos_filename = str(filename)
    G_DATA.atmos_base_filename = str(filename)
    if G_DATA.rsr_w_um is not None and G_DATA.rsr_R is not None:
        G_DATA.mwir_base = build_mwir_cache(
            G_DATA.rsr_w_um, G_DATA.rsr_R,
            profile["times"], profile["lam"], profile["tau"], profile["Lpath"], profile["Ldown"],
            atmos_meta=meta_use,
        )
        G_DATA.mwir = G_DATA.mwir_base
    G_DATA._sea_runtime_signature = None


def _active_runtime_signature():
    return (
        _get_active_scheme(),
        _get_scheme_filename("temp"),
        _get_scheme_filename("leave"),
        _get_scheme_filename("sensor"),
        round(float(getattr(G_DATA, "wake_mix_gain_scale", 1.0)), 6),
        round(float(getattr(G_DATA, "wake_hot_scale", 1.0)), 6),
        round(float(getattr(G_DATA, "wake_eps_delta", 0.03)), 6),
        bool(G_DATA.mesh_data is not None),
        bool(G_DATA.sea_mesh_data is not None),
    )


def _ensure_active_runtime(force: bool = False) -> Tuple[bool, str]:
    sig = _active_runtime_signature()
    if (not force) and G_DATA._sea_runtime_signature == sig:
        return True, "Sea runtime already current"
    ok, msg = _rebuild_sea_temperature_series()
    if ok:
        G_DATA._sea_runtime_signature = sig
    return ok, msg


def _normalize_part_name(value) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())


_ZONE_PART_NAMES = {
    "Hull-Underwater": 1,
    "Hull": 2,
    "Tall Stack": 7,
    "Short Stack": 8,
    "Tall Stack Exhaust": 9,
    "Short Stack Exhaust": 10,
}


def _load_ship_zone_sets(force: bool = False):
    if (not force) and G_DATA._ship_zone_cache is not None:
        return G_DATA._ship_zone_cache
    if G_DATA.mesh_data is None:
        G_DATA._ship_zone_cache = None
        return None
    info = resolve_required_file(
        "mapping.name_elem",
        BUILTIN_RESOURCE_BINDINGS["mapping.name_elem"]["exact"],
        BUILTIN_RESOURCE_BINDINGS["mapping.name_elem"].get("fallback"),
    )
    df = _v4_read_csv(info["path"])
    need = {"Name", "PID", "Elem"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{info['resolved_filename']} missing columns: {sorted(missing)}")
    df = df.copy()
    df["Elem"] = pd.to_numeric(df["Elem"], errors="coerce")
    df["PID"] = pd.to_numeric(df["PID"], errors="coerce")
    df = df.dropna(subset=["Elem"])
    df["Elem"] = df["Elem"].astype(int)
    mesh_elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    mesh_elem_set = set(int(x) for x in mesh_elem_ids)
    by_name = {}
    for name, sub in df.groupby(df["Name"].map(_normalize_part_name)):
        by_name[str(name)] = set(int(x) for x in sub["Elem"].tolist() if int(x) in mesh_elem_set)
    pids = G_DATA.ship_elem_pid_array
    if pids is None or len(pids) != len(mesh_elem_ids):
        pids = _v4_update_ship_pid_array()
    pid_to_elems = {}
    if pids is not None:
        pid_to_elems = {
            int(pid): set(int(eid) for eid in mesh_elem_ids[np.asarray(pids, dtype=int) == int(pid)])
            for pid in np.unique(np.asarray(pids, dtype=int))
        }
    part_sets = {}
    part_sources = {}
    conflicts = []
    for part_name, pid in _ZONE_PART_NAMES.items():
        name_set = set(by_name.get(_normalize_part_name(part_name), set()))
        pid_set = set(pid_to_elems.get(int(pid), set()))
        chosen = set()
        source = "missing"
        if name_set:
            chosen = set(name_set)
            source = "name"
            if pid_set and chosen != pid_set:
                conflicts.append({
                    "part": part_name,
                    "pid": int(pid),
                    "name_only_count": int(len(chosen - pid_set)),
                    "pid_only_count": int(len(pid_set - chosen)),
                })
        elif pid_set:
            chosen = set(pid_set)
            source = "pid_fallback"
        part_sets[part_name] = chosen
        part_sources[part_name] = source
    zone_sets = {
        "SC": set(part_sets["Hull"]) | set(part_sets["Hull-Underwater"]),
        "SCC-F": set(part_sets["Short Stack"]) | set(part_sets["Short Stack Exhaust"]),
        "SCC-A": set(part_sets["Tall Stack"]) | set(part_sets["Tall Stack Exhaust"]),
    }
    zone_sets["OTHER"] = mesh_elem_set - zone_sets["SC"] - zone_sets["SCC-F"] - zone_sets["SCC-A"]
    zone_by_elem = {}
    for zone in ("SC", "SCC-F", "SCC-A"):
        for eid in zone_sets[zone]:
            zone_by_elem[int(eid)] = zone
    for eid in zone_sets["OTHER"]:
        zone_by_elem[int(eid)] = "OTHER"
    G_DATA.fog_zone_last_diag = {
        "mapping_file": info["resolved_filename"],
        "part_sources": part_sources,
        "zone_counts": {k: int(len(v)) for k, v in zone_sets.items()},
        "name_pid_conflicts": conflicts,
    }
    G_DATA._ship_zone_cache = {"parts": part_sets, "zones": zone_sets, "zone_by_elem": zone_by_elem}
    return G_DATA._ship_zone_cache


def _ship_elem_fog_zone(eidx_ship) -> str:
    cache = _load_ship_zone_sets(force=False)
    if cache is None or G_DATA.mesh_data is None:
        return "OTHER"
    elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    idx = int(eidx_ship)
    if idx < 0 or idx >= len(elem_ids):
        return "OTHER"
    return str(cache["zone_by_elem"].get(int(elem_ids[idx]), "OTHER"))


def _ship_zone_masks():
    cache = _load_ship_zone_sets(force=False)
    if cache is None or G_DATA.mesh_data is None:
        return {}
    elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    return {
        zone: np.isin(elem_ids, np.array(sorted(cache["zones"].get(zone, set())), dtype=int))
        for zone in ("SC", "SCC-F", "SCC-A", "OTHER")
    }


def _time_ref_from_index(time_index: int, ref_times=None):
    times = pd.DatetimeIndex(ref_times) if ref_times is not None else _get_active_times()
    if times is None or len(times) < 1:
        return pd.Timestamp.now()
    idx = int(np.clip(int(time_index), 0, len(times) - 1))
    return pd.Timestamp(times[idx])


def _lookup_time_index(times, t_ref) -> int:
    tt = pd.DatetimeIndex(times)
    if len(tt) < 1:
        return 0
    try:
        return int(_v4_time_index(tt, [pd.Timestamp(t_ref)], mode="relaxed")[0])
    except Exception:
        return int(np.clip(tt.get_indexer([pd.Timestamp(t_ref)], method="nearest")[0], 0, len(tt) - 1))


def _get_fog_zone_state(scheme: str, t_ref) -> Dict[str, Dict[str, float]]:
    scheme = str(scheme or "base").lower()
    out = {"SC": {}, "SCC-F": {}, "SCC-A": {}}
    if scheme not in ("adaptive", "static"):
        return out
    df = G_DATA.fog_dsd_by_scheme.get(scheme)
    if df is None or len(df) < 1 or "datetime" not in df.columns or "zone" not in df.columns:
        return out
    good = df["datetime"].notna()
    if not np.any(good):
        return out
    times = pd.DatetimeIndex(sorted(df.loc[good, "datetime"].unique()))
    if len(times) < 1:
        return out
    t_match = times[_lookup_time_index(times, t_ref)]
    sub = df.loc[(df["datetime"] == t_match) & (df["zone"].isin(["SC", "SCC-F", "SCC-A"]))].copy()
    for _, row in sub.iterrows():
        zone = str(row.get("zone"))
        state = {}
        for col in sub.columns:
            val = row.get(col)
            if isinstance(val, (np.floating, float, np.integer, int)):
                state[col] = float(val)
            elif pd.notna(val):
                state[col] = val
        out[zone] = state
    return out


def _zone_activity_strength(zone_state: Optional[dict]) -> float:
    zone_state = zone_state or {}
    active = np.clip(_safe_float(zone_state.get("active", 0.0), 0.0), 0.0, 1.0)
    pressure = np.clip(_safe_float(zone_state.get("pressure_MPa", 0.0), 0.0) / 1.2, 0.0, 1.0)
    flow = np.clip(_safe_float(zone_state.get("q_eff_L_min", 0.0), 0.0) / 120.0, 0.0, 1.0)
    cooling = np.clip(_safe_float(zone_state.get("cooling_factor", 0.0), 0.0), 0.0, 1.0)
    lwc = np.clip(_safe_float(zone_state.get("LWC_kg_m3", 0.0), 0.0) / 0.004, 0.0, 1.0)
    los = np.clip(_safe_float(zone_state.get("los_aerosol_efficiency", 0.0), 0.0), 0.0, 1.0)
    tau_mult = np.clip(_safe_float(zone_state.get("tau_od_multiplier", 0.0), 0.0) / 1.5, 0.0, 1.0)
    return float(np.clip(0.32 * active + 0.18 * pressure + 0.16 * flow + 0.16 * cooling + 0.10 * lwc + 0.04 * los + 0.04 * tau_mult, 0.0, 1.0))


def _get_wet_brdf_scheme_params():
    scheme = _get_active_scheme()
    if scheme == "adaptive":
        return {
            "scheme": "Adaptive dual-loop",
            "wet_strength": 0.92,
            "memory": 0.76,
            "underwater_boost": 1.18,
            "hull_spread": 0.85,
            "specular_reduction": 0.55,
            "roughness_gain": 0.18,
            "f0_gain": 0.10,
            "plume_damp_max": 0.10,
        }
    return {
        "scheme": "Static regional baseline",
        "wet_strength": 0.62,
        "memory": 0.58,
        "underwater_boost": 0.95,
        "hull_spread": 0.62,
        "specular_reduction": 0.40,
        "roughness_gain": 0.12,
        "f0_gain": 0.06,
        "plume_damp_max": 0.06,
    }


def _compute_hull_cooling_attainment(time_index: int, zone_masks: dict) -> float:
    if _get_active_scheme() == "base":
        return 0.0
    base_ds = _get_scheme_dataset("temp", "base")
    active_ds = _get_active_dataset("temp")
    hull_mask = np.asarray(zone_masks.get("SC"), dtype=bool)
    if base_ds is None or active_ds is None or hull_mask.size < 1 or not np.any(hull_mask):
        return 0.0
    tb = int(np.clip(int(time_index), 0, base_ds.values.shape[0] - 1))
    ta = int(np.clip(int(time_index), 0, active_ds.values.shape[0] - 1))
    nb = int(min(base_ds.values.shape[1], hull_mask.size))
    na = int(min(active_ds.values.shape[1], hull_mask.size))
    n = int(min(nb, na))
    if n < 1:
        return 0.0
    mask = hull_mask[:n]
    if not np.any(mask):
        return 0.0
    delta = np.asarray(base_ds.values[tb, :n], dtype=float) - np.asarray(active_ds.values[ta, :n], dtype=float)
    return float(np.clip(np.nanmean(delta[mask]) / 6.0, 0.0, 1.0))


def _compute_ship_wetness_field(time_index: int, elem_ids, scheme_params: dict):
    scheme = _get_active_scheme()
    elem_ids = np.asarray(elem_ids).astype(int)
    if scheme == "base" or not bool(getattr(G_DATA, "ship_wet_brdf_enable", False)):
        wet = np.zeros((len(elem_ids),), dtype=float)
        G_DATA.wet_brdf_last_diag = {"scheme": "base", "wetness_mean": 0.0, "enabled": False}
        return wet
    cache_key = (scheme, int(time_index), int(len(elem_ids)))
    cached = G_DATA._wetness_cache.get(cache_key)
    if cached is not None:
        G_DATA.wet_brdf_last_diag = dict(cached["diag"])
        return np.asarray(cached["wetness"], dtype=float)
    zone_masks = _ship_zone_masks()
    sc_mask = np.asarray(zone_masks.get("SC", np.zeros((len(elem_ids),), dtype=bool)), dtype=bool)
    if G_DATA.mesh_data is None or not np.any(sc_mask):
        wet = np.zeros((len(elem_ids),), dtype=float)
        G_DATA.wet_brdf_last_diag = {"scheme": scheme, "wetness_mean": 0.0, "enabled": False}
        return wet
    t_ref = _time_ref_from_index(time_index)
    zone_state = _get_fog_zone_state(scheme, t_ref).get("SC", {})
    zone_drive = _zone_activity_strength(zone_state)
    cooling_attain = _compute_hull_cooling_attainment(time_index, zone_masks)
    ctrs = np.asarray(G_DATA.mesh_data[6], dtype=float)
    scale = _mesh_scale_factor(np.asarray(G_DATA.mesh_data[0], dtype=float))
    ctrs_m = ctrs / max(scale, 1e-12)
    z = ctrs_m[:, 2]
    z0 = float(np.nanpercentile(z, 10))
    z1 = float(np.nanpercentile(z, 80))
    z_span = max(z1 - z0, 1e-6)
    vertical = np.clip(1.0 - (z - z0) / z_span, 0.0, 1.0)
    underwater_mask = np.isin(elem_ids, np.array(sorted((_load_ship_zone_sets() or {"parts": {}})["parts"].get("Hull-Underwater", set())), dtype=int))
    spatial = np.clip(vertical * scheme_params["hull_spread"], 0.0, 1.0)
    spatial[underwater_mask] = np.clip(spatial[underwater_mask] * scheme_params["underwater_boost"], 0.0, 1.0)
    sc_times = _get_scheme_times(scheme)
    active_hist = np.zeros((len(sc_times),), dtype=float) if sc_times is not None else np.zeros((int(time_index) + 1,), dtype=float)
    if sc_times is not None and len(sc_times) > 0:
        for i, ts in enumerate(sc_times[: int(np.clip(time_index, 0, len(sc_times) - 1)) + 1]):
            active_hist[i] = _zone_activity_strength(_get_fog_zone_state(scheme, pd.Timestamp(ts)).get("SC", {}))
    memory = 0.0
    if active_hist.size > 0:
        weights = np.power(float(np.clip(scheme_params["memory"], 0.0, 0.98)), np.arange(active_hist.size - 1, -1, -1))
        memory = float(np.sum(active_hist * weights) / max(np.sum(weights), 1e-9))
    driver = float(np.clip(0.50 * zone_drive + 0.30 * memory + 0.20 * cooling_attain, 0.0, 1.0))
    wet = np.zeros((len(elem_ids),), dtype=float)
    wet[sc_mask] = np.clip(driver * scheme_params["wet_strength"] * spatial[sc_mask], 0.0, 1.0)
    diag = {
        "scheme": scheme_params["scheme"],
        "enabled": True,
        "wetness_mean": float(np.nanmean(wet[sc_mask])) if np.any(sc_mask) else 0.0,
        "wetness_max": float(np.nanmax(wet[sc_mask])) if np.any(sc_mask) else 0.0,
        "zone_drive": float(zone_drive),
        "memory_drive": float(memory),
        "cooling_attainment": float(cooling_attain),
        "sc_count": int(np.count_nonzero(sc_mask)),
    }
    G_DATA._wetness_cache[cache_key] = {"wetness": wet.copy(), "diag": dict(diag)}
    G_DATA.wet_brdf_last_diag = diag
    return wet


def _apply_wet_ship_brdf(spec, rough, f0, wetness, scheme_params: dict):
    wet = np.clip(np.asarray(wetness, dtype=float), 0.0, 1.0)
    spec_wet = np.clip(np.asarray(spec, dtype=float) * (1.0 - scheme_params["specular_reduction"] * wet), 0.0, 1.0)
    rough_wet = np.clip(np.asarray(rough, dtype=float) + scheme_params["roughness_gain"] * wet, 0.015, 1.0)
    f0_wet = np.clip(np.asarray(f0, dtype=float) * (1.0 + scheme_params["f0_gain"] * wet), 0.0, 1.0)
    return spec_wet, rough_wet, f0_wet


def _mwir_tau_bar_at_time(t_ref, mwir_cache=None) -> float:
    mwir = mwir_cache if mwir_cache is not None else _get_active_mwir()
    if mwir is None or mwir.get("times") is None:
        return 1.0
    idx = _lookup_time_index(mwir["times"], t_ref)
    Tgrid = np.asarray(mwir["Tgrid"], dtype=float)
    ItauB = np.asarray(mwir["I_tauB_grid"], dtype=float)
    Bref = float(_sea_band_blackbody_from_temp_c(np.array([20.0]), mwir_cache=mwir)[0])
    if (not np.isfinite(Bref)) or Bref <= 1e-12:
        return 1.0
    tau_ref = float(np.interp(20.0, Tgrid, ItauB[idx, :]))
    return float(np.clip(tau_ref / max(Bref, 1e-9), 0.0, 1.2))


def _lookup_tau_lambda(base_profile, fog_profile, t_ref, weight: float):
    if base_profile is None:
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float), -1, -1
    base_idx = _lookup_time_index(base_profile["times"], t_ref)
    tau_base = np.asarray(base_profile["tau"][base_idx, :], dtype=float)
    if fog_profile is None or fog_profile is base_profile or weight <= 1e-9:
        return tau_base, tau_base, tau_base, base_idx, base_idx
    fog_idx = _lookup_time_index(fog_profile["times"], t_ref)
    tau_fog = np.asarray(fog_profile["tau"][fog_idx, :], dtype=float)
    lam_base = np.asarray(base_profile["lam"], dtype=float)
    lam_fog = np.asarray(fog_profile["lam"], dtype=float)
    if tau_fog.shape != tau_base.shape or not np.array_equal(lam_base, lam_fog):
        tau_fog = np.interp(lam_base, lam_fog, tau_fog, left=tau_fog[0], right=tau_fog[-1])
    w = float(np.clip(weight, 0.0, 1.0))
    tau_use = (1.0 - w) * tau_base + w * tau_fog
    return tau_use, tau_base, tau_fog, base_idx, fog_idx


def _sea_elem_fog_overlap_weight(time_index: int, eidx_sea: int) -> float:
    scheme = _get_active_scheme()
    if scheme == "base" or G_DATA.sea_ship_dist_fac is None:
        return 0.0
    sea_fac = np.asarray(G_DATA.sea_ship_dist_fac, dtype=float).reshape(-1)
    idx = int(eidx_sea)
    if idx < 0 or idx >= sea_fac.size:
        return 0.0
    t_ref = _time_ref_from_index(time_index, G_DATA.sea_temp_times if G_DATA.sea_temp_times is not None else _get_active_times())
    sc_state = _get_fog_zone_state(scheme, t_ref).get("SC", {})
    activity = _zone_activity_strength(sc_state)
    return float(np.clip(activity * np.clip(sea_fac[idx], 0.0, 1.0) ** 1.35, 0.0, 1.0))


def _plume_fog_overlap_weight(kind: str, t_ref, ages, sigma_m_center) -> np.ndarray:
    scheme = _get_active_scheme()
    ages = np.asarray(ages, dtype=float)
    sigma_m_center = np.asarray(sigma_m_center, dtype=float)
    if scheme == "base":
        return np.zeros_like(ages, dtype=float)
    zone_key = "SCC-F" if str(kind).lower().startswith("short") else "SCC-A"
    zone_states = _get_fog_zone_state(scheme, t_ref)
    zone_drive = _zone_activity_strength(zone_states.get(zone_key, {}))
    sc_drive = _zone_activity_strength(zone_states.get("SC", {}))
    base_drive = np.clip(0.65 * zone_drive + 0.35 * sc_drive, 0.0, 1.0)
    age_decay = np.exp(-ages / (18.0 if scheme == "adaptive" else 12.0))
    spread_decay = np.exp(-np.clip(sigma_m_center, 0.0, None) / (22.0 if scheme == "adaptive" else 14.0))
    return np.clip(base_drive * age_decay * spread_decay, 0.0, 1.0)

def compute_color_range(arr, mode, global_range, robust_q, m_min, m_max, g_robust=None):
    if mode == "manual" and m_min is not None and m_max is not None and m_max > m_min: return float(m_min), float(m_max)
    if mode == "auto_global": return g_robust if (robust_q > 0 and g_robust) else global_range
    if robust_q > 0: return float(np.nanpercentile(arr, robust_q)), float(np.nanpercentile(arr, 100-robust_q))
    return float(np.nanmin(arr)), float(np.nanmax(arr))


def _finite_range(values):
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size < 1:
        return None
    return float(np.nanmin(arr)), float(np.nanmax(arr))


def _robust_range(values, robust_q):
    q = float(_safe_float(robust_q, 0.0))
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size < 1:
        return None
    if q <= 0:
        return float(np.nanmin(arr)), float(np.nanmax(arr))
    return float(np.nanpercentile(arr, q)), float(np.nanpercentile(arr, 100.0 - q))


def _color_range_values_equal(a, b, tol=1e-9):
    try:
        af = float(a)
        bf = float(b)
        if not (np.isfinite(af) and np.isfinite(bf)):
            return False
        return abs(af - bf) <= float(tol) * max(1.0, abs(af), abs(bf))
    except Exception:
        return False


def _compute_active_global_color_range(var, sea_on=False, robust_q=0.0):
    parts = []
    k = str(var or "").lower().strip()
    ds = _get_active_dataset(k)
    if ds is not None and ds.values is not None:
        vals = np.asarray(ds.values, dtype=float)
        fb = None if str(getattr(G_DATA, "v4_mode", "strict")).lower() == "strict" else _ship_feedback_array_for_key(k)
        if fb is not None and np.ndim(fb) == 2:
            nt = int(min(vals.shape[0], fb.shape[0]))
            ne = int(min(vals.shape[1], fb.shape[1]))
            vals_use = vals.copy()
            if nt > 0 and ne > 0:
                vals_use[:nt, :ne] = vals_use[:nt, :ne] + np.asarray(fb[:nt, :ne], dtype=float)
            vals = vals_use
        parts.append(vals.reshape(-1))
    if sea_on:
        if k in ("temp", "temperature", "t"):
            sea = G_DATA.sea_temp_values
        elif k in ("leave", "leave_radiance", "lleave"):
            sea = G_DATA.sea_leave_values
        elif k in ("sensor", "sensor_radiance", "lsens"):
            sea = G_DATA.sea_sensor_values
        else:
            sea = None
        if sea is not None:
            parts.append(np.asarray(sea, dtype=float).reshape(-1))
    if not parts:
        return None, None, "none"
    data = np.concatenate(parts)
    true_rng = _finite_range(data)
    robust_rng = _robust_range(data, robust_q) if float(_safe_float(robust_q, 0.0)) > 0 else None
    source = "ship+sea" if sea_on else "ship"
    return true_rng, robust_rng, source


def _color_range_with_diag(arr, mode, global_range, robust_q, m_min, m_max, unit="", var="", g_robust=None, source="frame"):
    mode_l = str(mode or "auto_frame").lower().strip()
    q = float(_safe_float(robust_q, 0.0))
    manual_valid = bool(
        mode_l == "manual"
        and m_min is not None and m_max is not None
        and np.isfinite(_safe_float(m_min, np.nan))
        and np.isfinite(_safe_float(m_max, np.nan))
        and float(m_max) > float(m_min)
    )
    effective_mode = mode_l
    source_use = source
    description = ""
    if mode_l == "manual" and not manual_valid:
        effective_mode = "auto_frame"
        source_use = "frame"
        description = "Manual invalid -> fallback Auto(Frame)"
    elif mode_l == "manual":
        description = "Manual"
    elif mode_l == "auto_global":
        description = f"Auto(Global) P{q:g}-P{100.0-q:g}" if q > 0 and g_robust else "Auto(Global) true min-max"
        source_use = source or "global"
    else:
        description = f"Auto(Frame) P{q:g}-P{100.0-q:g}" if q > 0 else "Auto(Frame) true min-max"
        source_use = "frame"
    cmin, cmax = compute_color_range(arr, effective_mode, global_range, q, m_min, m_max, g_robust=g_robust)
    diag = {
        "mode": mode_l,
        "effective_mode": effective_mode,
        "robust_q": q,
        "cmin": float(cmin),
        "cmax": float(cmax),
        "unit": unit,
        "var": var,
        "source": source_use,
        "description": description,
        "manual_valid": bool(manual_valid),
    }
    return float(cmin), float(cmax), diag


def _color_range_backfill_value(new_value, current_value):
    if _color_range_values_equal(new_value, current_value):
        return no_update
    return float(new_value)


def _format_color_range_footer(diag):
    d = dict(diag or {})
    mode = str(d.get("mode") or "")
    eff = str(d.get("effective_mode") or mode)
    q = float(_safe_float(d.get("robust_q", 0.0), 0.0))
    cmin = _safe_float(d.get("cmin", np.nan), np.nan)
    cmax = _safe_float(d.get("cmax", np.nan), np.nan)
    unit = str(d.get("unit") or "")
    desc = str(d.get("description") or "")
    source = str(d.get("source") or "")
    mode_label = {
        "auto_frame": "Auto(Frame)",
        "auto": "Auto(Frame)",
        "auto_global": "Auto(Global)",
        "manual": "Manual",
    }.get(mode, mode)
    if mode == "manual" and eff != "manual":
        mode_label = "Manual invalid -> fallback Auto(Frame)"
    robust_txt = "Off" if q <= 0 else f"{q:g}–{100.0-q:g}%"
    unit_txt = f" {unit}" if unit else ""
    tail = f" | {desc}" if desc and desc not in mode_label else ""
    src_txt = f" | source={source}" if source else ""
    return f"ColorRange | mode={mode_label} | robust={robust_txt} | cmin={cmin:.6g}{unit_txt} | cmax={cmax:.6g}{unit_txt}{src_txt}{tail}"

@dataclass
class Dataset:
    name: str; unit: str; values: np.ndarray; global_min: float; global_max: float

# -----------------------------
# Geometry & Orientation
# -----------------------------
def _pca_axes_xy(verts):
    """Returns principal axes. a_long ~ X, a_beam ~ Y."""
    xy = verts[:, :2] - verts[:, :2].mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(xy.T))
    a_long = evecs[:, 1] # Max variance axis
    a_beam = evecs[:, 0] # Min variance axis
    a_long /= (np.linalg.norm(a_long) + 1e-12)
    a_beam /= (np.linalg.norm(a_beam) + 1e-12)
    # Convention: Force one direction roughly +X / +Y if possible
    # We will simply return raw PCA axes and let the quadrant logic handle combinations
    return a_long, a_beam

def _v4_mesh_axes_xy_fallback(verts=None):
    meta = getattr(G_DATA, "v4_ship_frame_meta", {}) or {}
    try:
        f = np.asarray(meta.get("forward_axis_mesh", [1.0, 0.0, 0.0]), dtype=float)[:2]
        s = np.asarray(meta.get("starboard_axis_mesh", [0.0, 1.0, 0.0]), dtype=float)[:2]
        if np.linalg.norm(f) > 1e-12 and np.linalg.norm(s) > 1e-12:
            return f / np.linalg.norm(f), s / np.linalg.norm(s)
    except Exception:
        pass
    if verts is None:
        return np.array([1.0, 0.0], dtype=float), np.array([0.0, 1.0], dtype=float)
    return _pca_axes_xy(np.asarray(verts, dtype=float))

def get_uav_geometry_robust(verts, h_m, zenith_deg, quadrant):
    """
    Calculate UAV position based on Quadrant.
    Quadrant strings: 'lf' (Left-Front), 'rf' (Right-Front), 'lr' (Left-Rear), 'rr' (Right-Rear)
    """
    max_coord = np.max(np.abs(verts))
    is_mm = max_coord > 5000.0
    scale_factor = 1000.0 if is_mm else 1.0
    
    zenith_deg = max(91.0, min(179.0, float(zenith_deg)))
    h_m = max(1.0, float(h_m))
    alpha_rad = math.radians(zenith_deg - 90.0)
    
    R_m = h_m / math.sin(alpha_rad)
    d_m = h_m / math.tan(alpha_rad)
    
    h_model = h_m * scale_factor
    d_model = d_m * scale_factor
    
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = (vmin + vmax) / 2.0
    sea_z = vmin[2]
    target_pos = np.array([center[0], center[1], sea_z])
    
    # V4: use explicit ship-frame metadata for front/starboard; PCA is only fallback.
    a_long, a_beam = _v4_mesh_axes_xy_fallback(verts)
    
    # Determine base vector combinations
    # We assume 'long' is Length and 'beam' is Width.
    # Mix them based on quadrant request:
    # LF =  Long + Beam
    # RF =  Long - Beam
    # LR = -Long + Beam
    # RR = -Long - Beam
    # V4: with ship_frame_meta_final.json, 'front' is body +X rather than PCA sign.
    
    if quadrant == 'lf':   dir_vec = a_long + a_beam
    elif quadrant == 'rf': dir_vec = a_long - a_beam
    elif quadrant == 'lr': dir_vec = -a_long + a_beam
    else:                  dir_vec = -a_long - a_beam # rr default
        
    dir_vec /= (np.linalg.norm(dir_vec) + 1e-12)
    
    base_pos = target_pos + np.array([dir_vec[0]*d_model, dir_vec[1]*d_model, 0])
    uav_pos = base_pos + np.array([0, 0, h_model])
    
    return uav_pos, target_pos, base_pos, h_m, d_m, R_m, scale_factor



# -----------------------------
# Reduced-order Exhaust Plume (Buoyant puffs)
# -----------------------------
SHORT_STACK_ELEMS = [353, 2623, 350, 2625, 2624, 2627, 2630, 2635, 2634, 2633, 605, 2631, 2640, 2638, 2637, 2636, 351, 604]
TALL_STACK_ELEMS  = [335]

def _plume_exhaust_exit_temp_fallback_c(stack_name: str, t_now, default_c: float) -> Tuple[float, str]:
    """Fallback only: convert exhaust_source_timeseries_final exit_temp_K to deg C."""
    df = getattr(G_DATA, "v4_exhaust_df", None)
    if df is None or len(df) < 1:
        return float(default_c), "manual_T0_fallback"
    try:
        tcol = _v4_pick_col(df, ["Time_local", "Time", "Date"], required=False)
        scol = _v4_pick_col(df, ["stack_id", "stack"], contains=["stack"], required=False)
        temp_col = _v4_pick_col(df, ["exit_temp_K", "exit_temperature_K"], contains=["exit", "temp"], required=False)
        if tcol is None or scol is None or temp_col is None:
            return float(default_c), "manual_T0_fallback"
        want = "short" if str(stack_name).lower().startswith("short") else "tall"
        sub = df[df[scol].astype(str).str.lower().str.contains(want, na=False)].copy()
        if sub.empty:
            return float(default_c), "manual_T0_fallback"
        stimes = _v4_parse_times(sub[tcol])
        idx = int(_v4_time_index(stimes, [pd.Timestamp(t_now)], mode="relaxed")[0])
        exit_temp_k = _safe_float(sub.iloc[idx].get(temp_col, np.nan), np.nan)
        if np.isfinite(exit_temp_k):
            return float(exit_temp_k - 273.15), "exhaust_exit_temp_K_fallback"
    except Exception:
        pass
    return float(default_c), "manual_T0_fallback"


def _get_stack_top_temperature_now(temp_ds, t_idx: int, elem_ids, stack_name: str, fallback_c: float = np.nan, fallback_label: str = "fallback") -> Tuple[float, dict]:
    """Return stack-top source temperature from the loaded Temp.csv, always interpreted as deg C.

    Ship temperature CSV values are Celsius. Do not infer Kelvin from magnitude;
    hot exhaust-adjacent elements may legitimately be 200-400 deg C.
    """
    stack_l = str(stack_name or "").lower()
    target_eids = SHORT_STACK_ELEMS if stack_l.startswith("short") else TALL_STACK_ELEMS
    diag = {
        "stack": "short_stack" if stack_l.startswith("short") else "tall_stack",
        "target_elems": [int(e) for e in target_eids],
        "hit_elems": [],
        "missing_elems": [],
        "nonfinite_elems": [],
        "hit_count": 0,
        "missing_count": 0,
        "fallback_used": False,
        "fallback_label": "",
        "unit_input": "degC",
        "unit_internal": "K = degC + 273.15 before absolute-temperature physics",
    }
    vals = []
    try:
        if temp_ds is not None and getattr(temp_ds, "values", None) is not None and np.ndim(temp_ds.values) == 2:
            ids = np.asarray(elem_ids, dtype=int).reshape(-1)
            id2i = {int(eid): ii for ii, eid in enumerate(ids)}
            tt = int(np.clip(int(t_idx), 0, temp_ds.values.shape[0] - 1))
            for eid in target_eids:
                eid_i = int(eid)
                if eid_i not in id2i:
                    diag["missing_elems"].append(eid_i)
                    continue
                j = int(id2i[eid_i])
                if j < 0 or j >= temp_ds.values.shape[1]:
                    diag["missing_elems"].append(eid_i)
                    continue
                v = _safe_float(temp_ds.values[tt, j], np.nan)
                if not np.isfinite(v):
                    diag["nonfinite_elems"].append(eid_i)
                    continue
                vals.append(float(v))
                diag["hit_elems"].append(eid_i)
    except Exception as exc:
        diag["error"] = f"{type(exc).__name__}: {exc}"

    diag["hit_count"] = int(len(vals))
    diag["missing_count"] = int(len(diag["missing_elems"]) + len(diag["nonfinite_elems"]))
    if vals:
        source_c = float(np.nanmean(vals))
        diag["source"] = "loaded_Temp_csv_stack_top"
        diag["source_C"] = source_c
        diag["source_K"] = source_c + 273.15
        return source_c, diag

    fallback = _safe_float(fallback_c, np.nan)
    if not np.isfinite(fallback):
        fallback = 380.0 if stack_l.startswith("short") else 480.0
        fallback_label = "hardcoded_manual_T0_last_resort"
    diag["fallback_used"] = True
    diag["fallback_label"] = str(fallback_label or "fallback")
    diag["source"] = diag["fallback_label"]
    diag["source_C"] = float(fallback)
    diag["source_K"] = float(fallback) + 273.15
    return float(fallback), diag

# Target "spec" accepted by user (reasonable visual range, not CFD truth)
# U in [m/s] : (Length L [m], Rise H [m], Bend angle beta [deg] ~ arctan(H/L))
_PLUME_SPEC = {
    "short": {
        "U":  np.array([1.0, 2.0, 3.0]),
        "L":  np.array([70.0, 110.0, 135.0]),
        "H":  np.array([35.0, 28.0, 22.0]),
        "tau_b": 20.0,
        "sigma0": 0.6,
        "beta":  0.16,
    },
    "tall": {
        "U":  np.array([1.0, 2.0, 3.0]),
        "L":  np.array([90.0, 140.0, 165.0]),
        "H":  np.array([55.0, 45.0, 35.0]),
        "tau_b": 22.0,
        "sigma0": 0.7,
        "beta":  0.18,
    }
}

def _interp_piecewise(x, xs, ys):
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    x = float(np.clip(x, xs[0], xs[-1]))
    return float(np.interp(x, xs, ys))

def _find_col_like(df, must_substrs):
    must_substrs = [s.lower() for s in must_substrs]
    for c in df.columns:
        lc = str(c).lower()
        if all(s in lc for s in must_substrs):
            return c
    return None


def _safe_float(v, default=np.nan):
    try:
        x = float(v)
        if np.isfinite(x):
            return x
    except Exception:
        pass
    return float(default)


def _safe_nanmax(arr) -> float:
    a = np.asarray(arr, dtype=float).ravel()
    if a.size < 1 or not np.any(np.isfinite(a)):
        return float(np.nan)
    return float(np.nanmax(a))


def _safe_nanmean(arr) -> float:
    a = np.asarray(arr, dtype=float).ravel()
    if a.size < 1 or not np.any(np.isfinite(a)):
        return float(np.nan)
    return float(np.nanmean(a))


def _safe_nanstd(arr) -> float:
    a = np.asarray(arr, dtype=float).ravel()
    if a.size < 1 or not np.any(np.isfinite(a)):
        return float(np.nan)
    return float(np.nanstd(a))


def _safe_nanpercentile(arr, q: float) -> float:
    a = np.asarray(arr, dtype=float).ravel()
    if a.size < 1 or not np.any(np.isfinite(a)):
        return float(np.nan)
    return float(np.nanpercentile(a, float(q)))


def _to_temp_c(v):
    x = _safe_float(v, np.nan)
    if not np.isfinite(x):
        return np.nan
    return float(x - 273.15) if x > 150.0 else float(x)


def _env_get(env_row, key_groups, default=np.nan):
    if env_row is None:
        return float(default)
    try:
        df1 = env_row.to_frame().T
    except Exception:
        return float(default)
    for ks in key_groups:
        c = _find_col_like(df1, ks)
        if c is not None:
            return _safe_float(env_row.get(c, np.nan), default=default)
    return float(default)


def _mesh_scale_factor(verts):
    if verts is None:
        return 1.0
    return 1000.0 if float(np.max(np.abs(verts))) > 5000.0 else 1.0


def _en_to_mesh_xy(verts, heading_deg, vec_en_xy):
    """Convert horizontal EN vector to mesh XY using heading + explicit V4 body axes."""
    v = np.asarray(vec_en_xy, dtype=float).reshape(2)
    th = math.radians(float(heading_deg) % 360.0)
    f_en = np.array([math.sin(th), math.cos(th)], dtype=float)   # forward
    r_en = np.array([math.cos(th), -math.sin(th)], dtype=float)  # starboard
    comp_f = float(np.dot(v, f_en))
    comp_r = float(np.dot(v, r_en))
    a_long, a_beam = _v4_mesh_axes_xy_fallback(verts)
    out = comp_f * a_long[:2] + comp_r * a_beam[:2]
    n = float(np.linalg.norm(out))
    if n < 1e-12:
        return np.array([1.0, 0.0], dtype=float)
    return out / n


def _elem_area_normals(verts, tri_i, tri_j, tri_k, tri_parent, elem_ids):
    """Return (area_m2, unit_normals) per element id."""
    verts = np.asarray(verts, dtype=float)
    tri_i = np.asarray(tri_i, dtype=int)
    tri_j = np.asarray(tri_j, dtype=int)
    tri_k = np.asarray(tri_k, dtype=int)
    tri_parent = np.asarray(tri_parent).astype(int)
    elem_ids = np.asarray(elem_ids).astype(int)
    ne = int(len(elem_ids))
    if ne < 1 or len(tri_i) < 1:
        return np.zeros((ne,), dtype=float), np.zeros((ne, 3), dtype=float)

    scale = _mesh_scale_factor(verts)
    p0 = verts[tri_i]
    p1 = verts[tri_j]
    p2 = verts[tri_k]
    cross = np.cross(p1 - p0, p2 - p0)
    nlen = np.linalg.norm(cross, axis=1)

    tri_area_m2 = 0.5 * nlen / max(scale * scale, 1e-12)
    tri_n = np.zeros_like(cross, dtype=float)
    ok = nlen > 1e-12
    tri_n[ok] = cross[ok] / nlen[ok, None]

    idx = np.searchsorted(elem_ids, tri_parent)
    valid = (idx >= 0) & (idx < ne) & (elem_ids[np.clip(idx, 0, ne - 1)] == tri_parent)
    if not np.all(valid):
        id_map = {int(eid): i for i, eid in enumerate(elem_ids)}
        idx2 = np.array([id_map.get(int(eid), -1) for eid in tri_parent], dtype=int)
        valid = idx2 >= 0
        idx = idx2
    idx = idx[valid]
    tri_area_m2 = tri_area_m2[valid]
    tri_n = tri_n[valid]

    area = np.bincount(idx, weights=tri_area_m2, minlength=ne).astype(float)
    wn = np.zeros((ne, 3), dtype=float)
    for k in range(3):
        wn[:, k] = np.bincount(idx, weights=tri_n[:, k] * tri_area_m2, minlength=ne).astype(float)
    nrm = np.linalg.norm(wn, axis=1)
    n_unit = np.zeros_like(wn)
    good = nrm > 1e-12
    n_unit[good] = wn[good] / nrm[good, None]
    return area, n_unit


def _build_ship_to_sea_radiative_model(ship_mesh, sea_mesh):
    """
    Build reduced-order diffuse-radiation coupling:
      q_ship_to_sea = K @ M_patch
    where M_patch is patch radiant exitance [W/m^2].
    """
    if ship_mesh is None or sea_mesh is None:
        return None

    s_verts, s_i, s_j, s_k, s_parent, s_elem_ids, s_ctrs = ship_mesh
    w_verts, w_i, w_j, w_k, w_parent, w_elem_ids, w_ctrs = sea_mesh
    s_scale = _mesh_scale_factor(np.asarray(s_verts, dtype=float))
    w_scale = _mesh_scale_factor(np.asarray(w_verts, dtype=float))

    s_area_m2, s_norm = _elem_area_normals(s_verts, s_i, s_j, s_k, s_parent, s_elem_ids)
    w_area_m2, w_norm = _elem_area_normals(w_verts, w_i, w_j, w_k, w_parent, w_elem_ids)
    s_ctrs_m = np.asarray(s_ctrs, dtype=float) / max(s_scale, 1e-12)
    w_ctrs_m = np.asarray(w_ctrs, dtype=float) / max(w_scale, 1e-12)
    if s_ctrs_m.size == 0 or w_ctrs_m.size == 0:
        return None

    # Orient sea normals upward.
    w_norm = np.asarray(w_norm, dtype=float)
    flip_w = w_norm[:, 2] < 0.0
    w_norm[flip_w] *= -1.0
    bad_w = np.linalg.norm(w_norm, axis=1) < 1e-12
    w_norm[bad_w] = np.array([0.0, 0.0, 1.0], dtype=float)
    w_nz = np.clip(w_norm[:, 2], 0.0, 1.0)

    sea_level_m = float(np.nanmedian(w_ctrs_m[:, 2]))
    src_mask = (s_ctrs_m[:, 2] > sea_level_m + 0.05) & np.isfinite(s_area_m2) & (s_area_m2 > 1e-6)
    src_idx = np.where(src_mask)[0]
    if src_idx.size < 8:
        return None

    # Orient ship normals outward based on centroid-to-center direction.
    s_center = np.nanmean(s_ctrs_m, axis=0)
    out_test = np.sum(s_norm * (s_ctrs_m - s_center[None, :]), axis=1)
    flip_s = out_test < 0.0
    s_norm = np.asarray(s_norm, dtype=float)
    s_norm[flip_s] *= -1.0
    bad_s = np.linalg.norm(s_norm, axis=1) < 1e-12
    s_norm[bad_s] = np.array([0.0, 0.0, 1.0], dtype=float)

    # Reduced-order ship patches in (long, beam, z) bins.
    a_long, a_beam = _pca_axes_xy(np.asarray(s_verts, dtype=float))
    cxy = np.nanmean(np.asarray(s_ctrs, dtype=float)[:, :2], axis=0)
    rel_xy_m = (np.asarray(s_ctrs, dtype=float)[:, :2] - cxy[None, :]) / max(s_scale, 1e-12)
    u_long = rel_xy_m @ np.asarray(a_long[:2], dtype=float)
    u_beam = rel_xy_m @ np.asarray(a_beam[:2], dtype=float)
    u_z = s_ctrs_m[:, 2] - sea_level_m

    src_long = u_long[src_idx]
    src_beam = u_beam[src_idx]
    src_z = u_z[src_idx]

    def _edges(v, nb):
        vv = np.asarray(v, dtype=float)
        vv = vv[np.isfinite(vv)]
        if vv.size < 2:
            return np.linspace(-1.0, 1.0, nb + 1)
        lo, hi = np.nanpercentile(vv, [2.0, 98.0])
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi <= lo + 1e-9):
            lo = float(np.nanmin(vv))
            hi = float(np.nanmax(vv))
        if hi <= lo + 1e-9:
            hi = lo + 1.0
        return np.linspace(lo, hi, nb + 1)

    nb_l, nb_b, nb_z = 24, 8, 5
    e_l = _edges(src_long, nb_l)
    e_b = _edges(src_beam, nb_b)
    e_z = _edges(src_z, nb_z)
    b_l = np.clip(np.digitize(src_long, e_l) - 1, 0, nb_l - 1)
    b_b = np.clip(np.digitize(src_beam, e_b) - 1, 0, nb_b - 1)
    b_z = np.clip(np.digitize(src_z, e_z) - 1, 0, nb_z - 1)
    code = b_l + nb_l * (b_b + nb_b * b_z)
    _, inv = np.unique(code, return_inverse=True)

    src_area = s_area_m2[src_idx]
    npatch_raw = int(inv.max()) + 1
    patch_area = np.bincount(inv, weights=src_area, minlength=npatch_raw).astype(float)

    patch_ctr = np.zeros((npatch_raw, 3), dtype=float)
    patch_n = np.zeros((npatch_raw, 3), dtype=float)
    for k in range(3):
        patch_ctr[:, k] = np.bincount(inv, weights=src_area * s_ctrs_m[src_idx, k], minlength=npatch_raw) / np.maximum(patch_area, 1e-12)
        patch_n[:, k] = np.bincount(inv, weights=src_area * s_norm[src_idx, k], minlength=npatch_raw)
    pn = np.linalg.norm(patch_n, axis=1)
    good = pn > 1e-12
    patch_n[good] = patch_n[good] / pn[good, None]
    if np.any(~good):
        vec = patch_ctr[~good] - s_center[None, :]
        vxy = np.linalg.norm(vec[:, :2], axis=1)
        vxy = np.maximum(vxy, 1e-9)
        patch_n[~good, 0] = vec[:, 0] / vxy
        patch_n[~good, 1] = vec[:, 1] / vxy
        patch_n[~good, 2] = 0.0

    keep = patch_area > 0.02
    if int(np.sum(keep)) < 12:
        keep = patch_area > 1e-6
    if int(np.sum(keep)) < 4:
        return None
    keep_idx = np.where(keep)[0]
    old2new = -np.ones((npatch_raw,), dtype=int)
    old2new[keep_idx] = np.arange(len(keep_idx), dtype=int)
    src_patch_idx = old2new[inv]
    valid_src = src_patch_idx >= 0
    src_elem_idx = src_idx[valid_src]
    src_patch_idx = src_patch_idx[valid_src]

    patch_area = patch_area[keep]
    patch_ctr = patch_ctr[keep]
    patch_n = patch_n[keep]
    npatch = len(patch_area)
    nsea = w_ctrs_m.shape[0]
    kappa_air = 0.0035  # weak short-range attenuation

    K = np.zeros((nsea, npatch), dtype=np.float64)
    for p in range(npatch):
        d = w_ctrs_m - patch_ctr[p][None, :]
        r2 = np.einsum("ij,ij->i", d, d)
        r_floor = max(0.8, math.sqrt(max(patch_area[p], 1e-6) / math.pi))
        r2 = np.maximum(r2, r_floor * r_floor)
        r = np.sqrt(r2)
        dir_sr = d / r[:, None]  # source -> receiver
        cos_r = np.clip(np.einsum("ij,ij->i", w_norm, -dir_sr), 0.0, 1.0)
        cos_s = np.clip(np.einsum("ij,j->i", dir_sr, patch_n[p]), 0.0, 1.0)
        K[:, p] = (patch_area[p] / math.pi) * (cos_r * cos_s / r2) * np.exp(-kappa_air * r)

    # Underwater hull -> sea-surface coupling (diffusion-like Green kernel).
    sub_mask = (s_ctrs_m[:, 2] < sea_level_m - 0.05) & np.isfinite(s_area_m2) & (s_area_m2 > 1e-6)
    sub_idx = np.where(sub_mask)[0]
    K_sub = None
    sub_elem_idx = np.array([], dtype=int)
    sub_patch_idx = np.array([], dtype=int)
    sub_elem_area = np.array([], dtype=float)
    if sub_idx.size >= 8:
        dep = np.clip(sea_level_m - s_ctrs_m[sub_idx, 2], 0.0, None)
        sb_l = u_long[sub_idx]
        sb_b = u_beam[sub_idx]
        sb_d = dep
        nb_l2, nb_b2, nb_d2 = 18, 8, 4
        e_l2 = _edges(sb_l, nb_l2)
        e_b2 = _edges(sb_b, nb_b2)
        e_d2 = _edges(sb_d, nb_d2)
        b_l2 = np.clip(np.digitize(sb_l, e_l2) - 1, 0, nb_l2 - 1)
        b_b2 = np.clip(np.digitize(sb_b, e_b2) - 1, 0, nb_b2 - 1)
        b_d2 = np.clip(np.digitize(sb_d, e_d2) - 1, 0, nb_d2 - 1)
        code2 = b_l2 + nb_l2 * (b_b2 + nb_b2 * b_d2)
        _, inv2 = np.unique(code2, return_inverse=True)
        sub_area = s_area_m2[sub_idx]
        npatch2_raw = int(inv2.max()) + 1
        patch2_area = np.bincount(inv2, weights=sub_area, minlength=npatch2_raw).astype(float)
        patch2_ctr = np.zeros((npatch2_raw, 3), dtype=float)
        for k in range(3):
            patch2_ctr[:, k] = np.bincount(inv2, weights=sub_area * s_ctrs_m[sub_idx, k], minlength=npatch2_raw) / np.maximum(patch2_area, 1e-12)

        keep2 = patch2_area > 0.04
        if int(np.sum(keep2)) < 6:
            keep2 = patch2_area > 1e-6
        if int(np.sum(keep2)) >= 3:
            keep2_idx = np.where(keep2)[0]
            old2new2 = -np.ones((npatch2_raw,), dtype=int)
            old2new2[keep2_idx] = np.arange(len(keep2_idx), dtype=int)
            sub_patch_idx = old2new2[inv2]
            valid_sub = sub_patch_idx >= 0
            sub_elem_idx = sub_idx[valid_sub]
            sub_patch_idx = sub_patch_idx[valid_sub]
            patch2_area = patch2_area[keep2]
            patch2_ctr = patch2_ctr[keep2]
            npatch2 = len(patch2_area)
            K_sub = np.zeros((nsea, npatch2), dtype=np.float64)
            z_mix = 2.5
            for p2 in range(npatch2):
                depth = max(0.0, sea_level_m - patch2_ctr[p2, 2])
                sigma_xy = float(np.clip(1.2 + 0.9 * depth + 0.10 * math.sqrt(max(patch2_area[p2], 1e-6)), 1.5, 9.0))
                dxy = w_ctrs_m[:, :2] - patch2_ctr[p2, :2][None, :]
                r2xy = np.einsum("ij,ij->i", dxy, dxy)
                g = np.exp(-r2xy / max(sigma_xy * sigma_xy, 1e-12)) / (math.pi * max(sigma_xy * sigma_xy, 1e-12))
                K_sub[:, p2] = math.exp(-depth / max(z_mix, 1e-9)) * g
            sub_elem_area = np.asarray(s_area_m2[sub_elem_idx], dtype=float)

    # Sea -> ship (reflection / reradiation) coupling on above-water ship faces.
    recv_ship_idx = src_idx.astype(int)
    K_sea2ship = None
    sea_src_elem_idx = np.array([], dtype=int)
    sea_src_patch_idx = np.array([], dtype=int)
    sea_src_elem_area = np.array([], dtype=float)
    if recv_ship_idx.size >= 8:
        ship_center_xy_m = np.nanmean(s_ctrs_m[:, :2], axis=0)
        w_rel_xy = w_ctrs_m[:, :2] - ship_center_xy_m[None, :]
        w_long = w_rel_xy @ np.asarray(a_long[:2], dtype=float)
        w_beam = w_rel_xy @ np.asarray(a_beam[:2], dtype=float)
        w_r = np.hypot(w_long, w_beam)
        sea_src_mask = (w_r <= 500.0) & (w_nz > 0.05) & np.isfinite(w_area_m2) & (w_area_m2 > 1e-8)
        sea_idx = np.where(sea_src_mask)[0]
        if sea_idx.size >= 16:
            sw_long = w_long[sea_idx]
            sw_beam = w_beam[sea_idx]
            nb_ls, nb_bs = 36, 14
            e_ls = _edges(sw_long, nb_ls)
            e_bs = _edges(sw_beam, nb_bs)
            b_ls = np.clip(np.digitize(sw_long, e_ls) - 1, 0, nb_ls - 1)
            b_bs = np.clip(np.digitize(sw_beam, e_bs) - 1, 0, nb_bs - 1)
            code_s = b_ls + nb_ls * b_bs
            _, invs = np.unique(code_s, return_inverse=True)
            sea_area = w_area_m2[sea_idx]
            npatchs_raw = int(invs.max()) + 1
            sea_patch_area = np.bincount(invs, weights=sea_area, minlength=npatchs_raw).astype(float)
            sea_patch_ctr = np.zeros((npatchs_raw, 3), dtype=float)
            sea_patch_n = np.zeros((npatchs_raw, 3), dtype=float)
            for k in range(3):
                sea_patch_ctr[:, k] = np.bincount(
                    invs, weights=sea_area * w_ctrs_m[sea_idx, k], minlength=npatchs_raw
                ) / np.maximum(sea_patch_area, 1e-12)
                sea_patch_n[:, k] = np.bincount(
                    invs, weights=sea_area * w_norm[sea_idx, k], minlength=npatchs_raw
                )
            spn = np.linalg.norm(sea_patch_n, axis=1)
            good_sp = spn > 1e-12
            sea_patch_n[good_sp] = sea_patch_n[good_sp] / spn[good_sp, None]
            sea_patch_n[~good_sp] = np.array([0.0, 0.0, 1.0], dtype=float)
            flip_sp = sea_patch_n[:, 2] < 0.0
            sea_patch_n[flip_sp] *= -1.0

            keep_s = sea_patch_area > 0.08
            if int(np.sum(keep_s)) < 10:
                keep_s = sea_patch_area > 1e-8
            if int(np.sum(keep_s)) >= 4:
                keep_s_idx = np.where(keep_s)[0]
                old2new_s = -np.ones((npatchs_raw,), dtype=int)
                old2new_s[keep_s_idx] = np.arange(len(keep_s_idx), dtype=int)
                sea_src_patch_idx = old2new_s[invs]
                valid_s = sea_src_patch_idx >= 0
                sea_src_elem_idx = sea_idx[valid_s]
                sea_src_patch_idx = sea_src_patch_idx[valid_s]
                sea_patch_area = sea_patch_area[keep_s]
                sea_patch_ctr = sea_patch_ctr[keep_s]
                sea_patch_n = sea_patch_n[keep_s]
                nsp = len(sea_patch_area)
                nrecv = len(recv_ship_idx)
                K_sea2ship = np.zeros((nrecv, nsp), dtype=np.float64)
                for ps in range(nsp):
                    d = s_ctrs_m[recv_ship_idx, :] - sea_patch_ctr[ps][None, :]
                    r2 = np.einsum("ij,ij->i", d, d)
                    r_floor = max(0.8, math.sqrt(max(sea_patch_area[ps], 1e-6) / math.pi))
                    r2 = np.maximum(r2, r_floor * r_floor)
                    r = np.sqrt(r2)
                    dir_sr = d / r[:, None]  # sea source -> ship receiver
                    cos_s = np.clip(np.einsum("ij,j->i", dir_sr, sea_patch_n[ps]), 0.0, 1.0)
                    cos_r = np.clip(np.einsum("ij,ij->i", s_norm[recv_ship_idx, :], -dir_sr), 0.0, 1.0)
                    K_sea2ship[:, ps] = (sea_patch_area[ps] / math.pi) * (cos_s * cos_r / r2) * np.exp(-kappa_air * r)
                sea_src_elem_area = np.asarray(w_area_m2[sea_src_elem_idx], dtype=float)

    dist_like = np.sum(K, axis=1)
    dmax = float(np.nanmax(dist_like)) if dist_like.size else 0.0
    if dmax > 0.0 and np.isfinite(dmax):
        dist_like = dist_like / dmax

    src_elem_area = np.asarray(s_area_m2[src_elem_idx], dtype=float)
    return {
        "K": K,
        "src_elem_idx": src_elem_idx.astype(int),
        "src_patch_idx": src_patch_idx.astype(int),
        "src_elem_area": src_elem_area,
        "K_sub": K_sub,
        "sub_elem_idx": sub_elem_idx.astype(int),
        "sub_patch_idx": sub_patch_idx.astype(int),
        "sub_elem_area": sub_elem_area,
        "K_sea2ship": K_sea2ship,
        "ship_recv_idx": recv_ship_idx.astype(int),
        "sea_src_elem_idx": sea_src_elem_idx.astype(int),
        "sea_src_patch_idx": sea_src_patch_idx.astype(int),
        "sea_src_elem_area": sea_src_elem_area,
        "sea_normals": w_norm,
        "sea_nz": w_nz,
        "sea_centroids_m": w_ctrs_m,
        "sea_dist_like": dist_like,
        "sea_level_m": sea_level_m,
    }


def _resolve_default_sea_path():
    for name in (
        "sea_surface_wideY_narrowX_waves_with_wake_minusX.nas",
        "Sea.nas",
        "sea_surface(STREAM) copy.nas",
        "sea_surface(STREAM).nas",
        "sea_surface(stream).nas",
        "sea_surface.nas",
    ):
        p = _v4_find_file(name)
        if p is not None:
            return p
    return V4_ROOT / "sea_surface.nas"


def _var_display_meta(var_key: str):
    k = str(var_key or "").strip().lower()
    if k in ("temp", "temperature", "t"):
        return "Temperature", "℃"
    if k in ("leave", "leave_radiance", "lleave"):
        return "3–5 μm leave radiance", "W·m⁻²·sr⁻¹"
    if k in ("sensor", "sensor_radiance", "lsens"):
        return "3–5 μm sensor radiance", "W·m⁻²·sr⁻¹"
    return str(var_key).capitalize(), "arb."


def _dataset_unit_for_key(key: str) -> str:
    k = str(key or "").strip().lower()
    if k in ("temp", "temperature", "t"):
        return "℃"
    if k in ("leave", "leave_radiance", "sensor", "sensor_radiance", "lleave", "lsens"):
        return "W·m⁻²·sr⁻¹"
    return "arb."


def _zero_wake_arrays(nsea: int):
    z0 = np.zeros((int(max(nsea, 0)),), dtype=np.float64)
    return z0, z0.copy(), z0.copy()


def _wake_diag_from_fields(wake_mix, wake_foam, wake_hot, extra=None):
    mix = np.asarray(wake_mix, dtype=float).reshape(-1)
    foam = np.asarray(wake_foam, dtype=float).reshape(-1)
    hot = np.asarray(wake_hot, dtype=float).reshape(-1)
    diag = {
        "wake_ref_ok": True,
        "ship_speed_mps": float("nan"),
        "wake_mix_max": float(np.nanmax(mix)) if mix.size else 0.0,
        "wake_mix_mean": float(np.nanmean(mix)) if mix.size else 0.0,
        "wake_foam_max": float(np.nanmax(foam)) if foam.size else 0.0,
        "wake_hot_max": float(np.nanmax(hot)) if hot.size else 0.0,
        "wake_nonzero_ratio": float(np.nanmean(mix > 1e-8)) if mix.size else 0.0,
        "wake_center_xy": [float("nan"), float("nan")],
        "wake_extent_x": 0.0,
        "wake_extent_y": 0.0,
        "zero_wake_reason": "",
        "forward_choice": "nominal",
    }
    if extra:
        diag.update(extra)
    if diag.get("zero_wake_reason") and diag["wake_mix_max"] <= 0.0 and diag["wake_hot_max"] <= 0.0:
        diag["wake_ref_ok"] = bool(diag.get("wake_ref_ok", True))
    return diag


def _format_wake_status(diag=None):
    d = dict(diag or getattr(G_DATA, "wake_last_diag", {}) or {})
    if not d:
        return "Wake diagnostics unavailable"
    reason = str(d.get("zero_wake_reason") or "").strip()
    mix_max = _safe_float(d.get("wake_mix_max", 0.0), 0.0)
    hot_max = _safe_float(d.get("wake_hot_max", 0.0), 0.0)
    nonzero = _safe_float(d.get("wake_nonzero_ratio", 0.0), 0.0)
    speed = _safe_float(d.get("ship_speed_mps", np.nan), np.nan)
    scheme = str(d.get("active_scheme") or _get_active_scheme())
    rebuilt = bool(d.get("sea_runtime_rebuilt", False))
    dt_min = _safe_float(d.get("sea_temp_delta_min", 0.0), 0.0)
    dt_max = _safe_float(d.get("sea_temp_delta_max", 0.0), 0.0)
    if reason and mix_max <= 1e-10 and hot_max <= 1e-10:
        prefix = f"Wake zero | reason={reason}"
    elif nonzero > 0.0 and (abs(dt_max) < 0.15 and abs(dt_min) < 0.15):
        prefix = "Wake computed but weak"
    else:
        prefix = "Wake OK"
    status = (
        f"{prefix} | scheme={scheme} | speed={speed:.2f} m/s"
        f" | wake_mix_max={mix_max:.3f} | wake_hot_max={hot_max:.3f}"
        f" | wake_nonzero_ratio={100.0 * nonzero:.2f}%"
        f" | sea_temp_delta={dt_min:.2f}/{dt_max:.2f} ℃ | rebuilt={rebuilt}"
    )
    hint = str(d.get("visibility_hint") or "").strip()
    if hint:
        status = f"{status} | {hint}"
    return status


def _build_wake_reference(ship_mesh, sea_level_m):
    """Precompute geometry terms used by wake mapping on sea elements."""
    diag = {
        "wake_ref_ok": False,
        "zero_wake_reason": "",
        "water_band_count": 0,
        "ship_elem_count": 0,
        "water_band_source": "none",
        "sea_level_m": float(_safe_float(sea_level_m, np.nan)),
    }
    if ship_mesh is None:
        diag["zero_wake_reason"] = "no ship mesh"
        G_DATA.wake_ref_last_diag = diag
        return None
    try:
        ship_verts = np.asarray(ship_mesh[0], dtype=float)
        ship_elem_ids = np.asarray(ship_mesh[5]).astype(int)
        ship_ctrs_raw = np.asarray(ship_mesh[6], dtype=float)
    except Exception:
        diag["zero_wake_reason"] = "invalid ship mesh"
        G_DATA.wake_ref_last_diag = diag
        return None
    if ship_verts.ndim != 2 or ship_verts.shape[1] < 2 or ship_ctrs_raw.ndim != 2 or ship_ctrs_raw.shape[1] < 3:
        diag["zero_wake_reason"] = "invalid ship mesh centroids"
        G_DATA.wake_ref_last_diag = diag
        return None
    scale = _mesh_scale_factor(ship_verts)
    ship_ctrs_m = ship_ctrs_raw / max(scale, 1e-12)
    diag["ship_elem_count"] = int(ship_ctrs_m.shape[0])
    if ship_ctrs_m.shape[0] < 4:
        diag["zero_wake_reason"] = "insufficient ship elements"
        G_DATA.wake_ref_last_diag = diag
        return None
    z = ship_ctrs_m[:, 2]
    if np.isfinite(sea_level_m):
        z_band = max(1.5, float(np.nanpercentile(np.abs(z - sea_level_m), 65)) if np.isfinite(z).any() else 1.5)
        water_band = np.abs(z - sea_level_m) <= z_band
        band_source = "sea-level z band"
    else:
        water_band = np.isfinite(z)
        band_source = "finite z"
    if int(np.sum(water_band)) < 12:
        pid_arr = getattr(G_DATA, "ship_elem_pid_array", None)
        if pid_arr is None or len(np.asarray(pid_arr).reshape(-1)) != ship_ctrs_m.shape[0]:
            try:
                pid_map = getattr(G_DATA, "ship_elem_pid_map", {}) or {}
                pid_arr = np.array([pid_map.get(int(eid), -9999) for eid in ship_elem_ids], dtype=int)
            except Exception:
                pid_arr = np.full((ship_ctrs_m.shape[0],), -9999, dtype=int)
        else:
            pid_arr = np.asarray(pid_arr, dtype=int).reshape(-1)
        hull_water = np.isin(pid_arr, [1, 2]) & np.isfinite(z)
        if int(np.sum(hull_water)) >= 12:
            water_band = hull_water
            band_source = "PID Hull + Hull-Underwater fallback"
        else:
            hull = (pid_arr == 2) & np.isfinite(z)
            if int(np.sum(hull)) >= 12:
                z_hull = z[hull]
                cut = float(np.nanpercentile(z_hull, 35.0))
                lower_hull = hull & (z <= cut)
                if int(np.sum(lower_hull)) >= 6:
                    water_band = lower_hull
                    band_source = "lower Hull fallback"
                else:
                    water_band = hull
                    band_source = "Hull fallback"
            else:
                finite_z = np.isfinite(z)
                if int(np.sum(finite_z)) >= 12:
                    cut = float(np.nanpercentile(z[finite_z], 35.0))
                    low_z = finite_z & (z <= cut)
                    water_band = low_z if int(np.sum(low_z)) >= 6 else finite_z
                    band_source = "low-z ship fallback"
                else:
                    water_band = finite_z
                    band_source = "finite-z final fallback"
    diag["water_band_count"] = int(np.sum(water_band))
    diag["water_band_source"] = band_source
    if diag["water_band_count"] < 4:
        diag["zero_wake_reason"] = "insufficient water-band ship elements"
        G_DATA.wake_ref_last_diag = diag
        return None
    diag["wake_ref_ok"] = True
    G_DATA.wake_ref_last_diag = diag
    return {
        "ship_verts": ship_verts,
        "ship_ctrs_m": ship_ctrs_m,
        "ship_center_xy_m": np.nanmean(ship_ctrs_m[:, :2], axis=0),
        "water_band": np.asarray(water_band, dtype=bool),
        "diagnostics": diag,
    }


def _compute_wake_fields(wake_ref, sea_ctrs_m, sea_level_m, heading_deg, ship_speed_mps, return_diag: bool = False):
    """
    Build wake factors on sea elements:
      wake_mix: thermal mixing intensity [0..1]
      wake_foam: foam/roughness intensity [0..1]
      wake_hot: near-stern propulsion-heating intensity [0..1]
    """
    nsea = int(len(sea_ctrs_m)) if sea_ctrs_m is not None else 0

    def _finish(mix, foam, hot, extra):
        diag = _wake_diag_from_fields(mix, foam, hot, extra)
        if return_diag:
            return mix, foam, hot, diag
        return mix, foam, hot

    z0, z1, z2 = _zero_wake_arrays(nsea)
    if nsea < 1:
        return _finish(z0, z1, z2, {
            "wake_ref_ok": wake_ref is not None,
            "ship_speed_mps": _safe_float(ship_speed_mps, 0.0),
            "zero_wake_reason": "no sea mesh",
        })
    if wake_ref is None:
        return _finish(z0, z1, z2, {
            "wake_ref_ok": False,
            "ship_speed_mps": _safe_float(ship_speed_mps, 0.0),
            "zero_wake_reason": "no wake_ref",
        })

    speed = float(max(0.0, _safe_float(ship_speed_mps, 0.0)))
    if speed < 0.05:
        return _finish(z0, z1, z2, {
            "wake_ref_ok": True,
            "ship_speed_mps": speed,
            "zero_wake_reason": "speed below threshold",
        })

    ship_ctrs_m = np.asarray(wake_ref["ship_ctrs_m"], dtype=float)
    water_band = np.asarray(wake_ref["water_band"], dtype=bool)
    sea_xyz = np.asarray(sea_ctrs_m, dtype=float)
    xy_use3 = ship_ctrs_m[water_band] if int(np.sum(water_band)) >= 6 else ship_ctrs_m
    xy_use3 = xy_use3[np.isfinite(xy_use3).all(axis=1)]
    if xy_use3.shape[0] < 4:
        return _finish(z0, z1, z2, {
            "wake_ref_ok": True,
            "ship_speed_mps": speed,
            "zero_wake_reason": "insufficient water-band ship elements",
        })

    meta = getattr(G_DATA, "v4_ship_frame_meta", {}) or {}
    fwd3 = np.asarray(meta.get("forward_axis_mesh", [1.0, 0.0, 0.0]), dtype=float)
    stb3 = np.asarray(meta.get("starboard_axis_mesh", [0.0, 1.0, 0.0]), dtype=float)
    if np.linalg.norm(fwd3) < 1e-12 or np.linalg.norm(stb3) < 1e-12:
        a_long, a_beam = _v4_mesh_axes_xy_fallback(wake_ref.get("ship_verts", None))
        fwd3 = np.array([a_long[0], a_long[1], 0.0])
        stb3 = np.array([a_beam[0], a_beam[1], 0.0])
    fwd3 = fwd3 / max(np.linalg.norm(fwd3), 1e-12)
    stb3 = stb3 / max(np.linalg.norm(stb3), 1e-12)

    cur_starboard = 0.0
    cur_forward = 0.0
    try:
        t_hint = getattr(G_DATA, "v4_wake_time_hint", None)
        if t_hint is not None and G_DATA.v4_current_df is not None and G_DATA.v4_current_times is not None:
            ci = int(_v4_time_index(G_DATA.v4_current_times, [pd.Timestamp(t_hint)], mode=("strict" if G_DATA.v4_mode == "strict" else "relaxed"))[0])
            crow = G_DATA.v4_current_df.iloc[ci]
            cur_vec = _en_to_mesh_xy(wake_ref.get("ship_verts", None), heading_deg, np.array([_safe_float(crow.get("u_current_mps", 0.0), 0.0), _safe_float(crow.get("v_current_mps", 0.0), 0.0)]))
            cur_forward = float(np.dot(np.array([cur_vec[0], cur_vec[1], 0.0]), fwd3))
            cur_starboard = float(np.dot(np.array([cur_vec[0], cur_vec[1], 0.0]), stb3))
    except Exception:
        pass

    cfg = getattr(G_DATA, "v4_wake_params", {}) or {}
    foam_cfg = cfg.get("foam", {})
    thermal_cfg = cfg.get("thermal_wake", {})
    mix_cfg = cfg.get("mixing_proxy", {})
    t_hint = getattr(G_DATA, "v4_wake_time_hint", None)
    elapsed = 1e9
    try:
        if t_hint is not None and G_DATA.v4_ship_pose_times is not None and len(G_DATA.v4_ship_pose_times) > 0:
            elapsed = max((pd.Timestamp(t_hint) - pd.Timestamp(G_DATA.v4_ship_pose_times[0])).total_seconds(), 1.0)
    except Exception:
        pass
    if np.isfinite(sea_level_m):
        z_fac = np.exp(-np.abs(np.asarray(sea_ctrs_m, dtype=float)[:, 2] - float(sea_level_m)) / 0.9)
    else:
        z_fac = np.ones((nsea,), dtype=float)
    z_fac = np.asarray(z_fac, dtype=float)

    def _candidate(sign: float, label: str):
        fwd = sign * fwd3
        fproj = xy_use3 @ fwd
        f_min = float(np.nanpercentile(fproj, 2.0))
        f_max = float(np.nanpercentile(fproj, 98.0))
        Lf = max(1e-3, f_max - f_min)
        stern_band = fproj <= (f_min + 0.08 * Lf)
        stern_forward = float(np.nanpercentile(fproj, 3.0))
        stern_starboard = float(np.nanmedian((xy_use3 @ stb3)[stern_band])) if np.any(stern_band) else float(np.nanmedian(xy_use3 @ stb3))
        stern = stern_forward * fwd + stern_starboard * stb3

        rel = sea_xyz - stern[None, :]
        x_pos = np.clip(-(rel @ fwd), 0.0, None)
        eff_speed = max(speed - sign * cur_forward, 0.05)
        y = np.abs((rel @ stb3) - cur_starboard * (x_pos / eff_speed))
        age = x_pos / eff_speed
        wake_len = min(float(cfg.get("wake_length_reference_m", 85.0)), eff_speed * elapsed)
        wake_len = float(np.clip(wake_len, 1.0, 560.0))
        w0 = float(cfg.get("initial_half_width_m", np.clip(2.8 + 0.9 * speed, 2.5, 18.0)))
        diff = max(float(foam_cfg.get("diffusivity_m2_s", 0.1)), 1e-12)
        half_w = w0 + np.sqrt(age) * math.sqrt(diff)
        gate = (x_pos > 0.0) & (x_pos <= wake_len)

        core = np.exp(-0.5 * (y / np.maximum(half_w, 1e-6)) ** 2)
        axial_foam = np.exp(-age / max(float(foam_cfg.get("decay_timescale_s", 140.0)), 1e-6))
        axial_mix = np.exp(-age / max(float(mix_cfg.get("decay_timescale_s", 180.0)), 1e-6))
        axial_hot = np.exp(-age / max(float(thermal_cfg.get("decay_timescale_s", 240.0)), 1e-6))
        kelvin_line = 0.32 * x_pos + 0.7 * w0
        kelvin_w = np.maximum(1.2, 0.40 * half_w)
        kelvin = float(cfg.get("kelvin_shoulder_gain", 0.22)) * np.exp(-((y - kelvin_line) / kelvin_w) ** 2) * axial_mix
        stern_hot = (core + float(cfg.get("stern_hotspot_gain", 0.28)) * np.exp(-0.5 * (x_pos / max(w0, 1e-6)) ** 2)) * axial_hot

        wake_mix = np.zeros((nsea,), dtype=np.float64)
        wake_foam = np.zeros((nsea,), dtype=np.float64)
        wake_hot = np.zeros((nsea,), dtype=np.float64)
        ramp = np.clip(x_pos / max(0.05 * wake_len, 1e-6), 0.0, 1.0)
        wake_mix[gate] = (0.75 * core[gate] * axial_mix[gate] * ramp[gate] + 0.25 * kelvin[gate]) * z_fac[gate]
        wake_foam[gate] = (float(foam_cfg.get("initial_coverage_fraction", 0.32)) * core[gate] * axial_foam[gate] + kelvin[gate]) * z_fac[gate]
        wake_hot[gate] = stern_hot[gate] * z_fac[gate]
        wake_mix = np.clip(wake_mix, 0.0, 1.0)
        wake_foam = np.clip(wake_foam, 0.0, 1.0)
        wake_hot = np.clip(wake_hot, 0.0, 1.0)
        keep = wake_mix > 1e-8
        center = np.nanmean(sea_xyz[keep, :2], axis=0) if np.any(keep) else np.array([np.nan, np.nan], dtype=float)
        extent_x = float(np.nanmax(x_pos[keep]) - np.nanmin(x_pos[keep])) if np.any(keep) else 0.0
        extent_y = float(np.nanmax(y[keep]) - np.nanmin(y[keep])) if np.any(keep) else 0.0
        diag = {
            "wake_ref_ok": True,
            "ship_speed_mps": speed,
            "wake_center_xy": [float(center[0]), float(center[1])],
            "wake_extent_x": extent_x,
            "wake_extent_y": extent_y,
            "zero_wake_reason": "" if np.any(keep) or float(np.nanmax(wake_hot)) > 1e-8 else "wake outside sea mesh or below threshold",
            "forward_choice": label,
            "wake_len_m": float(wake_len),
            "gate_count": int(np.sum(gate)),
            "water_band_count": int(np.sum(water_band)),
        }
        score = float(np.nanmean(wake_mix > 1e-8)) + 0.05 * float(np.nanmax(wake_mix)) + 0.02 * float(np.nanmax(wake_hot))
        return score, wake_mix, wake_foam, wake_hot, diag

    candidates = [_candidate(1.0, "nominal"), _candidate(-1.0, "flipped")]
    score, wake_mix, wake_foam, wake_hot, diag = max(candidates, key=lambda item: item[0])
    diag["forward_candidate_scores"] = {"nominal": float(candidates[0][0]), "flipped": float(candidates[1][0])}
    if score <= 0.0:
        diag["zero_wake_reason"] = diag.get("zero_wake_reason") or "wake outside sea mesh or below threshold"
    return _finish(wake_mix, wake_foam, wake_hot, diag)


def _glint_gate_ok(sun_zen_deg, direct_beam_wm2):
    """Physical gate only: sun above horizon and direct beam > 0."""
    z = _safe_float(sun_zen_deg, np.nan)
    b = _safe_float(direct_beam_wm2, np.nan)
    if not np.isfinite(z) or not np.isfinite(b):
        return False
    return (z < float(GLINT_ENABLE_MAX_SUN_ZENITH_DEG)) and (b > float(GLINT_ENABLE_MIN_DIRECT_BEAM_WM2))


def _v4_solar_mwir_band_irradiance(Ebeam: float, mwir_cache=None) -> Tuple[float, np.ndarray, np.ndarray]:
    """Band-integrated direct solar spectral irradiance using V4 solar file and RSR."""
    mwir = mwir_cache if mwir_cache is not None else _get_active_mwir()
    if G_DATA.v4_solar_df is None or mwir is None:
        return 0.0, np.array([], dtype=float), np.array([], dtype=float)
    df = G_DATA.v4_solar_df
    try:
        tcol = _v4_pick_col(df, ["Date", "Time", "Time_local"])
        wcol = _v4_pick_col(df, ["wavelength_um", "lambda_um", "wavelength"], contains=["wave"])
        ecol = _v4_pick_col(df, ["spectral_irradiance_W_m2_um", "solar_W_m2_um"], contains=["irradiance"])
        all_times = _v4_parse_times(df[tcol])
        unique_times = pd.DatetimeIndex(pd.Series(all_times).drop_duplicates())
        hint = getattr(G_DATA, "v4_glint_time_hint", None)
        if hint is None:
            idx = int(np.nanargmax(pd.to_numeric(df.get("solar_direct_beam_W_m2", pd.Series(np.zeros(len(df)))), errors="coerce").fillna(0).to_numpy()))
            tmatch = pd.Timestamp(all_times[idx])
        else:
            mode = "strict" if str(getattr(G_DATA, "v4_mode", "strict")).lower() == "strict" else "relaxed"
            tmatch = unique_times[int(_v4_time_index(unique_times, [pd.Timestamp(hint)], mode=mode)[0])]
        sub = df.loc[all_times == tmatch]
        lam_s = pd.to_numeric(sub[wcol], errors="coerce").to_numpy(dtype=float)
        E_s = pd.to_numeric(sub[ecol], errors="coerce").to_numpy(dtype=float)
        order = np.argsort(lam_s)
        lam_s = lam_s[order]
        E_s = np.clip(E_s[order], 0.0, np.inf)
        fbeam_col = _v4_pick_col(sub, ["solar_direct_beam_W_m2", "Solar Direct Beam (W/m^2)", "Solar Direct Beam"], required=False)
        if fbeam_col is not None:
            fb = pd.to_numeric(sub[fbeam_col], errors="coerce").dropna()
            if not fb.empty and abs(float(fb.iloc[0])) > 1e-9:
                E_s = E_s * max(float(Ebeam), 0.0) / max(float(fb.iloc[0]), 1e-9)
        lam = np.asarray(mwir["lam"], dtype=float)
        E = np.interp(lam, lam_s, E_s, left=0.0, right=0.0)
        band_weight = np.asarray(mwir.get("band_weight"), dtype=float)
        return float(np.sum(E * band_weight)), lam, E * band_weight
    except Exception:
        return 0.0, np.array([], dtype=float), np.array([], dtype=float)


def _v4_water_fresnel_band(cos_i: float, lam: np.ndarray, weights: np.ndarray) -> float:
    if G_DATA.v4_water_nk_df is None or lam.size < 1 or weights.size < 1:
        return ((1.333 - 1.0) / (1.333 + 1.0)) ** 2
    try:
        df = G_DATA.v4_water_nk_df
        wcol = _v4_pick_col(df, ["wavelength_um", "lambda_um", "wavelength"], contains=["wave"])
        ncol = _v4_pick_col(df, ["n"])
        kcol = _v4_pick_col(df, ["k"])
        w = pd.to_numeric(df[wcol], errors="coerce").to_numpy(dtype=float)
        nn = np.interp(lam, w, pd.to_numeric(df[ncol], errors="coerce").to_numpy(dtype=float), left=np.nan, right=np.nan)
        kk = np.interp(lam, w, pd.to_numeric(df[kcol], errors="coerce").to_numpy(dtype=float), left=np.nan, right=np.nan)
        good = np.isfinite(nn) & np.isfinite(kk) & np.isfinite(weights) & (weights > 0)
        if not np.any(good):
            return ((1.333 - 1.0) / (1.333 + 1.0)) ** 2
        c = float(np.clip(cos_i, 1e-6, 1.0))
        sin2 = max(0.0, 1.0 - c * c)
        m = nn[good] + 1j * kk[good]
        root = np.sqrt(m * m - sin2)
        rs = (c - root) / (c + root)
        rp = (m * m * c - root) / (m * m * c + root)
        F = 0.5 * (np.abs(rs) ** 2 + np.abs(rp) ** 2)
        return float(np.sum(F * weights[good]) / max(np.sum(weights[good]), 1e-30))
    except Exception:
        return ((1.333 - 1.0) / (1.333 + 1.0)) ** 2


def _sun_glint_band_radiance(sea_normals, view_dirs, sun_up, wind_mps, solar_direct_beam_wm2):
    """
    3-5 um directional sun-glint radiance estimate [W m^-2 sr^-1].
    Uses a Beckmann microfacet BRDF with Schlick Fresnel.
    """
    n = np.asarray(sea_normals, dtype=np.float64)
    v = np.asarray(view_dirs, dtype=np.float64)
    s = np.asarray(sun_up, dtype=np.float64).reshape(3)
    if n.ndim != 2 or v.ndim != 2 or n.shape != v.shape or n.shape[1] != 3:
        return np.zeros((n.shape[0] if n.ndim == 2 else 0,), dtype=np.float64)

    s_norm = float(np.linalg.norm(s))
    if s_norm < 1e-12 or s[2] <= 0.0:
        return np.zeros((n.shape[0],), dtype=np.float64)
    s = s / s_norm
    Ebeam = max(0.0, _safe_float(solar_direct_beam_wm2, 0.0))
    if Ebeam <= 1e-9:
        return np.zeros((n.shape[0],), dtype=np.float64)

    Ebeam_mwir, lam_band, solar_weights = _v4_solar_mwir_band_irradiance(Ebeam)
    if Ebeam_mwir <= 1e-12:
        return np.zeros((n.shape[0],), dtype=np.float64)
    mu_i = np.clip(np.einsum("ij,j->i", n, s), 0.0, 1.0)
    mu_o = np.clip(np.einsum("ij,ij->i", n, v), 0.0, 1.0)
    active = (mu_i > 1e-6) & (mu_o > 1e-6)
    if not np.any(active):
        return np.zeros((n.shape[0],), dtype=np.float64)

    h = v + s[None, :]
    hn = np.linalg.norm(h, axis=1)
    good_h = hn > 1e-12
    h[good_h] = h[good_h] / hn[good_h, None]
    cos_nh = np.clip(np.einsum("ij,ij->i", n, h), 1e-6, 1.0)
    tan2 = np.clip((1.0 - cos_nh * cos_nh) / (cos_nh * cos_nh), 0.0, 1e6)

    # Cox-Munk mean-square slope proxy from wind speed.
    mss = float(np.clip(0.003 + 0.00512 * max(0.0, float(wind_mps)), 0.003, 0.06))
    D = np.exp(-tan2 / max(mss, 1e-9)) / (math.pi * max(mss, 1e-9) * np.clip(cos_nh ** 4, 1e-9, None))

    cos_sh = np.clip(np.einsum("ij,j->i", h, s), 0.0, 1.0)
    F = _v4_water_fresnel_band(float(np.nanmean(cos_sh[active])), lam_band, solar_weights)
    brdf = (F * D) / np.maximum(4.0 * mu_i * mu_o, 1e-9)

    L = Ebeam_mwir * mu_i * brdf
    out = np.zeros((n.shape[0],), dtype=np.float64)
    out[active] = L[active]
    return np.maximum(out, 0.0)


def _build_time_index_map(ref_times, query_times):
    """Map query timeline to nearest ref timeline with robust fallback."""
    if ref_times is None or query_times is None:
        return np.array([], dtype=int)
    ref = pd.DatetimeIndex(ref_times)
    qry = pd.DatetimeIndex(query_times)
    n_ref = len(ref)
    n_q = len(qry)
    if n_ref < 1 or n_q < 1:
        return np.array([], dtype=int)
    try:
        idx = ref.get_indexer(qry, method="nearest").astype(int)
    except Exception:
        idx = np.rint(np.linspace(0, n_ref - 1, n_q)).astype(int)
    idx = np.clip(idx, 0, n_ref - 1)
    if int(np.unique(idx).size) <= max(2, int(0.08 * n_ref)):
        idx = np.rint(np.linspace(0, n_ref - 1, n_q)).astype(int)
    else:
        try:
            dt_s = np.abs((ref.values[idx] - qry.values).astype("timedelta64[s]").astype(np.int64))
            span_s = abs(int((ref[-1] - ref[0]).total_seconds())) if n_ref > 1 else 0
            tol_s = max(6 * 3600, int(0.2 * span_s))
            if np.nanmedian(dt_s) > tol_s:
                idx = np.rint(np.linspace(0, n_ref - 1, n_q)).astype(int)
        except Exception:
            pass
    return np.clip(idx, 0, n_ref - 1).astype(int)


def _get_sea_glint_geometry(force_rebuild: bool = False):
    if G_DATA.sea_mesh_data is None:
        return None, None, np.nan
    s_verts, s_i, s_j, s_k, s_parent, s_elem_ids, s_ctrs = G_DATA.sea_mesh_data
    nsea = int(len(s_elem_ids))
    if (
        (not force_rebuild) and
        G_DATA.sea_elem_normals is not None and
        G_DATA.sea_centroids_m is not None and
        len(G_DATA.sea_elem_normals) == nsea and
        len(G_DATA.sea_centroids_m) == nsea
    ):
        return np.asarray(G_DATA.sea_elem_normals, dtype=float), np.asarray(G_DATA.sea_centroids_m, dtype=float), float(G_DATA.sea_level_m)

    _, nrm = _elem_area_normals(s_verts, s_i, s_j, s_k, s_parent, s_elem_ids)
    nrm = np.asarray(nrm, dtype=float)
    flip = nrm[:, 2] < 0.0
    nrm[flip] *= -1.0
    bad = np.linalg.norm(nrm, axis=1) < 1e-12
    nrm[bad] = np.array([0.0, 0.0, 1.0], dtype=float)
    sea_scale = _mesh_scale_factor(np.asarray(s_verts, dtype=float))
    ctrs_m = np.asarray(s_ctrs, dtype=float) / max(sea_scale, 1e-12)
    sea_level_m = float(np.nanmedian(ctrs_m[:, 2]))

    G_DATA.sea_elem_normals = nrm
    G_DATA.sea_centroids_m = ctrs_m
    G_DATA.sea_scale_factor = float(sea_scale)
    G_DATA.sea_level_m = sea_level_m
    return nrm, ctrs_m, sea_level_m


def _uav_position_m(uh, uz, uq):
    if G_DATA.mesh_data is not None:
        try:
            m_verts = np.asarray(G_DATA.mesh_data[0], dtype=float)
            m_scale = _mesh_scale_factor(m_verts)
            h = float(uh) if uh is not None else 150.0
            z = float(uz) if uz is not None else 110.0
            q = str(uq or "lr")
            uav_pos, _, _, _, _, _, _ = get_uav_geometry_robust(m_verts, h, z, q)
            return np.asarray(uav_pos, dtype=float) / max(m_scale, 1e-12)
        except Exception:
            pass
    _, ctrs_m, _ = _get_sea_glint_geometry()
    if ctrs_m is not None and len(ctrs_m) > 0:
        c = np.nanmean(ctrs_m, axis=0)
        h = float(uh) if uh is not None else 150.0
        return np.array([c[0], c[1], c[2] + h], dtype=float)
    return np.array([0.0, 0.0, 150.0], dtype=float)


def _sun_vector_beam_from_env(env_row, mesh_ref, with_diag: bool = False):
    sun_zen = _env_get(env_row, [["sun", "zenith"]], default=np.nan)
    sun_azi = _env_get(env_row, [["sun", "azimuth"]], default=np.nan)
    heading = _env_get(env_row, [["vehicle", "heading"], ["heading"]], default=0.0)
    sun_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if np.isfinite(sun_azi) and np.isfinite(sun_zen) and float(sun_zen) < 90.0:
        az = math.radians(float(sun_azi) % 360.0)
        ze = math.radians(float(np.clip(sun_zen, 0.0, 90.0)))
        h_en = np.array([math.sin(az), math.cos(az)], dtype=float)
        h_mesh = _en_to_mesh_xy(np.asarray(mesh_ref, dtype=float), heading, h_en)
        sun_up = np.array([h_mesh[0] * math.sin(ze), h_mesh[1] * math.sin(ze), math.cos(ze)], dtype=float)
        sn = float(np.linalg.norm(sun_up))
        if sn > 1e-12:
            sun_up = sun_up / sn

    mu0 = float(np.clip(sun_up[2], 0.0, 1.0))
    solar_dir_beam = _env_get(env_row, [["solar", "direct", "beam"]], default=np.nan)
    solar_dir_h = _env_get(env_row, [["solar", "direct", "horiz"]], default=np.nan)
    Gbeam = _safe_float(solar_dir_beam, np.nan)
    if not np.isfinite(Gbeam):
        Gdh = _safe_float(solar_dir_h, np.nan)
        Gbeam = Gdh / max(mu0, 1e-4) if np.isfinite(Gdh) else 0.0
    Gbeam_raw = max(0.0, _safe_float(Gbeam, 0.0))
    gate_on = _glint_gate_ok(sun_zen, Gbeam_raw)
    Gbeam = Gbeam_raw if gate_on else 0.0
    wind = max(0.0, _safe_float(_env_get(env_row, [["wind", "speed"]], default=0.0), 0.0))
    if with_diag:
        diag = {
            "sun_zen": float(sun_zen) if np.isfinite(sun_zen) else np.nan,
            "direct_beam": float(Gbeam_raw),
            "gate_on": bool(gate_on),
            "gate_type": "physics",
        }
        return sun_up, float(Gbeam), float(wind), diag
    return sun_up, float(Gbeam), float(wind)


def _compute_sea_glint_frame(time_index: int, uh, uz, uq):
    if G_DATA.sea_mesh_data is None or G_DATA.env_df is None or G_DATA.env_times is None:
        return None
    normals, ctrs_m, _ = _get_sea_glint_geometry()
    if normals is None or ctrs_m is None or len(ctrs_m) < 1:
        return None
    ref_times = G_DATA.sea_temp_times if (G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0) else (
        _get_active_times() if (_get_active_times() is not None and len(_get_active_times()) > 0) else G_DATA.env_times
    )
    env_map = _build_time_index_map(G_DATA.env_times, ref_times)
    if env_map.size < 1:
        return np.zeros((len(ctrs_m),), dtype=float)
    ti = int(np.clip(int(time_index), 0, len(env_map) - 1))
    env_i = int(env_map[ti])
    env_row = G_DATA.env_df.iloc[env_i]
    try:
        G_DATA.v4_glint_time_hint = pd.Timestamp(ref_times[ti])
    except Exception:
        G_DATA.v4_glint_time_hint = None
    mesh_ref = np.asarray(G_DATA.mesh_data[0], dtype=float) if G_DATA.mesh_data is not None else np.asarray(G_DATA.sea_mesh_data[0], dtype=float)
    sun_up, Gbeam, wind = _sun_vector_beam_from_env(env_row, mesh_ref)
    uav_m = _uav_position_m(uh, uz, uq)
    view_vec = uav_m[None, :] - ctrs_m
    view_len = np.linalg.norm(view_vec, axis=1)
    view_dirs = np.zeros_like(view_vec)
    ok = view_len > 1e-12
    view_dirs[ok] = view_vec[ok] / view_len[ok, None]
    view_dirs[~ok] = np.array([0.0, 0.0, 1.0], dtype=float)
    return _sun_glint_band_radiance(normals, view_dirs, sun_up, wind, Gbeam)


def _compute_sea_glint_series_for_elem(eidx_sea: int, uh, uz, uq):
    if G_DATA.sea_mesh_data is None or G_DATA.env_df is None or G_DATA.env_times is None:
        return None
    normals, ctrs_m, _ = _get_sea_glint_geometry()
    if normals is None or ctrs_m is None:
        return None
    nsea = len(ctrs_m)
    if eidx_sea < 0 or eidx_sea >= nsea:
        return None
    ref_times = G_DATA.sea_temp_times if (G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0) else (
        _get_active_times() if (_get_active_times() is not None and len(_get_active_times()) > 0) else G_DATA.env_times
    )
    ref_times = pd.DatetimeIndex(ref_times)
    env_map = _build_time_index_map(G_DATA.env_times, ref_times)
    if env_map.size < 1:
        return np.zeros((len(ref_times),), dtype=float)
    mesh_ref = np.asarray(G_DATA.mesh_data[0], dtype=float) if G_DATA.mesh_data is not None else np.asarray(G_DATA.sea_mesh_data[0], dtype=float)
    uav_m = _uav_position_m(uh, uz, uq)
    v = uav_m - ctrs_m[eidx_sea]
    vn = float(np.linalg.norm(v))
    if vn < 1e-12:
        view_dir = np.array([[0.0, 0.0, 1.0]], dtype=float)
    else:
        view_dir = (v / vn)[None, :]
    n1 = normals[eidx_sea:eidx_sea + 1]
    out = np.zeros((len(ref_times),), dtype=float)
    for ti, env_i in enumerate(env_map):
        env_row = G_DATA.env_df.iloc[int(env_i)]
        try:
            G_DATA.v4_glint_time_hint = pd.Timestamp(ref_times[ti])
        except Exception:
            G_DATA.v4_glint_time_hint = None
        sun_up, Gbeam, wind = _sun_vector_beam_from_env(env_row, mesh_ref)
        out[ti] = float(_sun_glint_band_radiance(n1, view_dir, sun_up, wind, Gbeam)[0])
    return out


def _v4_ship_brdf_param_arrays(elem_ids):
    elem_ids = np.asarray(elem_ids).astype(int)
    pids = G_DATA.ship_elem_pid_array
    if pids is None or len(pids) != len(elem_ids):
        pids = _v4_update_ship_pid_array()
    if pids is None or len(pids) != len(elem_ids):
        pids = np.full((len(elem_ids),), -1, dtype=int)
    brdf_by_pid = getattr(G_DATA, "v4_ship_brdf_by_pid", {}) or {}
    spec = np.zeros((len(elem_ids),), dtype=float)
    rough = np.ones((len(elem_ids),), dtype=float)
    f0 = np.zeros((len(elem_ids),), dtype=float)
    enabled = np.zeros((len(elem_ids),), dtype=bool)
    models = np.full((len(elem_ids),), "missing", dtype=object)
    for pid in np.unique(pids):
        row = brdf_by_pid.get(int(pid))
        if row is None:
            continue
        mask = pids == int(pid)
        spec[mask] = float(np.clip(_safe_float(row.get("specular_fraction", 0.0), 0.0), 0.0, 1.0))
        rough[mask] = float(np.clip(_safe_float(row.get("roughness", 1.0), 1.0), 0.015, 1.0))
        f0[mask] = float(np.clip(_safe_float(row.get("F0_3_5um_eff", 0.02), 0.02), 0.0, 1.0))
        enabled[mask] = int(_safe_float(row.get("use_ship_glint", 1), 1)) != 0
        models[mask] = str(row.get("brdf_model", "oren_nayar_plus_beckmann")).strip().lower()
    return pids, spec, rough, f0, enabled, models


def _v4_ship_microfacet_brdf(normals, view_dirs, sun_dir, spec, rough, f0, enabled, models):
    n = np.asarray(normals, dtype=float)
    v = np.asarray(view_dirs, dtype=float)
    s = np.asarray(sun_dir, dtype=float).reshape(3)
    ne = n.shape[0]
    if ne < 1:
        return np.zeros((0,), dtype=float)
    sn = float(np.linalg.norm(s))
    if sn < 1e-12 or s[2] <= 0.0:
        return np.zeros((ne,), dtype=float)
    s = s / sn

    mu_o_raw = np.einsum("ij,ij->i", n, v)
    n_eff = n.copy()
    flip = mu_o_raw < 0.0
    n_eff[flip] *= -1.0
    mu_i = np.clip(np.einsum("ij,j->i", n_eff, s), 0.0, 1.0)
    mu_o = np.clip(np.einsum("ij,ij->i", n_eff, v), 0.0, 1.0)
    h = v + s[None, :]
    hn = np.linalg.norm(h, axis=1)
    good_h = hn > 1e-12
    h[good_h] = h[good_h] / hn[good_h, None]
    cos_nh = np.clip(np.einsum("ij,ij->i", n_eff, h), 1e-6, 1.0)
    cos_vh = np.clip(np.einsum("ij,ij->i", v, h), 0.0, 1.0)
    active = enabled & (mu_i > 1e-6) & (mu_o > 1e-6) & good_h
    out = np.zeros((ne,), dtype=float)
    if not np.any(active):
        return out

    for model in np.unique(models[active]):
        m = str(model).lower()
        idx = active & (models == model)
        r = np.clip(rough[idx], 0.015, 1.0)
        F = f0[idx] + (1.0 - f0[idx]) * (1.0 - cos_vh[idx]) ** 5
        a = np.clip(r, 0.015, 1.0)
        if m == "microfacet_refraction_ggx":
            alpha = np.clip(a * a, 0.0005, 1.0)
            a2 = alpha * alpha
            denom = cos_nh[idx] ** 2 * (a2 - 1.0) + 1.0
            D = a2 / (math.pi * np.maximum(denom * denom, 1e-12))
            k = np.clip((alpha + 1.0) ** 2 / 8.0, 1e-4, 1.0)
        else:
            alpha = np.clip(a, 0.015, 1.0)
            tan2 = np.clip((1.0 - cos_nh[idx] ** 2) / np.maximum(cos_nh[idx] ** 2, 1e-12), 0.0, 1e6)
            D = np.exp(-tan2 / np.maximum(alpha * alpha, 1e-12)) / (
                math.pi * np.maximum(alpha * alpha, 1e-12) * np.maximum(cos_nh[idx] ** 4, 1e-12)
            )
            k = np.clip((alpha + 1.0) ** 2 / 8.0, 1e-4, 1.0)
        G_i = mu_i[idx] / np.maximum(mu_i[idx] * (1.0 - k) + k, 1e-12)
        G_o = mu_o[idx] / np.maximum(mu_o[idx] * (1.0 - k) + k, 1e-12)
        brdf = spec[idx] * F * D * G_i * G_o / np.maximum(4.0 * mu_i[idx] * mu_o[idx], 1e-12)
        out[idx] = brdf
    return np.maximum(out, 0.0)


def _compute_ship_glint_frame(time_index: int, uh, uz, uq):
    """Ship-surface reduced-order MWIR glint overlay using fixed-view spectral tau for sensor side."""
    base_mwir = _get_scheme_mwir("base")
    active_mwir = _get_active_mwir()
    if G_DATA.mesh_data is None or G_DATA.env_df is None or G_DATA.env_times is None or base_mwir is None:
        return None
    if G_DATA.v4_ship_brdf_df is None:
        ok, _ = _v4_load_builtin_dependencies(force=False)
        if not ok or G_DATA.v4_ship_brdf_df is None:
            return None
    verts, tri_i, tri_j, tri_k, tri_parent, elem_ids, centroids = G_DATA.mesh_data
    elem_ids = np.asarray(elem_ids).astype(int)
    ne = len(elem_ids)
    if ne < 1:
        return None
    _, normals = _elem_area_normals(verts, tri_i, tri_j, tri_k, tri_parent, elem_ids)
    scale = _mesh_scale_factor(verts)
    ctrs_m = np.asarray(centroids, dtype=float) / max(scale, 1e-12)
    ref_times = _get_active_times()
    if ref_times is None or len(ref_times) < 1:
        ref_times = pd.DatetimeIndex(G_DATA.env_times)
    if len(ref_times) < 1:
        return None
    ti = int(np.clip(int(time_index), 0, len(ref_times) - 1))
    t_ref = pd.Timestamp(ref_times[ti])
    try:
        env_i = int(_v4_time_index(G_DATA.env_times, [t_ref], mode=G_DATA.v4_time_alignment_mode)[0])
    except Exception:
        env_i = int(_build_time_index_map(G_DATA.env_times, [t_ref])[0])
    env_row = G_DATA.env_df.iloc[env_i]
    G_DATA.v4_glint_time_hint = t_ref
    sun_up, Gbeam, wind, diag = _sun_vector_beam_from_env(env_row, np.asarray(verts, dtype=float), with_diag=True)
    uav_m = _uav_position_m(uh, uz, uq)
    view_vec = uav_m[None, :] - ctrs_m
    view_len = np.linalg.norm(view_vec, axis=1)
    view_dirs = np.zeros_like(view_vec)
    ok = view_len > 1e-12
    view_dirs[ok] = view_vec[ok] / view_len[ok, None]
    view_dirs[~ok] = np.array([0.0, 0.0, 1.0], dtype=float)

    Ebeam_mwir, _lam_band, solar_weighted = _v4_solar_mwir_band_irradiance(Gbeam, mwir_cache=base_mwir)
    pids, spec, rough, f0, enabled, models = _v4_ship_brdf_param_arrays(elem_ids)
    zone_masks = _ship_zone_masks()
    sc_mask = np.asarray(zone_masks.get("SC", np.zeros((ne,), dtype=bool)), dtype=bool)
    wetness = np.zeros((ne,), dtype=float)
    spec_use = np.asarray(spec, dtype=float).copy()
    rough_use = np.asarray(rough, dtype=float).copy()
    f0_use = np.asarray(f0, dtype=float).copy()
    scheme = _get_active_scheme()
    wet_params = _get_wet_brdf_scheme_params()
    if scheme != "base" and bool(getattr(G_DATA, "ship_wet_brdf_enable", False)) and np.any(sc_mask):
        wetness = _compute_ship_wetness_field(ti, elem_ids, wet_params)
        spec_wet, rough_wet, f0_wet = _apply_wet_ship_brdf(spec_use[sc_mask], rough_use[sc_mask], f0_use[sc_mask], wetness[sc_mask], wet_params)
        spec_use[sc_mask] = spec_wet
        rough_use[sc_mask] = rough_wet
        f0_use[sc_mask] = f0_wet
    else:
        G_DATA.wet_brdf_last_diag = {"scheme": scheme, "enabled": False, "wetness_mean": 0.0}
    brdf = _v4_ship_microfacet_brdf(normals, view_dirs, sun_up, spec_use, rough_use, f0_use, enabled, models)
    n_eff = normals.copy()
    n_eff[np.einsum("ij,ij->i", n_eff, view_dirs) < 0.0] *= -1.0
    mu_i = np.clip(np.einsum("ij,j->i", n_eff, np.asarray(sun_up, dtype=float).reshape(3)), 0.0, 1.0)
    leave = np.maximum(float(Ebeam_mwir) * mu_i * brdf, 0.0)
    base_profile = _get_base_atmos_profile()
    fog_profile = _get_active_atmos_profile() if scheme != "base" else base_profile
    zone_states = _get_fog_zone_state(scheme, t_ref)
    tau_lambda_base = np.array([], dtype=float)
    tau_lambda_fog = np.array([], dtype=float)
    atmos_index = -1
    fog_atmos_index = -1
    if len(solar_weighted) > 0 and base_profile is not None:
        tau_use_ref, tau_lambda_base, tau_lambda_fog, atmos_index, fog_atmos_index = _lookup_tau_lambda(
            base_profile, fog_profile, t_ref, 1.0 if scheme != "base" else 0.0
        )
        if tau_use_ref.size < 1:
            tau_lambda_base = np.ones_like(np.asarray(solar_weighted, dtype=float), dtype=float)
            tau_lambda_fog = tau_lambda_base
    else:
        tau_lambda_base = np.ones_like(np.asarray(solar_weighted, dtype=float), dtype=float)
        tau_lambda_fog = tau_lambda_base
    sensor_drive_base = float(np.sum(np.asarray(solar_weighted, dtype=float) * tau_lambda_base)) if len(solar_weighted) > 0 else 0.0
    sensor_drive_fog = float(np.sum(np.asarray(solar_weighted, dtype=float) * tau_lambda_fog)) if len(solar_weighted) > 0 else sensor_drive_base
    tau_bar_base = _mwir_tau_bar_at_time(t_ref, base_mwir)
    tau_bar_fog = _mwir_tau_bar_at_time(t_ref, active_mwir if active_mwir is not None else base_mwir)
    zone_weight = np.zeros((ne,), dtype=float)
    zone_by_elem = np.array([_ship_elem_fog_zone(i) for i in range(ne)], dtype=object)
    if scheme != "base":
        for zone in ("SC", "SCC-F", "SCC-A"):
            mask = zone_by_elem == zone
            if not np.any(mask):
                continue
            w = _zone_activity_strength(zone_states.get(zone, {}))
            if zone == "SC":
                if np.any(mask):
                    local = wetness[mask] / max(float(wet_params["wet_strength"]), 1e-6)
                    w_arr = np.clip(w * (0.35 + 0.65 * np.clip(local, 0.0, 1.0)), 0.0, 1.0)
                else:
                    w_arr = np.zeros((int(np.count_nonzero(mask)),), dtype=float)
                zone_weight[mask] = w_arr
            else:
                zone_weight[mask] = float(np.clip(w, 0.0, 1.0))
    sensor_drive = (1.0 - zone_weight) * sensor_drive_base + zone_weight * sensor_drive_fog
    sensor = np.maximum(sensor_drive * mu_i * brdf, 0.0)
    tau_bar_local = (1.0 - zone_weight) * tau_bar_base + zone_weight * tau_bar_fog
    sensor_tau_bar_proxy = np.maximum(tau_bar_local * leave, 0.0)
    sensor_delta = sensor - sensor_tau_bar_proxy
    nonzero = int(np.count_nonzero(np.isfinite(leave) & (leave > 0.0)))
    hit = np.isin(pids, list((getattr(G_DATA, "v4_ship_brdf_by_pid", {}) or {}).keys()))
    diag_out = {
        "time": str(t_ref),
        "scheme": scheme,
        "env_index": env_i,
        "sun_zen": diag.get("sun_zen", np.nan),
        "direct_beam": diag.get("direct_beam", np.nan),
        "wind_mps": wind,
        "Ebeam_mwir": Ebeam_mwir,
        "tau_bar_base": tau_bar_base,
        "tau_bar_fog": tau_bar_fog,
        "tau_bar_mean": float(np.nanmean(tau_bar_local)) if tau_bar_local.size else tau_bar_base,
        "spectral_tau_factor_base": sensor_drive_base / max(float(np.sum(np.asarray(solar_weighted, dtype=float))), 1e-12) if len(solar_weighted) > 0 else 0.0,
        "spectral_tau_factor_fog": sensor_drive_fog / max(float(np.sum(np.asarray(solar_weighted, dtype=float))), 1e-12) if len(solar_weighted) > 0 else 0.0,
        "spectral_tau_factor_mean": float(np.nanmean(sensor_drive / max(float(np.sum(np.asarray(solar_weighted, dtype=float))), 1e-12))) if sensor_drive.size and len(solar_weighted) > 0 else 0.0,
        "atmos_index": atmos_index,
        "fog_atmos_index": fog_atmos_index,
        "nonzero": nonzero,
        "pid_hit_count": int(np.count_nonzero(hit)),
        "pid_missing_count": int(np.count_nonzero(~hit)),
        "models": sorted({str(x) for x in np.unique(models[enabled])}),
        "sensor_model": "sensor_overlay = integral(tau(lambda,t) * L_leave_glint(lambda,t) * R(lambda) dlambda)",
        "sensor_tau_bar_proxy_max": float(np.nanmax(sensor_tau_bar_proxy)) if sensor_tau_bar_proxy.size else np.nan,
        "sensor_spectral_delta_max": float(np.nanmax(np.abs(sensor_delta))) if sensor_delta.size else np.nan,
        "sensor_spectral_delta_mean": float(np.nanmean(sensor_delta)) if sensor_delta.size else np.nan,
        "zone_weight_mean": {
            zone: float(np.nanmean(zone_weight[zone_by_elem == zone])) if np.any(zone_by_elem == zone) else 0.0
            for zone in ("SC", "SCC-F", "SCC-A", "OTHER")
        },
        "wetness_mean_sc": float(np.nanmean(wetness[sc_mask])) if np.any(sc_mask) else 0.0,
        "wet_enabled": bool(getattr(G_DATA, "ship_wet_brdf_enable", False) and scheme != "base"),
    }
    G_DATA.ship_glint_last_diag = diag_out
    return {
        "leave_overlay": leave.astype(float),
        "sensor_overlay": sensor.astype(float),
        "sensor_tau_bar_proxy": sensor_tau_bar_proxy.astype(float),
        "tau_bar": float(np.nanmean(tau_bar_local)) if tau_bar_local.size else tau_bar_base,
        "spectral_tau_factor": float(diag_out["spectral_tau_factor_mean"]),
        "pid_hit_mask": hit,
        "brdf_model_used": models,
        "wetness": wetness.astype(float),
        "zone_weight": zone_weight.astype(float),
        "zone_by_elem": zone_by_elem,
        "diagnostics": diag_out,
    }


def _compute_ship_glint_series_for_elem(eidx_ship: int, uh, uz, uq, key: str = "sensor"):
    ref_times = _get_active_times()
    if G_DATA.mesh_data is None or ref_times is None or len(ref_times) < 1:
        return None
    eidx = int(eidx_ship)
    if eidx < 0 or eidx >= len(G_DATA.mesh_data[5]):
        return None
    k = "leave_overlay" if str(key).lower().startswith("leave") else "sensor_overlay"
    out = np.zeros((len(ref_times),), dtype=float)
    for ti in range(len(ref_times)):
        res = _compute_ship_glint_frame(ti, uh, uz, uq)
        if res is not None and k in res and len(res[k]) > eidx:
            out[ti] = float(res[k][eidx])
    return out


def _rebuild_sea_temperature_series():
    """
    Recompute sea temperature time series from:
      enviroment.csv + current ship temperature field.
    Sea values are stored per sea element and used by rendering/probes/elem curves.
    """
    def _clear_sea_outputs():
        G_DATA.sea_temp_values = None
        G_DATA.sea_temp_times = None
        G_DATA.sea_temp_global = (np.nan, np.nan)
        G_DATA.sea_leave_values = None
        G_DATA.sea_sensor_values = None
        G_DATA.sea_glint_values = None
        G_DATA.sea_leave_global = (np.nan, np.nan)
        G_DATA.sea_sensor_global = (np.nan, np.nan)
        G_DATA.sea_glint_global = (np.nan, np.nan)
        G_DATA.sea_ship_dist_fac = None
        G_DATA.ship_fb_temp = None
        G_DATA.ship_fb_leave = None
        G_DATA.ship_fb_sensor = None
        G_DATA._sea_runtime_signature = None
        G_DATA.wake_runtime_rebuilt_last = False
        G_DATA.wake_last_diag = {
            "active_scheme": _get_active_scheme(),
            "sea_runtime_rebuilt": False,
            "zero_wake_reason": "sea outputs cleared",
        }

    if G_DATA.sea_mesh_data is None:
        _clear_sea_outputs()
        return False, "Sea mesh not loaded"

    ds_temp = _get_active_dataset("temp")
    if ds_temp is None or ds_temp.values is None or ds_temp.values.ndim != 2 or ds_temp.values.shape[0] < 1:
        _clear_sea_outputs()
        return False, "Temp.csv not loaded"
    if G_DATA.env_df is None or G_DATA.env_times is None or len(G_DATA.env_df) < 1:
        _clear_sea_outputs()
        return False, "Env.csv not loaded"

    times = _get_active_times()
    if times is None or len(times) < 1:
        times = G_DATA.env_times
    if times is None or len(times) < 1:
        _clear_sea_outputs()
        return False, "No valid timeline"
    times = pd.DatetimeIndex(times)

    ship_mesh = G_DATA.mesh_data
    sea_mesh = G_DATA.sea_mesh_data
    sea_scale_now = _mesh_scale_factor(np.asarray(sea_mesh[0], dtype=float))
    sea_elem_ids = np.asarray(sea_mesh[5]).astype(int)
    sea_ctrs = np.asarray(sea_mesh[6], dtype=float)
    if sea_ctrs.ndim != 2 or sea_ctrs.shape[1] != 3 or sea_ctrs.shape[0] != len(sea_elem_ids):
        _clear_sea_outputs()
        return False, "Invalid sea mesh centroids"

    rad_model = _build_ship_to_sea_radiative_model(ship_mesh, sea_mesh)
    if rad_model is None:
        K = None
        src_elem_idx = np.array([], dtype=int)
        src_patch_idx = np.array([], dtype=int)
        src_elem_area = np.array([], dtype=float)
        K_sub = None
        sub_elem_idx = np.array([], dtype=int)
        sub_patch_idx = np.array([], dtype=int)
        sub_elem_area = np.array([], dtype=float)
        K_sea2ship = None
        ship_recv_idx = np.array([], dtype=int)
        sea_src_elem_idx = np.array([], dtype=int)
        sea_src_patch_idx = np.array([], dtype=int)
        sea_src_elem_area = np.array([], dtype=float)
        sea_normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(sea_elem_ids), 1))
        sea_nz = np.ones((len(sea_elem_ids),), dtype=float)
        sea_ctrs_m = np.asarray(sea_ctrs, dtype=float) / max(sea_scale_now, 1e-12)
        sea_level_m = float(np.nanmedian(sea_ctrs_m[:, 2]))
        G_DATA.sea_ship_dist_fac = np.zeros((len(sea_elem_ids),), dtype=float)
    else:
        K = np.asarray(rad_model["K"], dtype=np.float64)
        src_elem_idx = np.asarray(rad_model["src_elem_idx"], dtype=int)
        src_patch_idx = np.asarray(rad_model["src_patch_idx"], dtype=int)
        src_elem_area = np.asarray(rad_model["src_elem_area"], dtype=float)
        K_sub = np.asarray(rad_model["K_sub"], dtype=np.float64) if rad_model.get("K_sub") is not None else None
        sub_elem_idx = np.asarray(rad_model["sub_elem_idx"], dtype=int) if rad_model.get("sub_elem_idx") is not None else np.array([], dtype=int)
        sub_patch_idx = np.asarray(rad_model["sub_patch_idx"], dtype=int) if rad_model.get("sub_patch_idx") is not None else np.array([], dtype=int)
        sub_elem_area = np.asarray(rad_model["sub_elem_area"], dtype=float) if rad_model.get("sub_elem_area") is not None else np.array([], dtype=float)
        K_sea2ship = np.asarray(rad_model["K_sea2ship"], dtype=np.float64) if rad_model.get("K_sea2ship") is not None else None
        ship_recv_idx = np.asarray(rad_model["ship_recv_idx"], dtype=int) if rad_model.get("ship_recv_idx") is not None else np.array([], dtype=int)
        sea_src_elem_idx = np.asarray(rad_model["sea_src_elem_idx"], dtype=int) if rad_model.get("sea_src_elem_idx") is not None else np.array([], dtype=int)
        sea_src_patch_idx = np.asarray(rad_model["sea_src_patch_idx"], dtype=int) if rad_model.get("sea_src_patch_idx") is not None else np.array([], dtype=int)
        sea_src_elem_area = np.asarray(rad_model["sea_src_elem_area"], dtype=float) if rad_model.get("sea_src_elem_area") is not None else np.array([], dtype=float)
        sea_normals = np.asarray(rad_model["sea_normals"], dtype=float)
        sea_nz = np.asarray(rad_model["sea_nz"], dtype=float)
        sea_ctrs_m = np.asarray(rad_model["sea_centroids_m"], dtype=float)
        sea_level_m = float(rad_model.get("sea_level_m", np.nanmedian(sea_ctrs_m[:, 2])))
        G_DATA.sea_ship_dist_fac = np.asarray(rad_model["sea_dist_like"], dtype=float)
    G_DATA.sea_elem_normals = np.asarray(sea_normals, dtype=float)
    G_DATA.sea_centroids_m = np.asarray(sea_ctrs_m, dtype=float)
    G_DATA.sea_scale_factor = float(sea_scale_now)
    G_DATA.sea_level_m = float(sea_level_m)
    npatch = (int(K.shape[1]) if K is not None else 0)
    npatch_sub = (int(K_sub.shape[1]) if K_sub is not None else 0)
    npatch_s2h = (int(K_sea2ship.shape[1]) if K_sea2ship is not None else 0)

    nt = len(times)
    nsea = len(sea_elem_ids)
    out = np.empty((nt, nsea), dtype=np.float64)
    out_leave = np.empty((nt, nsea), dtype=np.float64)
    out_sensor = np.empty((nt, nsea), dtype=np.float64)
    out_glint = np.empty((nt, nsea), dtype=np.float64)
    wake_frame_diags = []
    wake_dt_min = []
    wake_dt_max = []
    wake_dt_abs_mean = []
    wake_mix_eff_max = []
    wake_hot_eff_max = []

    ship_temp_vals = np.asarray(ds_temp.values, dtype=float)
    n_ship_t = ship_temp_vals.shape[0]
    n_ship_e = ship_temp_vals.shape[1]
    ship_fb_temp = np.zeros((nt, n_ship_e), dtype=np.float64)
    ship_fb_leave = np.zeros((nt, n_ship_e), dtype=np.float64)
    ship_fb_sensor = np.zeros((nt, n_ship_e), dtype=np.float64)
    env_times = pd.DatetimeIndex(G_DATA.env_times)
    n_env = len(env_times)
    if n_env < 1:
        _clear_sea_outputs()
        return False, "Env timeline is empty"
    try:
        env_idx_map = env_times.get_indexer(times, method="nearest").astype(int)
    except Exception:
        env_idx_map = np.rint(np.linspace(0, n_env - 1, nt)).astype(int)
    env_idx_map = np.clip(env_idx_map, 0, n_env - 1)
    # If absolute timestamps are inconsistent (or all map to one slot),
    # fall back to timeline-normalized mapping so env forcing still varies.
    unique_env = int(np.unique(env_idx_map).size)
    if unique_env <= max(2, int(0.08 * n_env)):
        env_idx_map = np.rint(np.linspace(0, n_env - 1, nt)).astype(int)
    else:
        try:
            dt_s = np.abs((env_times.values[env_idx_map] - times.values).astype("timedelta64[s]").astype(np.int64))
            env_span_s = abs(int((env_times[-1] - env_times[0]).total_seconds())) if n_env > 1 else 0
            tol_s = max(6 * 3600, int(0.2 * env_span_s))
            if np.nanmedian(dt_s) > tol_s:
                env_idx_map = np.rint(np.linspace(0, n_env - 1, nt)).astype(int)
        except Exception:
            pass

    mwir = _get_active_mwir()
    mwir_idx_map = None
    if mwir is not None and isinstance(mwir, dict) and mwir.get("times") is not None:
        try:
            m_times = pd.DatetimeIndex(mwir["times"])
            if len(m_times) > 0:
                try:
                    mwir_idx_map = m_times.get_indexer(times, method="nearest").astype(int)
                except Exception:
                    mwir_idx_map = np.rint(np.linspace(0, len(m_times) - 1, nt)).astype(int)
                mwir_idx_map = np.clip(mwir_idx_map, 0, len(m_times) - 1)
                if int(np.unique(mwir_idx_map).size) <= max(2, int(0.08 * len(m_times))):
                    mwir_idx_map = np.rint(np.linspace(0, len(m_times) - 1, nt)).astype(int)
        except Exception:
            mwir_idx_map = None

    sigma_sb = 5.670374419e-8
    eps_w = 0.97
    eps_ship = 0.95
    eps_w_mwir = 0.96
    wake_mix_gain_scale = float(np.clip(_safe_float(getattr(G_DATA, "wake_mix_gain_scale", 1.0), 1.0), 0.0, 3.0))
    wake_hot_scale = float(np.clip(_safe_float(getattr(G_DATA, "wake_hot_scale", 1.0), 1.0), 0.0, 3.0))
    wake_eps_delta = float(np.clip(_safe_float(getattr(G_DATA, "wake_eps_delta", 0.03), 0.03), 0.0, 0.25))
    rho_ship_mwir = 0.22
    h_hull_water = 180.0
    ship_elem_count = ship_temp_vals.shape[1]
    temp_is_kelvin = bool(np.nanmedian(ship_temp_vals) > 150.0)
    sea_ref_mesh = np.asarray(ship_mesh[0], dtype=float) if ship_mesh is not None else np.asarray(sea_mesh[0], dtype=float)

    # Nominal observer used for sea glint/sensor series (matches UI defaults).
    if ship_mesh is not None:
        try:
            ship_scale = _mesh_scale_factor(np.asarray(ship_mesh[0], dtype=float))
            uav_nom, _, _, _, _, _, _ = get_uav_geometry_robust(np.asarray(ship_mesh[0], dtype=float), 150.0, 110.0, "lr")
            uav_nom_m = np.asarray(uav_nom, dtype=float) / max(ship_scale, 1e-12)
        except Exception:
            c = np.nanmean(sea_ctrs_m, axis=0)
            uav_nom_m = np.array([c[0], c[1], c[2] + 0.15], dtype=float)
    else:
        c = np.nanmean(sea_ctrs_m, axis=0)
        uav_nom_m = np.array([c[0], c[1], c[2] + 0.15], dtype=float)

    view_vec = uav_nom_m[None, :] - sea_ctrs_m
    view_len = np.linalg.norm(view_vec, axis=1)
    view_dirs = np.zeros_like(view_vec)
    v_ok = view_len > 1e-12
    view_dirs[v_ok] = view_vec[v_ok] / view_len[v_ok, None]
    view_dirs[~v_ok] = np.array([0.0, 0.0, 1.0], dtype=float)
    prev_T_elem = None
    wake_ref = _build_wake_reference(ship_mesh, sea_level_m)

    for ti in range(nt):
        env_i = int(np.clip(env_idx_map[ti], 0, len(G_DATA.env_df) - 1))
        env_row = G_DATA.env_df.iloc[env_i]

        Ta = _to_temp_c(_env_get(env_row, [["air", "temperature"], ["ambient", "temperature"]], default=293.15))
        Tbg = _to_temp_c(_env_get(env_row, [["background", "temperature"]], default=Ta + 273.15))
        Tsky = _to_temp_c(_env_get(env_row, [["sky", "temperature"]], default=Ta + 273.15))
        rh_pct = _env_get(env_row, [["relative", "humidity"]], default=75.0)
        wind = _env_get(env_row, [["wind", "speed"]], default=0.0)
        solar_tot = _env_get(env_row, [["solar", "total", "horiz"]], default=0.0)
        solar_diff = _env_get(env_row, [["solar", "diffuse", "horiz"]], default=np.nan)
        solar_dir_beam = _env_get(env_row, [["solar", "direct", "beam"]], default=np.nan)
        solar_dir_h = _env_get(env_row, [["solar", "direct", "horiz"]], default=np.nan)
        sun_zen = _env_get(env_row, [["sun", "zenith"]], default=np.nan)
        sun_azi = _env_get(env_row, [["sun", "azimuth"]], default=np.nan)
        heading = _env_get(env_row, [["vehicle", "heading"], ["heading"]], default=0.0)
        ship_speed = float(max(0.0, _safe_float(_env_get(env_row, [["vehicle", "speed"], ["ship", "speed"]], default=0.0), 0.0)))
        TaK = float(np.clip(Ta + 273.15, 240.0, 340.0))
        TbgK = float(np.clip(Tbg + 273.15, 250.0, 340.0))
        TskyK = float(np.clip(Tsky + 273.15, 220.0, 340.0))
        wind = float(max(0.0, _safe_float(wind, 0.0)))
        rh = float(np.clip(_safe_float(rh_pct, 75.0) / 100.0, 0.0, 1.0))

        # Solar forcing with local sea-surface normal incidence.
        sun_up = np.array([0.0, 0.0, 1.0], dtype=float)
        if np.isfinite(sun_azi) and np.isfinite(sun_zen) and float(sun_zen) < 90.0:
            az = math.radians(float(sun_azi) % 360.0)
            ze = math.radians(float(np.clip(sun_zen, 0.0, 90.0)))
            h_en = np.array([math.sin(az), math.cos(az)], dtype=float)
            h_mesh = _en_to_mesh_xy(sea_ref_mesh, heading, h_en)
            sun_up = np.array([h_mesh[0] * math.sin(ze), h_mesh[1] * math.sin(ze), math.cos(ze)], dtype=float)
            sn = float(np.linalg.norm(sun_up))
            if sn > 1e-12:
                sun_up = sun_up / sn

        mu0 = float(np.clip(sun_up[2], 0.0, 1.0))
        rho_sw = float(np.clip(0.020 + 0.38 * (1.0 - mu0) ** 2.2, 0.02, 0.45))
        alpha_sw = 1.0 - rho_sw
        Gtot = max(0.0, _safe_float(solar_tot, 0.0))
        Gbeam = _safe_float(solar_dir_beam, np.nan)
        if not np.isfinite(Gbeam):
            Gdh = _safe_float(solar_dir_h, np.nan)
            Gbeam = Gdh / max(mu0, 1e-4) if np.isfinite(Gdh) else np.nan
        Gbeam = max(0.0, _safe_float(Gbeam, 0.0))
        Gdiff = _safe_float(solar_diff, np.nan)
        if not np.isfinite(Gdiff):
            Gdh = _safe_float(solar_dir_h, np.nan)
            if np.isfinite(Gdh):
                Gdiff = max(0.0, Gtot - max(0.0, Gdh))
            else:
                Gdiff = max(0.0, Gtot - Gbeam * mu0)
        Gdiff = max(0.0, _safe_float(Gdiff, 0.0))

        cos_inc = np.clip(np.einsum("ij,j->i", sea_normals, sun_up), 0.0, 1.0)
        # Only a fraction of shortwave directly perturbs the skin layer.
        sw_skin_frac = 0.10
        q_sw_elem = sw_skin_frac * alpha_sw * (Gbeam * cos_inc + Gdiff * 0.5 * (1.0 + sea_nz))
        q_sw_mean = float(np.nanmean(q_sw_elem)) if q_sw_elem.size else 0.0

        # Environment-only base skin temperature from flux balance.
        h_conv = 5.8 + 3.8 * wind
        h_evap = (6.0 + 4.0 * wind) * max(0.0, 1.0 - rh)
        # Mixed-layer coupling to bulk sea temperature (dominant for mean level).
        h_mix = 65.0 + 18.0 * wind
        h_lin = h_conv + h_evap + h_mix
        q_lw_down = eps_w * sigma_sb * (TskyK ** 4)
        q_in_base = q_sw_mean + q_lw_down + (h_conv + h_evap) * TaK + h_mix * TbgK

        T_baseK = float(np.clip(TbgK, 260.0, 330.0))
        for _ in range(7):
            f = q_in_base - (eps_w * sigma_sb * (T_baseK ** 4) + h_lin * T_baseK)
            df = -(4.0 * eps_w * sigma_sb * (T_baseK ** 3) + h_lin)
            if abs(df) < 1e-9:
                break
            T_baseK = float(np.clip(T_baseK - f / df, 255.0, 335.0))
        h_rad = 4.0 * eps_w * sigma_sb * (T_baseK ** 3)

        ts = int(np.clip(ti, 0, n_ship_t - 1))
        ship_row = ship_temp_vals[ts, :]
        n_use = int(min(ship_elem_count, ship_row.shape[0]))
        srowK = None
        if n_use > 0:
            srow = np.asarray(ship_row[:n_use], dtype=float)
            srowK = (srow if temp_is_kelvin else (srow + 273.15))

        # Ship -> sea diffuse radiative flux (view-factor reduced-order model).
        q_ship_rad = np.zeros((nsea,), dtype=float)
        if K is not None and npatch > 0 and src_elem_idx.size > 0 and srowK is not None:
            valid_src = src_elem_idx < n_use
            idx_use = src_elem_idx[valid_src]
            patch_use = src_patch_idx[valid_src]
            area_use = src_elem_area[valid_src]
            TsrcK = srowK[idx_use]
            ok = np.isfinite(TsrcK) & np.isfinite(area_use) & (area_use > 1e-9)
            if np.any(ok):
                a_sum = np.bincount(patch_use[ok], weights=area_use[ok], minlength=npatch).astype(float)
                at4_sum = np.bincount(patch_use[ok], weights=area_use[ok] * (TsrcK[ok] ** 4), minlength=npatch).astype(float)
                patch_T4 = np.full((npatch,), TbgK ** 4, dtype=float)
                good = a_sum > 1e-9
                patch_T4[good] = at4_sum[good] / a_sum[good]
                M_patch = eps_ship * sigma_sb * (patch_T4 - TbgK ** 4)
                q_ship_rad = K @ M_patch
                q_ship_rad = np.clip(q_ship_rad, -180.0, 600.0)

        # Underwater hull -> sea surface coupling (convective source in water + vertical diffusion).
        q_ship_sub = np.zeros((nsea,), dtype=float)
        if K_sub is not None and npatch_sub > 0 and sub_elem_idx.size > 0 and srowK is not None:
            valid_sub = sub_elem_idx < n_use
            idx_sub = sub_elem_idx[valid_sub]
            p_sub = sub_patch_idx[valid_sub]
            a_sub = sub_elem_area[valid_sub]
            TsubK = srowK[idx_sub]
            ok2 = np.isfinite(TsubK) & np.isfinite(a_sub) & (a_sub > 1e-9)
            if np.any(ok2):
                qh = h_hull_water * (TsubK[ok2] - TbgK)  # [W/m^2], sign retained
                P_elem = qh * a_sub[ok2]  # [W]
                P_patch = np.bincount(p_sub[ok2], weights=P_elem, minlength=npatch_sub).astype(float)
                q_ship_sub = K_sub @ P_patch
                q_ship_sub = np.clip(q_ship_sub, -500.0, 500.0)

        q_ship = q_ship_rad + q_ship_sub
        try:
            G_DATA.v4_wake_time_hint = pd.Timestamp(times[ti])
        except Exception:
            G_DATA.v4_wake_time_hint = None
        wake_mix, wake_foam, wake_hot, wake_diag = _compute_wake_fields(
            wake_ref, sea_ctrs_m, sea_level_m, heading, ship_speed, return_diag=True
        )

        # Local perturbation uses weaker effective mixing than basin-mean balance.
        h_local = max(8.0, h_conv + h_evap + h_rad + 0.35 * h_mix)
        dT_local = (q_sw_elem - q_sw_mean + q_ship) / h_local
        T_eqC = np.clip(T_baseK - 273.15 + dT_local, -6.0, 45.0)
        # Wake contribution: turbulent mixing toward bulk water + mild stern propulsion heating.
        mix_gain_base = float(np.clip(0.45 + 0.05 * ship_speed, 0.28, 0.95))
        mix_gain = float(np.clip(wake_mix_gain_scale * mix_gain_base, 0.0, 1.8))
        wake_hot_coeff = float(np.clip(wake_hot_scale * (0.10 + 0.09 * ship_speed), 0.0, 1.8))
        dT_wake = mix_gain * wake_mix * (Tbg - T_eqC) + wake_hot_coeff * wake_hot
        wake_frame_diags.append(dict(wake_diag))
        wake_mix_eff_max.append(float(np.nanmax(mix_gain * wake_mix)) if np.size(wake_mix) else 0.0)
        wake_hot_eff_max.append(float(np.nanmax(wake_hot_coeff * wake_hot)) if np.size(wake_hot) else 0.0)
        wake_dt_min.append(float(np.nanmin(dT_wake)) if np.size(dT_wake) else 0.0)
        wake_dt_max.append(float(np.nanmax(dT_wake)) if np.size(dT_wake) else 0.0)
        wake_dt_abs_mean.append(float(np.nanmean(np.abs(dT_wake))) if np.size(dT_wake) else 0.0)
        T_eqC = np.clip(T_eqC + np.clip(dT_wake, -2.8, 3.2), -6.0, 45.0)
        # Skin-layer thermal inertia: suppress non-physical frame-to-frame jumps.
        if ti == 0 or prev_T_elem is None:
            T_elemC = T_eqC
        else:
            try:
                dt_s = float((pd.Timestamp(times[ti]) - pd.Timestamp(times[ti - 1])).total_seconds())
            except Exception:
                dt_s = np.nan
            if (not np.isfinite(dt_s)) or dt_s <= 0.0:
                dt_s = 300.0
            tau_skin = float(np.clip(1600.0 / (0.35 + wind) + 450.0, 420.0, 4800.0))
            alpha_t = 1.0 - math.exp(-dt_s / max(tau_skin, 1e-9))
            T_elemC = np.clip(prev_T_elem + alpha_t * (T_eqC - prev_T_elem), -6.0, 45.0)
        out[ti, :] = T_elemC
        prev_T_elem = np.asarray(T_elemC, dtype=float)

        # Sea MWIR leave/sensor + sun-glint (glint stored separately, not mixed into leave/sensor).
        # Apply physical gate only (sun above horizon + positive direct beam).
        Gbeam_glint = Gbeam if _glint_gate_ok(sun_zen, Gbeam) else 0.0
        try:
            G_DATA.v4_glint_time_hint = pd.Timestamp(times[ti])
        except Exception:
            G_DATA.v4_glint_time_hint = None
        glint = _sun_glint_band_radiance(sea_normals, view_dirs, sun_up, wind, Gbeam_glint)
        # Foam/turbulence in wake suppresses specular glint.
        foam_supp = float((getattr(G_DATA, "v4_foam_props", {}) or {}).get("glint_suppression_factor_foam", 0.2))
        glint = np.asarray(glint, dtype=float) * np.clip(1.0 - (1.0 - foam_supp) * np.asarray(wake_foam, dtype=float), foam_supp, 1.0)
        Bband = _sea_band_blackbody_from_temp_c(T_elemC, mwir_cache=mwir)
        eps_water_v4 = float((getattr(G_DATA, "v4_foam_props", {}) or {}).get("eps_water_3_5um_normal_incidence", eps_w_mwir))
        eps_foam_v4 = float((getattr(G_DATA, "v4_foam_props", {}) or {}).get("eps_foam_3_5um_normal_incidence", min(0.995, eps_w_mwir + wake_eps_delta)))
        eps_mwir_local = np.clip((1.0 - np.asarray(wake_foam, dtype=float)) * eps_water_v4 + np.asarray(wake_foam, dtype=float) * eps_foam_v4, 0.90, 0.995)
        if mwir_idx_map is not None and mwir is not None:
            mi = int(np.clip(mwir_idx_map[ti], 0, len(mwir["times"]) - 1))
            I_Ldown = float(mwir["I_Ldown"][mi])
            I_tauLdown = float(mwir["I_tauLdown"][mi])
            I_Lpath = float(mwir["I_Lpath"][mi])

            Tmin = float(mwir["Tmin"])
            Tstep = float(max(mwir["Tstep"], 1e-9))
            idxT = np.rint((np.asarray(T_elemC, dtype=float) - Tmin) / Tstep).astype(np.int32)
            idxT = np.clip(idxT, 0, len(mwir["Tgrid"]) - 1)
            I_tauB_elem = np.asarray(mwir["I_tauB_grid"][mi, idxT], dtype=float)

            # Band-mean transmittance proxy used only for ship feedback mapping.
            Bref = float(_sea_band_blackbody_from_temp_c(np.array([20.0]), mwir_cache=mwir)[0])
            I_tauBref = float(np.interp(20.0, mwir["Tgrid"], mwir["I_tauB_grid"][mi, :]))
            tau_bar = float(np.clip(I_tauBref / max(Bref, 1e-9), 0.0, 1.2))
        else:
            I_Ldown = float(_sea_band_blackbody_from_temp_c(np.array([Tsky]), mwir_cache=None)[0])
            I_tauLdown = I_Ldown
            I_Lpath = 0.0
            I_tauB_elem = np.asarray(Bband, dtype=float)
            tau_bar = 1.0

        # Response-weighted spectral chain:
        #   L_leave = eps*<B> + (1-eps)*<Ldown>
        #   L_sensor = eps*<tau*B> + (1-eps)*<tau*Ldown> + <Lpath>
        L_leave = eps_mwir_local * np.asarray(Bband, dtype=float) + (1.0 - eps_mwir_local) * I_Ldown
        L_sensor = eps_mwir_local * I_tauB_elem + (1.0 - eps_mwir_local) * I_tauLdown + I_Lpath
        out_glint[ti, :] = np.asarray(glint, dtype=np.float64)
        out_leave[ti, :] = np.asarray(np.clip(L_leave, 0.0, None), dtype=np.float64)
        out_sensor[ti, :] = np.asarray(np.clip(L_sensor, 0.0, None), dtype=np.float64)

        # Sea -> ship feedback writeback (radiative + reradiation closure).
        if (
            K_sea2ship is not None and npatch_s2h > 0 and ship_recv_idx.size > 0 and
            sea_src_elem_idx.size > 0 and srowK is not None and n_use > 0
        ):
            idxs = sea_src_elem_idx
            ps = sea_src_patch_idx
            a_s = sea_src_elem_area
            valid_s = (idxs >= 0) & (idxs < nsea) & np.isfinite(a_s) & (a_s > 1e-10) & (ps >= 0) & (ps < npatch_s2h)
            if np.any(valid_s):
                idxs = idxs[valid_s]
                ps = ps[valid_s]
                a_s = a_s[valid_s]
                a_sum_s = np.bincount(ps, weights=a_s, minlength=npatch_s2h).astype(float)
                good_s = a_sum_s > 1e-12
                if np.any(good_s):
                    # Thermal longwave part (for ship temperature feedback).
                    TseaK = np.asarray(T_elemC[idxs], dtype=float) + 273.15
                    t4_sum = np.bincount(ps, weights=a_s * (TseaK ** 4), minlength=npatch_s2h).astype(float)
                    patch_t4 = np.full((npatch_s2h,), TbgK ** 4, dtype=float)
                    patch_t4[good_s] = t4_sum[good_s] / np.maximum(a_sum_s[good_s], 1e-12)
                    M_sea_patch = eps_w * sigma_sb * (patch_t4 - TbgK ** 4)
                    q_ship_from_sea = K_sea2ship @ M_sea_patch
                    recv_mask = (ship_recv_idx >= 0) & (ship_recv_idx < n_use)
                    recv = ship_recv_idx[recv_mask]
                    if recv.size > 0:
                        q_use = np.asarray(q_ship_from_sea[recv_mask], dtype=float)
                        TrecvK = np.asarray(srowK[recv], dtype=float)
                        h_ship = 12.0 + 4.0 * wind + 4.0 * eps_ship * sigma_sb * np.clip(TrecvK, 240.0, 700.0) ** 3
                        dT_ship = np.clip(q_use / np.maximum(h_ship, 1.0), -2.5, 2.5)
                        ship_fb_temp[ti, recv] = dT_ship

                        # MWIR radiance feedback (sea reradiation reflected by ship).
                        eps_src = np.asarray(eps_mwir_local[idxs], dtype=float)
                        Lhemi_sea = eps_src * np.asarray(Bband[idxs], dtype=float) + (1.0 - eps_src) * I_Ldown
                        L_sum = np.bincount(ps, weights=a_s * Lhemi_sea, minlength=npatch_s2h).astype(float)
                        patch_L = np.zeros((npatch_s2h,), dtype=float)
                        patch_L[good_s] = L_sum[good_s] / np.maximum(a_sum_s[good_s], 1e-12)
                        dL_leave = np.clip(rho_ship_mwir * (K_sea2ship @ patch_L), -8.0, 8.0)
                        dL_use = np.asarray(dL_leave[recv_mask], dtype=float)
                        ship_fb_leave[ti, recv] = dL_use
                        ship_fb_sensor[ti, recv] = (tau_bar * dL_use)

    G_DATA.sea_temp_values = out
    G_DATA.sea_temp_times = times
    G_DATA.sea_temp_global = (float(np.nanmin(out)), float(np.nanmax(out)))
    G_DATA.sea_leave_values = out_leave
    G_DATA.sea_sensor_values = out_sensor
    G_DATA.sea_glint_values = out_glint
    G_DATA.sea_leave_global = (float(np.nanmin(out_leave)), float(np.nanmax(out_leave)))
    G_DATA.sea_sensor_global = (float(np.nanmin(out_sensor)), float(np.nanmax(out_sensor)))
    G_DATA.sea_glint_global = (float(np.nanmin(out_glint)), float(np.nanmax(out_glint)))
    G_DATA.ship_fb_temp = ship_fb_temp
    G_DATA.ship_fb_leave = ship_fb_leave
    G_DATA.ship_fb_sensor = ship_fb_sensor
    if G_DATA.sea_ship_dist_fac is None or len(np.asarray(G_DATA.sea_ship_dist_fac).ravel()) != nsea:
        G_DATA.sea_ship_dist_fac = np.zeros((nsea,), dtype=float)
    if wake_frame_diags:
        mix_max = np.array([_safe_float(d.get("wake_mix_max", 0.0), 0.0) for d in wake_frame_diags], dtype=float)
        mix_mean = np.array([_safe_float(d.get("wake_mix_mean", 0.0), 0.0) for d in wake_frame_diags], dtype=float)
        foam_max = np.array([_safe_float(d.get("wake_foam_max", 0.0), 0.0) for d in wake_frame_diags], dtype=float)
        hot_raw_max = np.array([_safe_float(d.get("wake_hot_max", 0.0), 0.0) for d in wake_frame_diags], dtype=float)
        mix_eff = np.asarray(wake_mix_eff_max, dtype=float) if wake_mix_eff_max else mix_max
        hot_eff = np.asarray(wake_hot_eff_max, dtype=float) if wake_hot_eff_max else hot_raw_max
        nonzero = np.array([_safe_float(d.get("wake_nonzero_ratio", 0.0), 0.0) for d in wake_frame_diags], dtype=float)
        best_i = int(np.nanargmax(mix_eff + hot_eff)) if mix_eff.size else 0
        best_diag = dict(wake_frame_diags[best_i]) if wake_frame_diags else {}
        zero_reason = ""
        if float(np.nanmax(mix_eff)) <= 1e-10 and float(np.nanmax(hot_eff)) <= 1e-10:
            reasons = [str(d.get("zero_wake_reason") or "").strip() for d in wake_frame_diags]
            zero_reason = next((r for r in reasons if r), "wake all zero")
        ds_active = _get_active_dataset("temp")
        temp_span = float((ds_active.global_max - ds_active.global_min) if ds_active is not None else np.nan)
        dt_max = float(np.nanmax(wake_dt_max)) if wake_dt_max else 0.0
        dt_min = float(np.nanmin(wake_dt_min)) if wake_dt_min else 0.0
        visibility_hint = ""
        if float(np.nanmax(mix_max)) > 1e-8 and np.isfinite(temp_span) and temp_span > 80.0:
            visibility_hint = "color range may hide wake; try Temperature range 10–25 ℃"
        G_DATA.wake_last_diag = {
            **best_diag,
            "active_scheme": _get_active_scheme(),
            "wake_ref_ok": bool(wake_ref is not None),
            "wake_mix_raw_max": float(np.nanmax(mix_max)) if mix_max.size else 0.0,
            "wake_mix_max": float(np.nanmax(mix_eff)) if mix_eff.size else 0.0,
            "wake_mix_mean": float(np.nanmean(mix_mean)) if mix_mean.size else 0.0,
            "wake_foam_max": float(np.nanmax(foam_max)) if foam_max.size else 0.0,
            "wake_hot_raw_max": float(np.nanmax(hot_raw_max)) if hot_raw_max.size else 0.0,
            "wake_hot_max": float(np.nanmax(hot_eff)) if hot_eff.size else 0.0,
            "wake_nonzero_ratio": float(np.nanmax(nonzero)) if nonzero.size else 0.0,
            "sea_temp_delta_min": dt_min,
            "sea_temp_delta_max": dt_max,
            "sea_temp_delta_abs_mean": float(np.nanmean(wake_dt_abs_mean)) if wake_dt_abs_mean else 0.0,
            "sea_runtime_rebuilt": True,
            "zero_wake_reason": zero_reason,
            "visibility_hint": visibility_hint,
            "wake_ref_diag": dict(getattr(G_DATA, "wake_ref_last_diag", {}) or {}),
        }
    else:
        G_DATA.wake_last_diag = {
            "active_scheme": _get_active_scheme(),
            "wake_ref_ok": bool(wake_ref is not None),
            "sea_runtime_rebuilt": True,
            "zero_wake_reason": "no wake frames evaluated",
        }
    G_DATA.wake_runtime_rebuilt_last = True
    return True, f"Sea temp rebuilt (nt={nt}, nsea={nsea})"


def _all_elem_ids_combined():
    ids = []
    if G_DATA.mesh_data is not None:
        ids.append(np.asarray(G_DATA.mesh_data[5]).astype(int))
    if G_DATA.sea_mesh_data is not None:
        ids.append(np.asarray(G_DATA.sea_mesh_data[5]).astype(int))
    if not ids:
        return np.array([], dtype=int)
    return np.unique(np.concatenate(ids))


def _ship_feedback_array_for_key(key: str):
    k = str(key or "").lower().strip()
    if k in ("temp", "temperature", "t"):
        return G_DATA.ship_fb_temp
    if k in ("leave", "leave_radiance", "lleave"):
        return G_DATA.ship_fb_leave
    if k in ("sensor", "sensor_radiance", "lsens"):
        return G_DATA.ship_fb_sensor
    return None


def _ship_row_with_feedback(key: str, t_idx: int, n_elem: Optional[int] = None):
    ds = _get_active_dataset(key)
    if ds is None or ds.values is None or ds.values.ndim != 2 or ds.values.shape[0] < 1:
        n = int(n_elem or 0)
        return np.full((n,), np.nan, dtype=float)
    tt = int(np.clip(int(t_idx), 0, ds.values.shape[0] - 1))
    n_src = int(ds.values.shape[1])
    n = int(n_elem) if n_elem is not None else n_src
    out = np.full((n,), np.nan, dtype=float)
    n_copy = int(min(n, n_src))
    if n_copy > 0:
        out[:n_copy] = ds.values[tt, :n_copy].astype(float)
    fb = None if str(getattr(G_DATA, "v4_mode", "strict")).lower() == "strict" else _ship_feedback_array_for_key(key)
    if fb is not None and np.ndim(fb) == 2 and fb.shape[0] > tt and fb.shape[1] > 0:
        n_fb = int(min(n_copy, fb.shape[1]))
        if n_fb > 0:
            out[:n_fb] = np.asarray(out[:n_fb], dtype=float) + np.asarray(fb[tt, :n_fb], dtype=float)
    return out


def _ship_series_with_feedback(key: str, elem_idx: int):
    ds = _get_active_dataset(key)
    if ds is None or ds.values is None or ds.values.ndim != 2:
        return None
    j = int(elem_idx)
    if j < 0 or j >= ds.values.shape[1]:
        return None
    y = ds.values[:, j].astype(float)
    fb = None if str(getattr(G_DATA, "v4_mode", "strict")).lower() == "strict" else _ship_feedback_array_for_key(key)
    if fb is not None and np.ndim(fb) == 2 and fb.shape[1] > j:
        n = int(min(len(y), fb.shape[0]))
        if n > 0:
            y = y.copy()
            y[:n] = y[:n] + np.asarray(fb[:n, j], dtype=float)
    return y


def _ship_matrix_with_feedback(key: str, n_elem: Optional[int] = None):
    ds = _get_active_dataset(key)
    if ds is None or ds.values is None or ds.values.ndim != 2 or ds.values.shape[0] < 1:
        return None
    vals = np.asarray(ds.values, dtype=float)
    nt, n_src = vals.shape
    n = int(n_elem) if n_elem is not None else int(n_src)
    if n < 1:
        return np.zeros((nt, 0), dtype=float)
    out = np.full((nt, n), np.nan, dtype=float)
    n_copy = int(min(n, n_src))
    if n_copy > 0:
        out[:, :n_copy] = vals[:, :n_copy]
    fb = None if str(getattr(G_DATA, "v4_mode", "strict")).lower() == "strict" else _ship_feedback_array_for_key(key)
    if fb is not None and np.ndim(fb) == 2 and fb.shape[0] > 0 and fb.shape[1] > 0 and n_copy > 0:
        nt_fb = int(min(nt, fb.shape[0]))
        ne_fb = int(min(n_copy, fb.shape[1]))
        if nt_fb > 0 and ne_fb > 0:
            out[:nt_fb, :ne_fb] = (
                np.asarray(out[:nt_fb, :ne_fb], dtype=float) + np.asarray(fb[:nt_fb, :ne_fb], dtype=float)
            )
    return out


def _ship_element_areas():
    if G_DATA.mesh_data is None:
        return None
    try:
        verts, tri_i, tri_j, tri_k, tri_parent, elem_ids, _ = G_DATA.mesh_data
        area, _ = _elem_area_normals(verts, tri_i, tri_j, tri_k, tri_parent, elem_ids)
        area = np.asarray(area, dtype=float)
        if area.ndim != 1 or area.shape[0] != len(np.asarray(elem_ids).astype(int)):
            return None
        return area
    except Exception:
        return None


def _timeline_for_export(n_frames: int):
    n = int(max(0, n_frames))
    if n < 1:
        return np.array([], dtype=object)
    candidates = [_get_active_times(), G_DATA.times, G_DATA.sea_temp_times, G_DATA.env_times]
    for cand in candidates:
        try:
            if cand is None or len(cand) < n:
                continue
        except Exception:
            continue
        try:
            t = pd.DatetimeIndex(cand[:n])
            if not t.isna().all():
                return t.astype(str).to_numpy()
        except Exception:
            pass
        try:
            return np.asarray(cand[:n], dtype=object)
        except Exception:
            continue
    return np.arange(n, dtype=int)


def _build_global_timeseries_export(uh=150.0, uz=110.0, uq="lr"):
    if G_DATA.mesh_data is None:
        return None, "Ship mesh not loaded"

    ship_elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    n_ship = int(len(ship_elem_ids))
    if n_ship < 1:
        return None, "Ship mesh has no element IDs"

    T_ship = _ship_matrix_with_feedback("temp", n_elem=n_ship)
    if T_ship is None:
        return None, "Temp.csv not loaded"

    L_sensor = _ship_matrix_with_feedback("sensor", n_elem=n_ship)
    if L_sensor is None:
        return None, "Sensor.csv not loaded"

    if G_DATA.sea_sensor_values is None:
        return None, "Sea sensor series unavailable (load Sea.nas + Env.csv + Temp.csv)"
    L_sea = np.asarray(G_DATA.sea_sensor_values, dtype=float)
    if L_sea.ndim != 2 or L_sea.shape[0] < 1:
        return None, "Sea sensor series is invalid"

    n_frames = int(min(T_ship.shape[0], L_sensor.shape[0], L_sea.shape[0]))
    if n_frames < 1:
        return None, "No overlapping frames among temp/sensor/sea-sensor"

    time_col = _timeline_for_export(n_frames)
    areas = _ship_element_areas()
    if areas is None or areas.shape[0] != n_ship:
        areas = np.full((n_ship,), np.nan, dtype=float)

    glint_mean = np.full((n_frames,), np.nan, dtype=float)
    if G_DATA.sea_glint_values is not None:
        gl = np.asarray(G_DATA.sea_glint_values, dtype=float)
        if gl.ndim == 2 and gl.shape[0] > 0:
            ng = int(min(n_frames, gl.shape[0]))
            for ti in range(ng):
                glint_mean[ti] = _safe_nanmean(gl[ti, :])

    uh_use = _safe_float(uh, 150.0)
    uz_use = _safe_float(uz, 110.0)
    uq_use = str(uq or "lr").lower().strip()
    if uq_use not in ("lf", "rf", "lr", "rr"):
        uq_use = "lr"
    if not np.isfinite(uh_use):
        uh_use = 150.0
    if not np.isfinite(uz_use):
        uz_use = 110.0

    rows = []
    for ti in range(n_frames):
        t_ship_row = np.asarray(T_ship[ti, :], dtype=float)
        l_ship_row = np.asarray(L_sensor[ti, :], dtype=float)
        l_sea_row = np.asarray(L_sea[ti, :], dtype=float)

        t_max = _safe_nanmax(t_ship_row)
        t_mean = _safe_nanmean(t_ship_row)
        t_p95 = _safe_nanpercentile(t_ship_row, 95.0)

        l_max = _safe_nanmax(l_ship_row)
        l_mean = _safe_nanmean(l_ship_row)
        l_p95 = _safe_nanpercentile(l_ship_row, 95.0)

        sea_mean = _safe_nanmean(l_sea_row)
        sea_std = _safe_nanstd(l_sea_row)
        threshold = (sea_mean + 3.0 * sea_std) if (np.isfinite(sea_mean) and np.isfinite(sea_std)) else np.nan

        if np.isfinite(threshold):
            hot_mask = np.isfinite(l_ship_row) & (l_ship_row > float(threshold))
            n_hot = int(np.sum(hot_mask))
            a_hot = float(np.nansum(areas[hot_mask])) if areas.shape[0] == l_ship_row.shape[0] else float(np.nan)
        else:
            n_hot = np.nan
            a_hot = np.nan

        if not np.isfinite(glint_mean[ti]):
            try:
                glint_mean[ti] = _safe_nanmean(_compute_sea_glint_frame(ti, uh_use, uz_use, uq_use))
            except Exception:
                pass

        contrast = (l_mean - sea_mean) if (np.isfinite(l_mean) and np.isfinite(sea_mean)) else np.nan
        time_val = time_col[ti] if ti < len(time_col) else ti
        rows.append({
            "Time": time_val,
            "T_max": t_max,
            "T_mean": t_mean,
            "T_p95": t_p95,
            "L_max": l_max,
            "L_mean": l_mean,
            "L_p95": l_p95,
            "Sea_Mean": sea_mean,
            "Sea_Std": sea_std,
            "Glint_Intensity": glint_mean[ti],
            "Threshold": threshold,
            "N_hot": n_hot,
            "A_hot": a_hot,
            "Contrast": contrast,
        })

    df = pd.DataFrame(rows, columns=[
        "Time",
        "T_max", "T_mean", "T_p95",
        "L_max", "L_mean", "L_p95",
        "Sea_Mean", "Sea_Std", "Glint_Intensity",
        "Threshold", "N_hot", "A_hot", "Contrast",
    ])
    return df, f"Global stats built: {n_frames} frames"


def _build_hotspot_frequency_export():
    if G_DATA.mesh_data is None:
        return None, "Ship mesh not loaded"
    if G_DATA.sea_sensor_values is None:
        return None, "Sea sensor series unavailable (load Sea.nas + Env.csv + Temp.csv)"

    ship_elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int)
    ship_centroids = np.asarray(G_DATA.mesh_data[6], dtype=float)
    n_ship = int(len(ship_elem_ids))
    if n_ship < 1:
        return None, "Ship mesh has no element IDs"
    if ship_centroids.ndim != 2 or ship_centroids.shape[0] != n_ship or ship_centroids.shape[1] < 3:
        return None, "Ship mesh centroids are invalid"

    L_sensor = _ship_matrix_with_feedback("sensor", n_elem=n_ship)
    if L_sensor is None:
        return None, "Sensor.csv not loaded"
    L_sea = np.asarray(G_DATA.sea_sensor_values, dtype=float)
    if L_sea.ndim != 2 or L_sea.shape[0] < 1:
        return None, "Sea sensor series is invalid"

    n_frames = int(min(L_sensor.shape[0], L_sea.shape[0]))
    if n_frames < 1:
        return None, "No overlapping frames between ship sensor and sea sensor"

    sea_mean = np.array([_safe_nanmean(L_sea[ti, :]) for ti in range(n_frames)], dtype=float)
    sea_std = np.array([_safe_nanstd(L_sea[ti, :]) for ti in range(n_frames)], dtype=float)
    threshold = sea_mean + 3.0 * sea_std

    hot_count = np.zeros((n_ship,), dtype=np.int64)
    for ti in range(n_frames):
        if not np.isfinite(threshold[ti]):
            continue
        row = np.asarray(L_sensor[ti, :], dtype=float)
        hot_mask = np.isfinite(row) & (row > float(threshold[ti]))
        hot_count += hot_mask.astype(np.int64)

    if n_frames > 0:
        freq = hot_count.astype(float) / float(n_frames)
    else:
        freq = np.full((n_ship,), np.nan, dtype=float)

    df = pd.DataFrame({
        "Element_ID": ship_elem_ids.astype(int),
        "Centroid_X": ship_centroids[:, 0].astype(float),
        "Centroid_Y": ship_centroids[:, 1].astype(float),
        "Centroid_Z": ship_centroids[:, 2].astype(float),
        "Hot_Count": hot_count.astype(int),
        "Total_Frames": np.full((n_ship,), n_frames, dtype=int),
        "Frequency": freq.astype(float),
    })
    return df, f"Hotspot frequency built: {n_ship} elements, {n_frames} frames"


KALEIDO_EXPORT_HINT = (
    "static image export requires kaleido; install with pip install -U kaleido; "
    "Kaleido v1 may require Chrome/Chromium installed."
)
PIL_EXPORT_HINT = "TIFF conversion requires Pillow; install with pip install pillow."

CURRENT_VIEW_LEGACY_TARGET_WIDTHS = {
    "2k": 2560,
    "4k": 3840,
    "6k": 5760,
}


def _current_view_base_size(fig=None):
    width = None
    height = None
    try:
        layout = fig.layout if hasattr(fig, "layout") else (fig or {}).get("layout", {})
        width = getattr(layout, "width", None) if not isinstance(layout, dict) else layout.get("width")
        height = getattr(layout, "height", None) if not isinstance(layout, dict) else layout.get("height")
    except Exception:
        width = height = None
    try:
        width = int(width) if width else 1600
        height = int(height) if height else 900
    except Exception:
        width, height = 1600, 900
    return max(width, 1), max(height, 1)


def _current_view_export_scale(resolution, base_width=None):
    key = str(resolution or "screen_2x").lower().strip()
    direct = {
        "screen": 1.0,
        "screen_1x": 1.0,
        "screen_2x": 2.0,
        "screen_3x": 3.0,
        "screen_4x": 4.0,
    }
    if key in direct:
        return direct[key]
    if key in CURRENT_VIEW_LEGACY_TARGET_WIDTHS:
        try:
            bw = max(float(base_width or 1600), 1.0)
        except Exception:
            bw = 1600.0
        return max(1.0, float(CURRENT_VIEW_LEGACY_TARGET_WIDTHS[key]) / bw)
    return 2.0


def _current_view_prepare_figure(fig):
    """Copy the current UI figure without changing camera, ranges, traces, or colorbars."""
    return go.Figure(fig)


def _current_view_plotly_png(fig_export, width_px, height_px, scale=1.0):
    try:
        return pio.to_image(fig_export, format="png", width=int(width_px), height=int(height_px), scale=float(scale)), None
    except Exception as exc:
        return None, f"{KALEIDO_EXPORT_HINT} ({type(exc).__name__}: {str(exc)[:240]})"


def _current_view_image_to_download_bytes(png_bytes, fmt, dpi=300):
    fmt_l = str(fmt or "png").lower().strip()
    if fmt_l not in ("tiff", "tif"):
        return png_bytes, None
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:
        return None, f"{PIL_EXPORT_HINT} ({type(exc).__name__}: {exc})"
    try:
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        buf = io.BytesIO()
        dpi_use = int(np.clip(_safe_float(dpi, 300), 72, 1200))
        img.save(buf, format="TIFF", dpi=(dpi_use, dpi_use))
        return buf.getvalue(), None
    except Exception as exc:
        return None, f"TIFF conversion failed: {type(exc).__name__}: {str(exc)[:160]}"


def _plotly_json_copy(value):
    try:
        if hasattr(value, "to_plotly_json"):
            return json.loads(json.dumps(value.to_plotly_json()))
        return json.loads(json.dumps(value))
    except Exception:
        try:
            return dict(value)
        except Exception:
            return value


def _trace_get(trace, key, default=None):
    if isinstance(trace, dict):
        return trace.get(key, default)
    return getattr(trace, key, default)


def _trace_set(trace, key, value):
    if isinstance(trace, dict):
        trace[key] = value
    else:
        setattr(trace, key, value)


def _trace_visible_value(trace):
    return _trace_get(trace, "visible", None)


def _trace_is_currently_visible(trace):
    vis = _trace_visible_value(trace)
    return not (vis is False or str(vis).lower() == "legendonly")


def _nested_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _nested_set(obj, key, value):
    if obj is None:
        return
    if isinstance(obj, dict):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _format_camera_status(camera_data) -> str:
    if not isinstance(camera_data, dict) or not camera_data:
        return "Camera: not captured yet"

    def triplet(name, default=None):
        src = camera_data.get(name)
        if not isinstance(src, dict):
            src = default if isinstance(default, dict) else {}
        vals = []
        for axis in ("x", "y", "z"):
            val = src.get(axis)
            try:
                vals.append(f"{float(val):.3f}")
            except Exception:
                vals.append("n/a")
        return f"{name}=({', '.join(vals)})"

    return " | ".join([
        triplet("eye"),
        triplet("center", {"x": 0.0, "y": 0.0, "z": 0.0}),
        triplet("up", {"x": 0.0, "y": 0.0, "z": 1.0}),
    ])


def _extract_camera_from_figure(graph_fig):
    try:
        layout = graph_fig.layout if hasattr(graph_fig, "layout") else (graph_fig or {}).get("layout", {})
        scene = getattr(layout, "scene", None) if not isinstance(layout, dict) else layout.get("scene", {})
        camera = getattr(scene, "camera", None) if not isinstance(scene, dict) else scene.get("camera")
        if camera:
            return _plotly_json_copy(camera)
    except Exception:
        pass
    return None


def _scene_from_figure(fig):
    try:
        layout = fig.layout if hasattr(fig, "layout") else (fig or {}).get("layout", {})
        return getattr(layout, "scene", None) if not isinstance(layout, dict) else layout.get("scene", {})
    except Exception:
        return {}


def _axis_range_from_scene(scene, axis_name):
    axis = _nested_get(scene, axis_name, None)
    rng = _nested_get(axis, "range", None)
    if rng is None:
        return None
    try:
        vals = list(rng)
        if len(vals) >= 2 and np.isfinite(float(vals[0])) and np.isfinite(float(vals[1])):
            a, b = float(vals[0]), float(vals[1])
            if a != b:
                return [a, b]
    except Exception:
        pass
    return None


def _deep_update_camera(prev_camera, relayout_data):
    cam_new = _plotly_json_copy(prev_camera) if isinstance(prev_camera, dict) else {}
    changed = False
    if not isinstance(relayout_data, dict):
        return cam_new, changed
    if "scene.camera" in relayout_data and isinstance(relayout_data["scene.camera"], dict):
        return _plotly_json_copy(relayout_data["scene.camera"]), True
    for key, value in relayout_data.items():
        if not (isinstance(key, str) and key.startswith("scene.camera.")):
            continue
        parts = key.split(".")[2:]
        if not parts:
            continue
        cur = cam_new
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = value
        changed = True
    return cam_new, changed


def _resolve_camera_after_event(prev_camera, relayout_data, uav_camera, paper_camera, triggered_id):
    """Resolve a one-shot camera preset or a user-driven relayout event."""
    if triggered_id == "btn_uav" and isinstance(uav_camera, dict):
        return _plotly_json_copy(uav_camera), True, "UAV camera"
    if triggered_id == "btn_view_20_120" and isinstance(paper_camera, dict):
        return _plotly_json_copy(paper_camera), True, "VIEW_ELEV=20 VIEW_AZIM=120"
    cam_new, changed = _deep_update_camera(prev_camera, relayout_data)
    if changed:
        return cam_new, False, "Camera updated"
    return no_update, False, "Camera unchanged"


def _classify_trace_for_export(trace) -> str:
    meta = _trace_get(trace, "meta", None)
    if isinstance(meta, dict):
        comp = meta.get("component", meta.get("type"))
        if comp:
            comp_l = str(comp).lower().strip()
            if comp_l in {"sea", "ship", "plume", "ship_glint", "sea_glint", "wake", "probe", "annotation", "other"}:
                return comp_l
    name = str(_trace_get(trace, "name", "") or "").lower()
    if "ship glint" in name:
        return "ship_glint"
    if "sea glint" in name:
        return "sea_glint"
    if "wake" in name or "foam" in name:
        return "wake"
    if "plume" in name or "smoke" in name or "spray" in name or "exhaust" in name:
        return "plume"
    if "sea" in name or "surface" in name:
        return "sea"
    if "probe" in name or "marker" in name or "selected" in name or "picker" in name or "uav" in name or "elem" in name:
        return "probe"
    if "ship" in name or "hull" in name or "stack" in name or "mesh" in name:
        return "ship"
    return "other"


def _capture_first_colorbar_snapshot(fig):
    for trace in getattr(fig, "data", []) or []:
        marker = _trace_get(trace, "marker", None)
        marker_showscale = bool(_nested_get(marker, "showscale", False))
        trace_showscale = bool(_trace_get(trace, "showscale", False))
        if marker_showscale:
            return {
                "level": "marker",
                "colorscale": _plotly_json_copy(_nested_get(marker, "colorscale", None)),
                "cmin": _nested_get(marker, "cmin", None),
                "cmax": _nested_get(marker, "cmax", None),
                "cauto": _nested_get(marker, "cauto", None),
                "colorbar": _plotly_json_copy(_nested_get(marker, "colorbar", None)),
                "coloraxis": _nested_get(marker, "coloraxis", None),
            }
        if trace_showscale:
            return {
                "level": "trace",
                "colorscale": _plotly_json_copy(_trace_get(trace, "colorscale", None)),
                "cmin": _trace_get(trace, "cmin", None),
                "cmax": _trace_get(trace, "cmax", None),
                "cauto": _trace_get(trace, "cauto", None),
                "colorbar": _plotly_json_copy(_trace_get(trace, "colorbar", None)),
                "coloraxis": _trace_get(trace, "coloraxis", None),
            }
    return None


def _visible_trace_has_colorbar(trace):
    if not _trace_is_currently_visible(trace):
        return False
    marker = _trace_get(trace, "marker", None)
    return bool(_trace_get(trace, "showscale", False)) or bool(_nested_get(marker, "showscale", False))


def _trace_supports_export_colorbar(trace):
    if not _trace_is_currently_visible(trace):
        return False
    t = str(_trace_get(trace, "type", "") or "").lower()
    if t in {"mesh3d", "surface", "heatmap", "contour"}:
        return True
    if t in {"scatter3d", "scatter"}:
        marker = _trace_get(trace, "marker", None)
        color = _nested_get(marker, "color", None)
        return color is not None
    return False


def _apply_colorbar_snapshot_to_trace(trace, snapshot):
    if not snapshot:
        return False
    t = str(_trace_get(trace, "type", "") or "").lower()
    target_marker = t in {"scatter", "scatter3d"}
    if target_marker:
        marker = _trace_get(trace, "marker", None)
        if marker is None:
            _trace_set(trace, "marker", {})
            marker = _trace_get(trace, "marker", None)
        _nested_set(marker, "showscale", True)
        for key in ("colorscale", "cmin", "cmax", "cauto", "colorbar", "coloraxis"):
            val = snapshot.get(key)
            if val is not None:
                _nested_set(marker, key, _plotly_json_copy(val))
        return True
    _trace_set(trace, "showscale", True)
    for key in ("colorscale", "cmin", "cmax", "cauto", "colorbar", "coloraxis"):
        val = snapshot.get(key)
        if val is not None:
            _trace_set(trace, key, _plotly_json_copy(val))
    return True


def _preserve_colorbar_for_visible_traces(fig_export, colorbar_snapshot=None):
    if colorbar_snapshot is None:
        colorbar_snapshot = _capture_first_colorbar_snapshot(fig_export)
    if any(_visible_trace_has_colorbar(tr) for tr in getattr(fig_export, "data", []) or []):
        return {"preserved": True, "migrated": False, "reason": "visible colorbar already present"}
    if not colorbar_snapshot:
        return {"preserved": False, "migrated": False, "reason": "no original colorbar"}
    for trace in getattr(fig_export, "data", []) or []:
        if _trace_supports_export_colorbar(trace):
            ok = _apply_colorbar_snapshot_to_trace(trace, colorbar_snapshot)
            return {"preserved": bool(ok), "migrated": bool(ok), "reason": "migrated to visible trace" if ok else "migration failed"}
    return {"preserved": False, "migrated": False, "reason": "colorbar not preserved: no candidate trace"}


def _apply_current_view_export_content(fig_export, content_mode: str):
    mode = str(content_mode or "full").lower().strip()
    diag = {"content_mode": mode, "kept": {}, "hidden": {}, "unknown": 0}
    if mode == "full":
        return diag
    keep_map = {
        "sea_only": {"sea", "wake", "sea_glint"},
        "ship_only": {"ship", "ship_glint"},
        "ship_plume_only": {"ship", "ship_glint", "plume"},
        "no_plume": {"sea", "wake", "ship", "sea_glint", "ship_glint", "other"},
    }
    keep = keep_map.get(mode, keep_map["sea_only"])
    for trace in getattr(fig_export, "data", []) or []:
        cls = _classify_trace_for_export(trace)
        if cls == "other":
            diag["unknown"] += 1
        should_hide = cls not in keep
        if should_hide:
            _trace_set(trace, "visible", False)
            diag["hidden"][cls] = diag["hidden"].get(cls, 0) + 1
        else:
            diag["kept"][cls] = diag["kept"].get(cls, 0) + 1
    return diag


CAMERA_STATUS_TOKENS = ("Camera / View Status", "eye=", "center=", "up=")


def _text_contains_camera_status(value) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        text = " ".join(str(v) for v in value)
    else:
        text = str(value)
    return any(tok in text for tok in CAMERA_STATUS_TOKENS)


def _strip_ui_only_camera_status_from_export(fig_export):
    removed_annotations = 0
    hidden_traces = 0
    try:
        anns = list(fig_export.layout.annotations or [])
        kept = []
        for ann in anns:
            txt = _nested_get(ann, "text", "")
            if _text_contains_camera_status(txt):
                removed_annotations += 1
                continue
            kept.append(ann)
        fig_export.layout.annotations = tuple(kept)
    except Exception:
        pass
    for trace in getattr(fig_export, "data", []) or []:
        if _text_contains_camera_status(_trace_get(trace, "name", "")) or _text_contains_camera_status(_trace_get(trace, "text", "")):
            _trace_set(trace, "visible", False)
            hidden_traces += 1
    return {"removed_annotations": removed_annotations, "hidden_traces": hidden_traces}


def _sea_tau_bar_series(ref_times, mwir_cache=None) -> np.ndarray:
    """
    Band-mean transmittance proxy over a timeline (for glint->sensor mapping).
    Returns ones when MWIR cache/time mapping is unavailable.
    """
    if ref_times is None:
        return np.ones((0,), dtype=float)
    try:
        tt = pd.DatetimeIndex(ref_times)
    except Exception:
        return np.ones((len(ref_times),), dtype=float)
    n = len(tt)
    if n < 1:
        return np.ones((0,), dtype=float)

    mwir = mwir_cache if mwir_cache is not None else _get_active_mwir()
    if mwir is None or not isinstance(mwir, dict) or mwir.get("times") is None:
        return np.ones((n,), dtype=float)
    try:
        mt = pd.DatetimeIndex(mwir["times"])
        if len(mt) < 1:
            return np.ones((n,), dtype=float)
        idx = mt.get_indexer(tt, method="nearest").astype(int)
        idx = np.clip(idx, 0, len(mt) - 1)
        Tgrid = np.asarray(mwir["Tgrid"], dtype=float)
        ItauB = np.asarray(mwir["I_tauB_grid"], dtype=float)
        Bref = float(_sea_band_blackbody_from_temp_c(np.array([20.0]), mwir_cache=mwir)[0])
        if (not np.isfinite(Bref)) or Bref <= 1e-12:
            return np.ones((n,), dtype=float)
        tau_ref = np.array([float(np.interp(20.0, Tgrid, ItauB[i, :])) for i in idx], dtype=float)
        tau_bar = np.clip(tau_ref / max(Bref, 1e-9), 0.0, 1.2)
        return tau_bar
    except Exception:
        return np.ones((n,), dtype=float)


def _sea_glint_sensor_tau_series_for_elem(eidx_sea: int, ref_times) -> np.ndarray:
    if ref_times is None:
        return np.ones((0,), dtype=float)
    tt = pd.DatetimeIndex(ref_times)
    n = len(tt)
    if n < 1:
        return np.ones((0,), dtype=float)
    base_series = _sea_tau_bar_series(tt, mwir_cache=_get_scheme_mwir("base"))
    if _get_active_scheme() == "base":
        return np.asarray(base_series, dtype=float)
    fog_series = _sea_tau_bar_series(tt, mwir_cache=_get_active_mwir())
    out = np.asarray(base_series, dtype=float).copy()
    for i in range(n):
        w = _sea_elem_fog_overlap_weight(i, eidx_sea)
        fog_v = float(fog_series[int(np.clip(i, 0, len(fog_series) - 1))]) if len(fog_series) > 0 else 1.0
        out[i] = (1.0 - w) * out[i] + w * fog_v
    return out

def _met_wind_vec_en(speed_mps, dir_deg, conv="from"):
    """Return wind FLOW vector (to-direction) in EN plane. dir_deg is degrees clockwise from North."""
    if speed_mps is None or dir_deg is None or not np.isfinite(speed_mps) or not np.isfinite(dir_deg):
        return np.array([0.0, 0.0], dtype=float)
    d = float(dir_deg) % 360.0
    bearing_to = d if conv == "to" else (d + 180.0) % 360.0
    th = math.radians(bearing_to)
    # East, North
    return np.array([float(speed_mps) * math.sin(th), float(speed_mps) * math.cos(th)], dtype=float)

def _veh_vel_en(speed_mps, heading_deg):
    if speed_mps is None or heading_deg is None or not np.isfinite(speed_mps) or not np.isfinite(heading_deg):
        return np.array([0.0, 0.0], dtype=float)
    th = math.radians(float(heading_deg) % 360.0)
    return np.array([float(speed_mps) * math.sin(th), float(speed_mps) * math.cos(th)], dtype=float)

def _rel_wind_mesh_units(verts, env_row, scale_factor, conv="from", flips=None):
    """Map EN relative-wind into mesh XY via explicit V4 body axes, PCA fallback."""
    flips = flips or []
    a_long, a_beam = _v4_mesh_axes_xy_fallback(verts)
    if "flip_f" in flips:
        a_long = -a_long
    if "flip_b" in flips:
        a_beam = -a_beam

    # robust getters
    def getv(keys, default=np.nan):
        for ks in keys:
            c = _find_col_like(env_row.to_frame().T, ks)
            if c is not None:
                try:
                    return float(env_row[c])
                except Exception:
                    pass
        return default

    wind_speed = getv([["wind", "speed"]])
    wind_dir   = getv([["wind", "direction"], ["wind", "dir"]])
    rh         = getv([["relative", "humidity"], ["humidity"]], default=np.nan)
    veh_speed  = getv([["vehicle", "speed"], ["ship", "speed"]], default=0.0)
    veh_head   = getv([["vehicle", "heading"], ["heading"]], default=0.0)

    w_en = _met_wind_vec_en(wind_speed, wind_dir, conv=conv)
    v_en = _veh_vel_en(veh_speed, veh_head)
    rel_en = w_en - v_en  # flow vector relative to ship

    # ship-frame components (forward/starboard) in EN
    th = math.radians(float(veh_head) % 360.0)
    f_en = np.array([math.sin(th), math.cos(th)], dtype=float)
    r_en = np.array([math.cos(th), -math.sin(th)], dtype=float)
    rel_f = float(np.dot(rel_en, f_en))
    rel_r = float(np.dot(rel_en, r_en))

    # mesh-frame in meters/s then convert to mesh units/s
    rel_mesh_mps = rel_f * a_long[:2] + rel_r * a_beam[:2]
    rel_mesh_units = np.array([rel_mesh_mps[0] * scale_factor, rel_mesh_mps[1] * scale_factor, 0.0], dtype=float)

    return rel_mesh_units, float(np.linalg.norm(rel_en)), rh, rel_f, rel_r

def _stack_outlet_from_elems(elem_ids, centroids, elems):
    """Return the mean centroid of the given element ID set.
    Robust to list/ndarray inputs and missing elements.
    """
    if elem_ids is None or centroids is None or not elems:
        return None
    try:
        eids = np.asarray(elem_ids).astype(int, copy=False).reshape(-1)
        ctrs = np.asarray(centroids, dtype=float)
        if ctrs.ndim != 2 or ctrs.shape[1] != 3 or ctrs.shape[0] != eids.shape[0]:
            return None
        elems_arr = np.fromiter((int(x) for x in elems), dtype=int)
        if elems_arr.size == 0:
            return None
        mask = np.isin(eids, elems_arr)
        pts = ctrs[mask]
        if pts.size == 0:
            return None
        return np.mean(pts, axis=0)
    except Exception:
        return None

def _plume_params(kind, U_mps):
    spec = _PLUME_SPEC[kind]
    L = _interp_piecewise(U_mps, spec["U"], spec["L"])
    H = _interp_piecewise(U_mps, spec["U"], spec["H"])
    # Base lifetime so that drift length matches L under U
    tmax = L / max(U_mps, 0.2)
    tau_b = float(spec["tau_b"])
    # Choose w_b0 so that rise approaches H by tmax (exponential approach)
    denom = tau_b * (1.0 - math.exp(-tmax / tau_b))
    w_b0 = H / max(denom, 1e-6)
    return tmax, w_b0, tau_b, float(spec["sigma0"]), float(spec["beta"]), L, H

def _rh_length_factor(rh_percent):
    if rh_percent is None or not np.isfinite(rh_percent):
        return 1.0, 1.0
    rh = float(rh_percent)
    # conservative: only modest change within typical marine RH
    f_len = float(np.clip(1.0 + 0.006 * (rh - 70.0), 0.8, 1.25))
    f_op  = float(np.clip(1.0 + 0.01  * (rh - 70.0), 0.7, 1.40))
    return f_len, f_op

def _downwash_factor_short(rel_f, rel_r):
    # Headwind (flow towards aft) increases downwash for short stack:
    # rel_f < 0 means flow is towards -forward direction (i.e., headwind).
    U = math.hypot(rel_f, rel_r)
    if U < 0.5:
        return 1.0
    headness = max(0.0, -rel_f / U)  # 0..1
    # mild reduction, not a CFD substitute
    return float(np.clip(1.0 - 0.35 * headness, 0.60, 1.0))

def build_plume_traces(verts, elem_ids, centroids, t_idx, times, env_times, env_df, toggles, wind_conv, flips, cmap="IronRed", color_mode="temp", T0_short=380.0, T0_tall=480.0, tauT=25.0, T0_mode="fixed", T0_off_short=150.0, T0_off_tall=200.0, spread_short_deg=8.0, spread_tall_deg=6.0, rmax_short_m=18.0, rmax_tall_m=25.0, extent=1.8, temp_ds=None, k0=1.0, age_scale=1.0, density=1.0, axial_jitter=0.70, render_modes=None, shell_style="soft", shell_theta=42, shell_noise=0.06, ship_var="temp", mwir=None, kappa_short=0.35, kappa_tall=0.18, view_alpha_deg=20.0, tau_scale=1.0, plume_cmin=None, plume_cmax=None, probes_on=False, mwir_base=None, mwir_fog=None, fog_strategy=None):
    if env_df is None or env_times is None:
        return []
    if "plume" not in (toggles or []):
        return []

    max_coord = np.max(np.abs(verts))
    is_mm = max_coord > 5000.0
    scale_factor = 1000.0 if is_mm else 1.0

    # outlets
    out_short = _stack_outlet_from_elems(elem_ids, centroids, SHORT_STACK_ELEMS)
    out_tall  = _stack_outlet_from_elems(elem_ids, centroids, TALL_STACK_ELEMS)
    try:
        for st in (getattr(G_DATA, "v4_stack_geometry", {}) or {}).get("stack_outlets", []):
            sid = str(st.get("stack_id", "")).lower()
            center = np.asarray(st.get("center_mesh_mm", []), dtype=float)
            if center.size == 3:
                if "short" in sid:
                    out_short = center
                elif "tall" in sid:
                    out_tall = center
    except Exception:
        pass

    # time index safety
    t_idx = int(max(0, t_idx))
    if times is not None and len(times) > 0:
        t_idx = min(t_idx, len(times) - 1)
        t_now = times[t_idx]
        env_i = int(env_times.get_indexer([t_now], method="nearest")[0])
    else:
        env_i = min(t_idx, len(env_df) - 1)
        if env_times is not None and len(env_times) > 0:
            t_now = env_times[min(env_i, len(env_times) - 1)]
        else:
            t_now = pd.Timestamp.now()

    env_row = env_df.iloc[env_i]

    # Air temperature for plume thermal decay / colour mapping.
    # Env export is usually in Kelvin; ship temperature CSVs are typically in deg C.
    try:
        _tmp = env_row.to_frame().T
        cT = _find_col_like(_tmp, ["air", "temperature"])
        if cT is None:
            cT = _find_col_like(_tmp, ["ambient", "temperature"])
        if cT is None:
            cT = _find_col_like(_tmp, ["temp", "air"])
        T_air_raw = float(env_row[cT]) if cT is not None else 293.15
        if not np.isfinite(T_air_raw):
            T_air_raw = 293.15
    except Exception:
        T_air_raw = 293.15

    # Convert to deg C for consistency with ship temperature datasets and manual ranges.
    T_air_C = float(T_air_raw - 273.15) if T_air_raw > 150.0 else float(T_air_raw)

    # Colour mapping range: follow ship range if provided; otherwise fall back to plume's own.
    use_cmin = float(plume_cmin) if (plume_cmin is not None and np.isfinite(plume_cmin)) else None
    use_cmax = float(plume_cmax) if (plume_cmax is not None and np.isfinite(plume_cmax)) else None
    if use_cmin is not None and use_cmax is not None and use_cmax <= use_cmin:
        use_cmin, use_cmax = None, None

    rel_units, U_mps, rh, rel_f, rel_r = _rel_wind_mesh_units(verts, env_row, scale_factor, conv=wind_conv, flips=flips)
    f_len, f_op = _rh_length_factor(rh)

    traces = []

    def _build_tube_mesh(center, n1s, n2s, radii, n_theta=18, noise=0.06, seed=0):
        """Create a lightweight 'smoke shell' as a triangulated tube around a centreline.
        center: (M,3), n1s/n2s: (M,3) local cross-section bases, radii: (M,) in mesh units.
        """
        M = int(center.shape[0])
        n_theta = int(np.clip(n_theta, 8, 64))
        theta = np.linspace(0.0, 2.0*np.pi, n_theta, endpoint=False)
        ct = np.cos(theta); st = np.sin(theta)
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

        # precompute a mild, repeatable angular ripple (looks less like a perfect cylinder)
        ph1 = float(rng.random()*2*np.pi)
        ph2 = float(rng.random()*2*np.pi)
        w1, w2 = 2.0, 3.0

        V = np.empty((M, n_theta, 3), dtype=float)
        for j in range(M):
            r = float(max(radii[j], 1e-6))
            # anisotropic + weak ripple; bounded so it doesn't explode
            ripple = 1.0 + float(np.clip(noise, 0.0, 0.25)) * (0.65*np.sin(w1*theta + ph1 + 0.35*j) + 0.35*np.cos(w2*theta + ph2 - 0.22*j))
            rj = r * ripple
            V[j] = center[j][None, :] + (rj*ct)[:, None]*n1s[j][None, :] + (rj*st)[:, None]*n2s[j][None, :]

        # flatten vertices
        X = V[..., 0].reshape(-1)
        Y = V[..., 1].reshape(-1)
        Z = V[..., 2].reshape(-1)

        I, J, K = [], [], []
        for j in range(M-1):
            base0 = j*n_theta
            base1 = (j+1)*n_theta
            for k in range(n_theta):
                k2 = (k+1) % n_theta
                a = base0 + k
                b = base0 + k2
                c = base1 + k
                d = base1 + k2
                # two triangles per quad
                I.extend([a, b])
                J.extend([b, d])
                K.extend([c, c])
        return X, Y, Z, np.array(I, dtype=int), np.array(J, dtype=int), np.array(K, dtype=int)

    def _trace_for(kind, outlet, name):
        if outlet is None:
            return []

        tmax, w_b0, tau_b, sigma0, beta, L, H = _plume_params(kind, U_mps)
        if str(kind).lower().startswith("short"):
            kappa_base = float((getattr(G_DATA, "v4_plume_kappa", {}) or {}).get("kappa_m_inv_short_stack", kappa_short))
        else:
            kappa_base = float((getattr(G_DATA, "v4_plume_kappa", {}) or {}).get("kappa_m_inv_tall_stack", kappa_tall))
        # RH effect: visibility persists longer, slightly denser
        tmax_eff = float(tmax * f_len * float(age_scale))
        # Short stack downwash under headwind
        if kind == "short":
            w_b0 *= _downwash_factor_short(rel_f, rel_r)

        # Convert velocities (m/s -> mesh_units/s)
        w_units = float(w_b0 * scale_factor)

        # Build history using past indices (1 idx ~ 1 s in viewer)
        n = int(np.clip(tmax_eff, 10, 120))
        drift = np.zeros((n + 1, 3), dtype=float)
        # use constant rel_units if we cannot access history robustly
        if times is None or len(times) < 2:
            for a in range(1, n + 1):
                drift[a] = drift[a - 1] + rel_units
        else:
            # approximate: use past t-k indices, env nearest to that timestamp
            for a in range(1, n + 1):
                k = max(t_idx - a, 0)
                t_k = times[k]
                env_k = int(env_times.get_indexer([t_k], method="nearest")[0])
                row_k = env_df.iloc[env_k]
                rel_k, _, _, _, _ = _rel_wind_mesh_units(verts, row_k, scale_factor, conv=wind_conv, flips=flips)
                drift[a] = drift[a - 1] + rel_k

        ages = np.arange(0, n + 1, dtype=float)
        rise = w_units * tau_b * (1.0 - np.exp(-ages / tau_b))
        pos = outlet[None, :] + drift
        pos[:, 2] += rise

        # Width model: use half-angle spread (deg) + radius cap (m)
        ext = float(extent) if extent is not None else 1.8
        ext = float(np.clip(ext, 0.8, 3.0))
        phi_deg = float(spread_short_deg) if kind == "short" else float(spread_tall_deg)
        phi_deg = float(np.clip(phi_deg, 0.5, 25.0))
        rmax_m = float(rmax_short_m) if kind == "short" else float(rmax_tall_m)
        rmax_m = float(np.clip(rmax_m, 1.0, 500.0))
        s_m = np.linalg.norm(drift, axis=1) / max(scale_factor, 1e-9)
        r_m = sigma0 + s_m * math.tan(math.radians(phi_deg))
        r_m = np.clip(r_m, sigma0, rmax_m)
        sigma = (r_m / ext) * scale_factor

        base_alpha = float(np.clip(0.35 * k0 * f_op, 0.03, 0.65))
        alpha_c = base_alpha * np.exp(-ages / max(0.35 * tmax_eff, 1e-6)) * np.clip((sigma[0] / np.maximum(sigma, 1e-6)) ** 2.2, 0.05, 1.0)

        cm = str(color_mode).lower().strip() if color_mode is not None else "auto"
        shipv = str(ship_var).lower().strip() if ship_var is not None else "temp"
        # "auto": follow ship variable
        if cm in ("auto", "follow"):
            if shipv in ("temp", "temperature", "t"):
                cm = "temp"
            elif shipv in ("leave", "leave_radiance", "lleave"):
                cm = "mwir_leave"
            elif shipv in ("sensor", "sensor_radiance", "lsens"):
                cm = "mwir_sensor"
            else:
                cm = "smoke"

        T_center = None
        need_thermal = probes_on or cm.startswith("temp") or cm.startswith("mwir")
        if need_thermal:
            manual_T0 = float(T0_short) if kind == "short" else float(T0_tall)
            if str(T0_mode).lower().startswith("wall"):
                base_fallback_c, base_fallback_label = _plume_exhaust_exit_temp_fallback_c(kind, t_now, manual_T0)
                off = float(T0_off_short) if kind == "short" else float(T0_off_tall)
                fallback_c = float(base_fallback_c) + float(off)
                fallback_label = f"{base_fallback_label}_plus_offset_fallback"
            else:
                fallback_c = manual_T0
                fallback_label = "manual_T0_fallback"
            # Loaded Temp.csv stack-top elements are Celsius.
            # T0_* controls and exhaust exit_temp_K are fallback/diagnostic only.
            T0, source_diag = _get_stack_top_temperature_now(
                temp_ds, int(t_idx), elem_ids, kind,
                fallback_c=fallback_c,
                fallback_label=fallback_label,
            )
            try:
                G_DATA.plume_temp_source_last_diag[str(kind).lower()] = source_diag
            except Exception:
                pass
            tauT_eff = max(float(tauT), 1.0)
            entr = np.clip((sigma[0] / np.maximum(sigma, 1e-6)) ** 0.35, 0.2, 1.0)
            T_center = T_air_C + (T0 - T_air_C) * np.exp(-ages / tauT_eff) * entr

        # Hybrid rendering: multi-scale particles + optional shell
        rset = set([str(v).lower() for v in (render_modes or ["multiscale", "shell"])])
        use_multiscale = ("multiscale" in rset) or ("multi" in rset)
        use_shell = ("shell" in rset) or ("tube" in rset)

        rng = np.random.default_rng(seed=(int(t_idx) + (0 if kind == "short" else 10000)))
        idxs = np.arange(0, n + 1, dtype=int)
        n_samp_base = 24 if kind == "short" else 28
        dens = float(density) if (density is not None and float(density) > 0) else 1.0
        n_samp = int(np.clip(round(n_samp_base * dens), 6, 220))

        P_list, T_list, A_list, S_list = [], [], [], []
        station_idx_list = []
        n1_list, n2_list = [], []

        base_size = max(0.9, 2.2 / (dens ** 0.25))
        s_core = base_size
        s_rim = base_size

        for j in idxs:
            c = pos[j]
            sig = float(max(sigma[j], 1e-6))

            if j == 0 and n >= 1:
                tang = pos[1] - pos[0]
            elif j > 0:
                tang = pos[j] - pos[j - 1]
            else:
                tang = np.array([1.0, 0.0, 0.0], dtype=float)

            tn = float(np.linalg.norm(tang))
            if tn < 1e-9:
                tang = np.array([1.0, 0.0, 0.0], dtype=float)
                tn = 1.0
            t_hat = tang / tn

            ref = np.array([0.0, 0.0, 1.0], dtype=float)
            n1 = np.cross(t_hat, ref)
            n1n = float(np.linalg.norm(n1))
            if n1n < 1e-6:
                ref = np.array([1.0, 0.0, 0.0], dtype=float)
                n1 = np.cross(t_hat, ref)
                n1n = float(np.linalg.norm(n1))
            n1 = n1 / max(n1n, 1e-6)
            n2 = np.cross(t_hat, n1)
            n2 = n2 / max(float(np.linalg.norm(n2)), 1e-6)

            n1_list.append(n1)
            n2_list.append(n2)

            if use_multiscale:
                n_core = int(max(3, round(0.72 * n_samp)))
                n_rim = int(max(2, n_samp - n_core))

                rr_c = (0.65 * ext) * sig * np.sqrt(rng.random(n_core))
                ang_c = 2.0 * np.pi * rng.random(n_core)
                offs_c = (rr_c * np.cos(ang_c))[:, None] * n1[None, :] + (rr_c * np.sin(ang_c))[:, None] * n2[None, :]
                pts_c = c[None, :] + offs_c
                g_c = np.exp(- (rr_c / (sig + 1e-6)) ** 2)

                rr_r = (ext * sig) * (0.65 + 0.35 * np.sqrt(rng.random(n_rim)))
                ang_r = 2.0 * np.pi * rng.random(n_rim)
                offs_r = (rr_r * np.cos(ang_r))[:, None] * n1[None, :] + (rr_r * np.sin(ang_r))[:, None] * n2[None, :]
                pts_r = c[None, :] + offs_r
                g_r = np.exp(- (rr_r / (sig + 1e-6)) ** 2)

                pts = np.vstack([pts_c, pts_r])
                g = np.concatenate([g_c, g_r])
                sizes = np.concatenate([np.full(n_core, s_core), np.full(n_rim, s_rim)])
                Apts = np.concatenate([
                    (float(alpha_c[j]) * g_c) / math.sqrt(dens),
                    (0.55 * float(alpha_c[j]) * g_r) / math.sqrt(dens)
                ])
            else:
                rr = ext * sig * np.sqrt(rng.random(n_samp))
                ang = 2.0 * np.pi * rng.random(n_samp)
                offs = (rr * np.cos(ang))[:, None] * n1[None, :] + (rr * np.sin(ang))[:, None] * n2[None, :]
                pts = c[None, :] + offs
                g = np.exp(- (rr / (sig + 1e-6)) ** 2)
                Apts = (float(alpha_c[j]) * g) / math.sqrt(dens)
                sizes = np.full(n_samp, base_size, dtype=float)

            aj = float(axial_jitter) if axial_jitter is not None else 0.0
            if aj > 1e-6:
                if j == 0 and n >= 1:
                    ds_local = float(np.linalg.norm(pos[1] - pos[0]))
                elif j > 0:
                    ds_local = float(np.linalg.norm(pos[j] - pos[j - 1]))
                else:
                    ds_local = 0.0
                if ds_local > 1e-9:
                    npts = int(pts.shape[0])
                    jitter = (rng.random(npts) - 0.5) * ds_local * float(np.clip(aj, 0.0, 1.5))
                    pts = pts + jitter[:, None] * t_hat[None, :]

            if T_center is not None:
                excess = float(T_center[j] - T_air_C)
                Tpts = T_air_C + excess * g
                T_list.append(Tpts)

            P_list.append(pts)
            A_list.append(Apts)
            S_list.append(sizes)
            station_idx_list.append(np.full((pts.shape[0],), j, dtype=int))

        if not P_list:
            return []

        P = np.vstack(P_list)
        A = np.clip(np.concatenate(A_list), 0.0, 0.95)
        S = np.concatenate(S_list)
        station_idx = np.concatenate(station_idx_list) if len(station_idx_list) else np.zeros((P.shape[0],), dtype=int)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        T = np.concatenate(T_list) if len(T_list) else None

        mwir_base_use = mwir_base if mwir_base is not None else mwir
        mwir_fog_use = mwir_fog if mwir_fog is not None else mwir_base_use
        fog_strategy_use = _normalize_fog_strategy(fog_strategy if fog_strategy is not None else getattr(G_DATA, "fog_strategy", "none"))

        # Colour mapping scalar (follow ship range when available)
        mwir_ok = (mwir_base_use is not None and isinstance(mwir_base_use, dict) and mwir_base_use.get("times") is not None)

        # If the user forces MWIR colouring while the ship is coloured by temperature, do not reuse the ship range.
        use_cmin2, use_cmax2 = use_cmin, use_cmax
        if cm.startswith("mwir") and shipv in ("temp", "temperature", "t"):
            use_cmin2, use_cmax2 = None, None

        Lleave = None
        Lsens = None
        eps_mwir = None
        Lleave_center = None
        Lsens_center = None
        eps_center = None

        need_mwir_values = (cm.startswith("mwir") or probes_on)
        if need_mwir_values:
            if (T_center is not None) and mwir_ok:
                t64 = np.datetime64(pd.Timestamp(t_now).to_datetime64())
                m_times = mwir_base_use["times"].values.astype("datetime64[ns]")
                ti = int(np.argmin(np.abs(m_times - t64)))
                ti_fog = ti
                if mwir_fog_use is not None and mwir_fog_use.get("times") is not None:
                    m_times_fog = mwir_fog_use["times"].values.astype("datetime64[ns]")
                    ti_fog = int(np.argmin(np.abs(m_times_fog - t64)))

                ca = math.cos(math.radians(float(view_alpha_deg)))
                los = 1.0 / max(ca, 0.2)

                sigma_m_center = sigma / max(float(scale_factor), 1e-9)
                L_eff_center = 2.0 * float(extent) * sigma_m_center * los

                # V4: visual alpha is display-only; physical optical depth uses
                # a reduced-order exhaust concentration proxy, not particle alpha.
                concentration_center = np.exp(-ages / max(0.65 * tmax_eff, 1e-6)) * np.clip((sigma[0] / np.maximum(sigma, 1e-6)) ** 2.0, 0.02, 1.0)
                tau_eff_center = float(tau_scale) * float(kappa_base) * L_eff_center * concentration_center
                eps_center = 1.0 - np.exp(-np.clip(tau_eff_center, 0.0, 80.0))

                Tmin = mwir_base_use["Tmin"]
                Tstep = mwir_base_use["Tstep"]
                idxT = np.rint((T_center - Tmin) / max(Tstep, 1e-9)).astype(np.int32)
                idxT = np.clip(idxT, 0, len(mwir_base_use["Tgrid"]) - 1)

                Bband = mwir_base_use["B_band_grid"][idxT]
                tauB_base = mwir_base_use["I_tauB_grid"][ti, idxT]
                tauB_fog = tauB_base
                if fog_strategy_use != "none" and mwir_fog_use is not None and mwir_fog_use.get("I_tauB_grid") is not None:
                    idxT_fog = np.rint((T_center - mwir_fog_use["Tmin"]) / max(mwir_fog_use["Tstep"], 1e-9)).astype(np.int32)
                    idxT_fog = np.clip(idxT_fog, 0, len(mwir_fog_use["Tgrid"]) - 1)
                    tauB_fog = mwir_fog_use["I_tauB_grid"][ti_fog, idxT_fog]

                idx_air = int(np.clip(round((T_air_C - Tmin) / max(Tstep, 1e-9)), 0, len(mwir_base_use["Tgrid"]) - 1))
                B_air = float(mwir_base_use["B_band_grid"][idx_air])
                tauB_air_base = float(mwir_base_use["I_tauB_grid"][ti, idx_air])
                tauB_air_fog = tauB_air_base
                if fog_strategy_use != "none" and mwir_fog_use is not None and mwir_fog_use.get("I_tauB_grid") is not None:
                    idx_air_fog = int(np.clip(round((T_air_C - mwir_fog_use["Tmin"]) / max(mwir_fog_use["Tstep"], 1e-9)), 0, len(mwir_fog_use["Tgrid"]) - 1))
                    tauB_air_fog = float(mwir_fog_use["I_tauB_grid"][ti_fog, idx_air_fog])
                fog_overlap = _plume_fog_overlap_weight(kind, pd.Timestamp(t_now), ages, sigma_m_center) if fog_strategy_use != "none" else np.zeros_like(ages, dtype=float)
                tauB_use = (1.0 - fog_overlap) * tauB_base + fog_overlap * tauB_fog
                tauB_air_use = (1.0 - fog_overlap) * tauB_air_base + fog_overlap * tauB_air_fog
                source_damp = np.ones_like(fog_overlap, dtype=float)
                if fog_strategy_use != "none":
                    damp_max = float(_get_wet_brdf_scheme_params().get("plume_damp_max", 0.06))
                    source_damp = 1.0 - damp_max * fog_overlap * np.clip(np.exp(-ages / 10.0), 0.0, 1.0)
                # V4 plume is an overlay contrast from an effective participating medium.
                # Do not add path radiance/Ldown again; raw ship/sea backgrounds already contain them.
                Lleave_center = source_damp * eps_center * np.maximum(Bband - B_air, 0.0)
                Lsens_center = source_damp * eps_center * np.maximum(tauB_use - tauB_air_use, 0.0)

                sidx = np.clip(station_idx, 0, len(sigma) - 1)
                eps_mwir = eps_center[sidx]
                Lleave = Lleave_center[sidx]
                Lsens = Lsens_center[sidx]
                try:
                    diag_slot = G_DATA.plume_temp_source_last_diag.setdefault(str(kind).lower(), {})
                    diag_slot["fog_overlap_root"] = float(fog_overlap[0]) if fog_overlap.size else 0.0
                    diag_slot["fog_overlap_tail"] = float(fog_overlap[-1]) if fog_overlap.size else 0.0
                    diag_slot["fog_strategy"] = fog_strategy_use
                except Exception:
                    pass
            else:
                if cm.startswith("mwir"):
                    cm = "smoke"

        # Choose scalar for colouring
        if cm == "temp" and T is not None:
            V = T.astype(np.float64)
        elif cm == "mwir_leave" and Lleave is not None:
            V = Lleave.astype(np.float64)
        elif cm == "mwir_sensor" and Lsens is not None:
            V = Lsens.astype(np.float64)
        else:
            V = None

        # Determine range
        if V is None:
            cmin_map, cmax_map = 0.0, 1.0
        else:
            if (use_cmin2 is not None) and (use_cmax2 is not None) and np.isfinite(use_cmin2) and np.isfinite(use_cmax2) and float(use_cmax2) > float(use_cmin2):
                cmin_map, cmax_map = float(use_cmin2), float(use_cmax2)
            else:
                vmin = float(np.nanmin(V))
                vmax = float(np.nanmax(V))
                if not np.isfinite(vmin):
                    vmin = 0.0
                if not np.isfinite(vmax) or vmax <= vmin:
                    vmax = vmin + 1.0
                cmin_map, cmax_map = vmin, vmax

        denom = max(cmax_map - cmin_map, 1e-9)

        # Particle colours
        if cm == "smoke" or V is None:
            colors = [f"rgba(170,170,170,{float(a):.4f})" for a in A]
        else:
            u = np.clip((V - cmin_map) / denom, 0.0, 1.0)
            scale = IR_COLOR_SCALES.get(cmap, IR_COLOR_SCALES.get("IronRed"))
            colors = [
                f"rgba({r},{g},{b},{float(a):.4f})"
                for ui, a in zip(u, A)
                for r, g, b in [_sample_colorscale(scale, float(ui))]
            ]

        out_traces = []

        if use_shell and len(n1_list) and len(n2_list):
            style = str(shell_style).lower().strip() if shell_style is not None else "soft"
            if style.startswith("d"):
                shell_factors = [1.12, 1.42, 1.75]
                shell_alphas = [0.070, 0.040, 0.024]
            elif style.startswith("m"):
                shell_factors = [1.08, 1.32, 1.60]
                shell_alphas = [0.058, 0.032, 0.020]
            else:
                shell_factors = [1.05, 1.25, 1.45]
                shell_alphas = [0.048, 0.026, 0.016]

            r_base = (r_m * scale_factor)
            fog_lighting = dict(ambient=0.95, diffuse=0.08, specular=0.0, roughness=1.0, fresnel=0.0)

            C = pos.shape[0]
            n1s = np.vstack(n1_list)[:C]
            n2s = np.vstack(n2_list)[:C]

            for si, (sf, sa) in enumerate(zip(shell_factors, shell_alphas)):
                r_shell = np.clip(r_base * float(sf), 0.0, (max(rmax_m, 1.0) * scale_factor * 2.0))
                X, Y, Z, II, JJ, KK = _build_tube_mesh(
                    pos, n1s, n2s, r_shell,
                    n_theta=int(shell_theta),
                    noise=float(shell_noise),
                    seed=(int(t_idx) + (0 if kind == "short" else 10000) + 971 * si)
                )
                out_traces.append(go.Mesh3d(
                    x=X, y=Y, z=Z, i=II, j=JJ, k=KK,
                    color="rgb(170,170,170)",
                    opacity=float(sa),
                    flatshading=False,
                    lighting=fog_lighting,
                    showscale=False,
                    hoverinfo="skip",
                    showlegend=False,
                    meta={"component": "plume"},
                ))

        T_cd = T.astype(np.float64) if T is not None else np.full((x.size,), np.nan)
        Lleave_cd = Lleave.astype(np.float64) if Lleave is not None else np.full((x.size,), np.nan)
        Lsens_cd = Lsens.astype(np.float64) if Lsens is not None else np.full((x.size,), np.nan)
        eps_cd = eps_mwir.astype(np.float64) if eps_mwir is not None else np.full((x.size,), np.nan)
        custom = np.column_stack([T_cd, Lleave_cd, Lsens_cd, eps_cd])

        plume_scatter_kwargs = dict(
            x=x, y=y, z=z, mode="markers",
            name=f"{name} plume",
            marker=dict(size=S, color=colors, line=dict(width=0)),
            customdata=custom,
            showlegend=False,
            meta={"component": "plume"},
        )
        if probes_on:
            plume_scatter_kwargs["hovertemplate"] = (
                "<b>%{name}</b><br>"
                "T=%{customdata[0]:.1f} C<br>"
                "L_leave(3-5um)=%{customdata[1]:.3f}<br>"
                "L_sensor(3-5um)=%{customdata[2]:.3f}<br>"
                "eps_eff=%{customdata[3]:.2f}<extra></extra>"
            )
        else:
            plume_scatter_kwargs["hoverinfo"] = "skip"
        out_traces.append(go.Scatter3d(**plume_scatter_kwargs))

        if probes_on:
            p_idx = np.linspace(0, n, num=min(24, n + 1), dtype=int)
            T_probe = T_center[p_idx] if T_center is not None else np.full((len(p_idx),), np.nan)
            Lleave_probe = Lleave_center[p_idx] if Lleave_center is not None else np.full((len(p_idx),), np.nan)
            Lsens_probe = Lsens_center[p_idx] if Lsens_center is not None else np.full((len(p_idx),), np.nan)
            eps_probe = eps_center[p_idx] if eps_center is not None else np.full((len(p_idx),), np.nan)
            cp = np.column_stack([T_probe, Lleave_probe, Lsens_probe, eps_probe])

            probe_trace = go.Scatter3d(
                x=pos[p_idx, 0], y=pos[p_idx, 1], z=pos[p_idx, 2], mode="markers",
                marker=dict(
                    size=6.5,
                    color="rgba(255, 196, 64, 0.88)",
                    line=dict(color="rgba(30,30,30,0.95)", width=1)
                ),
                name=f"{name} probes",
                meta={"component": "probe"},
                customdata=cp,
                hovertemplate="<b>%{name}</b><br>"
                              "T=%{customdata[0]:.1f} C<br>"
                              "L_leave(3-5um)=%{customdata[1]:.3f}<br>"
                              "L_sensor(3-5um)=%{customdata[2]:.3f}<br>"
                              "eps_eff=%{customdata[3]:.2f}<extra></extra>",
                showlegend=False
            )
            out_traces.append(probe_trace)

        return out_traces




    tr1 = _trace_for("short", out_short, "Short stack plume")
    tr2 = _trace_for("tall", out_tall, "Tall stack plume")
    for tr_list in (tr1, tr2):
        if not tr_list:
            continue
        for tr in tr_list:
            if tr is not None:
                traces.append(tr)
    return traces


def make_fixed_observer_camera(verts, h_m, zenith_deg, quadrant):
    uav_pos, target_pos, _, _, _, _, _ = get_uav_geometry_robust(verts, h_m, zenith_deg, quadrant)
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) or 1.0
    center = (verts.max(axis=0) + verts.min(axis=0)) / 2.0
    rel_pos = uav_pos - center
    return dict(up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0), eye=dict(x=rel_pos[0]/diag, y=rel_pos[1]/diag, z=rel_pos[2]/diag))


VIEW_ELEV = 20.0
VIEW_AZIM = 120.0


def make_elev_azim_camera(elev_deg=VIEW_ELEV, azim_deg=VIEW_AZIM, radius=1.8):
    elev = math.radians(float(elev_deg))
    azim = math.radians(float(azim_deg))
    r = max(float(radius), 1e-6)
    eye = dict(
        x=float(r * math.cos(elev) * math.cos(azim)),
        y=float(r * math.cos(elev) * math.sin(azim)),
        z=float(r * math.sin(elev)),
    )
    return dict(up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0), eye=eye)


def _mix_color_hex(c0: str, c1: str, t: float) -> str:
    t = float(np.clip(t, 0.0, 1.0))

    def _h2rgb(h):
        hs = str(h or "").strip().lstrip("#")
        if len(hs) != 6:
            return (255, 255, 255)
        try:
            return (int(hs[0:2], 16), int(hs[2:4], 16), int(hs[4:6], 16))
        except Exception:
            return (255, 255, 255)

    r0, g0, b0 = _h2rgb(c0)
    r1, g1, b1 = _h2rgb(c1)
    r = int(round(r0 + (r1 - r0) * t))
    g = int(round(g0 + (g1 - g0) * t))
    b = int(round(b0 + (b1 - b0) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _norm_vec(v, fallback=(0.0, 0.0, 1.0)):
    arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.size < 3:
        return np.asarray(fallback, dtype=float)
    arr = arr[:3]
    n = float(np.linalg.norm(arr))
    if (not np.isfinite(n)) or n < 1e-12:
        return np.asarray(fallback, dtype=float)
    return arr / n


def build_scene_visual_profile(verts, t_idx, uh, uz, uq, cam=None, dark_mode=False, light_profile="balanced"):
    vv = np.asarray(verts, dtype=float)
    vmin = np.nanmin(vv, axis=0)
    vmax = np.nanmax(vv, axis=0)
    center = 0.5 * (vmin + vmax)
    diag = float(np.linalg.norm(vmax - vmin))
    if (not np.isfinite(diag)) or diag < 1e-9:
        diag = 1.0

    view_dir = np.array([0.38, -0.26, 0.89], dtype=float)
    if isinstance(cam, dict):
        eye = cam.get("eye", {})
        if isinstance(eye, dict):
            ex = _safe_float(eye.get("x", np.nan), np.nan)
            ey = _safe_float(eye.get("y", np.nan), np.nan)
            ez = _safe_float(eye.get("z", np.nan), np.nan)
            if np.isfinite(ex) and np.isfinite(ey) and np.isfinite(ez):
                view_dir = _norm_vec(np.array([ex, ey, ez], dtype=float), fallback=view_dir)

    sun_up = np.array([0.30, -0.18, 0.94], dtype=float)
    beam_norm = 0.35
    daylight = 0.72
    has_env_light = False
    try:
        if G_DATA.env_df is not None and G_DATA.env_times is not None and len(G_DATA.env_times) > 0:
            ref_times = G_DATA.sea_temp_times if (G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0) else (
                _get_active_times() if (_get_active_times() is not None and len(_get_active_times()) > 0) else G_DATA.env_times
            )
            env_map = _build_time_index_map(G_DATA.env_times, ref_times)
            if env_map.size > 0:
                ti = int(np.clip(int(t_idx), 0, env_map.size - 1))
                env_i = int(env_map[ti])
                env_row = G_DATA.env_df.iloc[env_i]
                sun_e, gbeam, _ = _sun_vector_beam_from_env(env_row, vv)
                sun_up = _norm_vec(sun_e, fallback=sun_up)
                beam_norm = float(np.clip(gbeam / 950.0, 0.0, 1.0))
                daylight = float(np.clip(0.20 + 0.80 * max(0.0, sun_up[2]), 0.18, 1.0))
                has_env_light = True
    except Exception:
        pass

    p = str(light_profile or "balanced").strip().lower()
    if p not in ("balanced", "studio", "cinematic"):
        p = "balanced"

    # Keep a minimum visible illumination even when environment data says "night".
    if p == "studio":
        daylight_vis = float(np.clip(max(daylight, 0.72), 0.0, 1.0))
        beam_vis = float(np.clip(max(beam_norm, 0.32), 0.0, 1.0))
        view_mix = 0.40
    elif p == "cinematic":
        daylight_vis = float(np.clip(max(daylight, 0.48), 0.0, 1.0))
        beam_vis = float(np.clip(max(beam_norm, 0.18), 0.0, 1.0))
        view_mix = 0.31
    else:
        daylight_vis = float(np.clip(max(daylight, 0.60), 0.0, 1.0))
        beam_vis = float(np.clip(max(beam_norm, 0.24), 0.0, 1.0))
        view_mix = 0.36

    light_vec = _norm_vec(sun_up * (0.66 + 0.40 * beam_vis) + view_dir * view_mix, fallback=(0.35, -0.22, 0.91))
    light_dist = diag * (2.2 + 1.0 * beam_vis)
    lp = center + light_vec * light_dist
    # Plotly Mesh3d lightposition components must stay within [-100000, 100000].
    lp_lim = 99900.0
    lp = np.clip(lp, -lp_lim, lp_lim)
    if not np.isfinite(lp).all():
        lp = np.array([0.0, 0.0, min(lp_lim, max(250.0, 0.8 * diag))], dtype=float)
    lightposition = dict(x=float(lp[0]), y=float(lp[1]), z=float(lp[2]))

    if dark_mode:
        scene_bg = "#0f1621"
        paper_bg = "#0a1119"
        font_color = "#dce7f5"
        axis_text_color = "#ccdae9"
        grid_color = "rgba(182,200,220,0.20)"
        annotation_bg = "rgba(18,30,46,0.74)"
    else:
        scene_bg = _mix_color_hex("#96aec7", "#dbeaf8", daylight_vis)
        paper_bg = _mix_color_hex("#d2deec", "#f6faff", daylight_vis)
        font_color = "#18293d"
        axis_text_color = "#2f4d6b"
        grid_color = "rgba(70,102,136,0.22)"
        annotation_bg = "rgba(247,252,255,0.88)"

    if p == "studio":
        ship_lighting = dict(
            ambient=float(np.clip(0.70 + 0.08 * (1.0 - daylight_vis), 0.64, 0.82)),
            diffuse=float(np.clip(0.56 + 0.12 * beam_vis, 0.52, 0.74)),
            specular=float(np.clip(0.14 + 0.18 * beam_vis, 0.12, 0.34)),
            roughness=float(np.clip(0.54 - 0.10 * beam_vis, 0.36, 0.60)),
            fresnel=float(np.clip(0.07 + 0.08 * beam_vis, 0.06, 0.18)),
        )
        sea_lighting = dict(
            ambient=float(np.clip(0.46 + 0.08 * (1.0 - daylight_vis), 0.42, 0.56)),
            diffuse=float(np.clip(0.44 + 0.12 * beam_vis, 0.40, 0.62)),
            specular=float(np.clip(0.54 + 0.22 * beam_vis, 0.52, 0.84)),
            roughness=float(np.clip(0.30 - 0.10 * beam_vis, 0.14, 0.34)),
            fresnel=float(np.clip(0.24 + 0.14 * beam_vis, 0.22, 0.42)),
        )
    elif p == "cinematic":
        ship_lighting = dict(
            ambient=float(np.clip(0.52 + 0.08 * (1.0 - daylight_vis), 0.46, 0.64)),
            diffuse=float(np.clip(0.52 + 0.16 * beam_vis, 0.48, 0.74)),
            specular=float(np.clip(0.10 + 0.20 * beam_vis, 0.08, 0.34)),
            roughness=float(np.clip(0.60 - 0.12 * beam_vis, 0.42, 0.66)),
            fresnel=float(np.clip(0.05 + 0.08 * beam_vis, 0.04, 0.14)),
        )
        sea_lighting = dict(
            ambient=float(np.clip(0.30 + 0.10 * (1.0 - daylight_vis), 0.26, 0.44)),
            diffuse=float(np.clip(0.44 + 0.14 * beam_vis, 0.40, 0.62)),
            specular=float(np.clip(0.44 + 0.24 * beam_vis, 0.40, 0.76)),
            roughness=float(np.clip(0.34 - 0.10 * beam_vis, 0.16, 0.38)),
            fresnel=float(np.clip(0.18 + 0.14 * beam_vis, 0.16, 0.36)),
        )
    else:
        ship_lighting = dict(
            ambient=float(np.clip(0.62 + 0.08 * (1.0 - daylight_vis), 0.56, 0.74)),
            diffuse=float(np.clip(0.54 + 0.12 * beam_vis, 0.50, 0.72)),
            specular=float(np.clip(0.12 + 0.16 * beam_vis, 0.10, 0.30)),
            roughness=float(np.clip(0.58 - 0.12 * beam_vis, 0.40, 0.64)),
            fresnel=float(np.clip(0.06 + 0.07 * beam_vis, 0.05, 0.14)),
        )
        sea_lighting = dict(
            ambient=float(np.clip(0.40 + 0.08 * (1.0 - daylight_vis), 0.36, 0.50)),
            diffuse=float(np.clip(0.42 + 0.12 * beam_vis, 0.38, 0.60)),
            specular=float(np.clip(0.50 + 0.20 * beam_vis, 0.46, 0.78)),
            roughness=float(np.clip(0.32 - 0.10 * beam_vis, 0.14, 0.36)),
            fresnel=float(np.clip(0.22 + 0.14 * beam_vis, 0.20, 0.38)),
        )
    highlight_lighting = dict(ambient=0.55, diffuse=0.72, specular=0.72, roughness=0.30, fresnel=0.20)
    return {
        "center": center,
        "diag": diag,
        "daylight": float(daylight_vis),
        "beam_norm": float(beam_vis),
        "has_env_light": bool(has_env_light),
        "light_profile": p,
        "lightposition": lightposition,
        "scene_bg": scene_bg,
        "paper_bg": paper_bg,
        "font_color": font_color,
        "axis_text_color": axis_text_color,
        "grid_color": grid_color,
        "annotation_bg": annotation_bg,
        "ship_lighting": ship_lighting,
        "sea_lighting": sea_lighting,
        "highlight_lighting": highlight_lighting,
    }


def make_axis_dict(axis_name, show, unit, text_color, grid_color="rgba(128,128,128,0.28)"):
    common = dict(
        showspikes=False,
        exponentformat="none",
        showexponent="none",
        tickformat="d",
        separatethousands=False,
    )
    axis_colors = {"X": "#f15b5b", "Y": "#2ebf92", "Z": "#4a86ff"}
    col = axis_colors.get(axis_name, text_color)

    if show:
        return dict(
            title=dict(text=f"{axis_name} ({unit})", font=dict(size=13, color=col, family="Segoe UI Semibold")),
            showgrid=True,
            gridcolor=grid_color,
            gridwidth=1,
            showline=True,
            linecolor=col,
            linewidth=3,
            zeroline=True,
            zerolinecolor=col,
            zerolinewidth=2,
            ticks="outside",
            ticklen=3,
            showticklabels=True,
            tickfont=dict(color=col, size=10),
            showbackground=False,
            visible=True,
            **common,
        )
    return dict(
        title=dict(text="", font=dict(color=col)),
        showgrid=False,
        showline=False,
        zeroline=False,
        showticklabels=False,
        showbackground=False,
        visible=False,
        **common,
    )

# -----------------------------
# Layout
# -----------------------------
app = Dash(__name__)
app.title = "MWIR Ship Signature Viewer"

upload_style = {
    "width": "100%",
    "height": "56px",
    "lineHeight": "56px",
    "borderWidth": "1.5px",
    "borderStyle": "dashed",
    "borderColor": "#86a7ca",
    "borderRadius": "12px",
    "textAlign": "center",
    "margin": "2px 0 0 0",
    "background": "linear-gradient(180deg, #fafdff 0%, #edf6ff 100%)",
    "color": "#1e3651",
    "fontWeight": "700",
    "letterSpacing": "0.15px",
    "boxShadow": "inset 0 1px 0 rgba(255,255,255,0.6)",
    "transition": "all 180ms ease",
}
upload_col_style = {
    "flex": "1 1 220px",
    "minWidth": "210px",
    "padding": "10px 10px 8px 10px",
    "background": "linear-gradient(180deg, #ffffff 0%, #f5f9ff 100%)",
    "border": "1px solid #d6e3f3",
    "borderRadius": "12px",
    "boxShadow": "0 5px 14px rgba(24, 46, 73, 0.07)",
}
control_col_style = {"flex": "1 1 220px", "minWidth": "210px"}
label_style = {
    "fontWeight": "700",
    "marginBottom": "7px",
    "fontSize": "12px",
    "color": "#1f3f60",
    "letterSpacing": "0.35px",
    "textTransform": "uppercase",
}
section_style = {
    "background": "linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(241,248,255,0.93) 100%)",
    "padding": "18px",
    "marginBottom": "14px",
    "border": "1px solid #cfdeee",
    "borderRadius": "16px",
    "boxShadow": "0 12px 28px rgba(16, 34, 56, 0.10)",
}
section_title_style = {
    "margin": "0 0 10px 0",
    "color": "#143757",
    "letterSpacing": "0.25px",
    "fontSize": "18px",
}
row_style = {"display": "flex", "gap": "14px", "flexWrap": "wrap", "alignItems": "flex-start"}
button_style = {
    "padding": "8px 14px",
    "border": "1px solid #4f76a2",
    "borderRadius": "10px",
    "background": "linear-gradient(180deg, #fefefe 0%, #e5f0fd 100%)",
    "color": "#143757",
    "fontWeight": "700",
    "cursor": "pointer",
    "marginRight": "8px",
    "boxShadow": "0 3px 10px rgba(28, 63, 101, 0.12)",
}
status_style = {"fontSize": "12px", "color": "#4d6783", "marginTop": "4px", "minHeight": "18px"}
input_style = {
    "width": "100%",
    "padding": "8px 10px",
    "border": "1px solid #b7cadf",
    "borderRadius": "9px",
    "backgroundColor": "#ffffff",
    "color": "#15314f",
}
header_style = {
    "background": "linear-gradient(120deg, rgba(14,36,62,0.97) 0%, rgba(26,72,111,0.95) 52%, rgba(46,124,158,0.90) 100%)",
    "padding": "16px 20px",
    "borderRadius": "16px",
    "border": "1px solid rgba(202,224,246,0.25)",
    "boxShadow": "0 14px 30px rgba(12, 31, 50, 0.28)",
    "display": "flex",
    "justifyContent": "space-between",
    "alignItems": "center",
    "flexWrap": "wrap",
    "gap": "10px",
    "marginBottom": "14px",
}
header_chip_style = {
    "backgroundColor": "rgba(255,255,255,0.16)",
    "border": "1px solid rgba(255,255,255,0.28)",
    "color": "#ebf5ff",
    "padding": "4px 10px",
    "borderRadius": "999px",
    "fontSize": "12px",
    "fontWeight": "700",
}
playback_panel_style = {
    "marginBottom": "10px",
    "background": "linear-gradient(180deg, #fbfdff 0%, #ecf4fd 100%)",
    "padding": "14px",
    "border": "1px solid #cfe0f2",
    "borderRadius": "13px",
    "boxShadow": "0 9px 22px rgba(18, 38, 59, 0.10)",
}
export_panel_style = {
    "marginBottom": "10px",
    "background": "linear-gradient(180deg, #fbfdff 0%, #eef5fd 100%)",
    "padding": "12px 14px",
    "border": "1px solid #cfe0f2",
    "borderRadius": "13px",
    "boxShadow": "0 9px 22px rgba(18, 38, 59, 0.08)",
}
main_graph_style = {
    "height": "76vh",
    "minHeight": "520px",
    "border": "1px solid #c8d8ea",
    "borderRadius": "14px",
    "backgroundColor": "#f8fbff",
    "boxShadow": "0 12px 26px rgba(20, 39, 62, 0.12)",
}
elem_panel_style = {
    "marginTop": "14px",
    "background": "linear-gradient(180deg, #ffffff 0%, #f3f8fd 100%)",
    "padding": "14px",
    "border": "1px solid #ccdbed",
    "borderRadius": "14px",
    "boxShadow": "0 10px 24px rgba(17, 33, 52, 0.10)",
}
page_style = {
    "fontFamily": "IBM Plex Sans, Segoe UI, sans-serif",
    "maxWidth": "1720px",
    "margin": "0 auto",
    "padding": "18px",
    "minHeight": "100vh",
    "background": "radial-gradient(circle at 10% 0%, #eff6ff 0%, #e7f0fa 30%, #d8e5f3 100%)",
}
collapse_card_style = {
    "background": "linear-gradient(180deg, rgba(255,255,255,0.97) 0%, rgba(241,248,255,0.94) 100%)",
    "border": "1px solid #cfdeee",
    "borderRadius": "16px",
    "boxShadow": "0 12px 28px rgba(16, 34, 56, 0.10)",
    "overflow": "hidden",
}
collapse_summary_style = {
    "cursor": "pointer",
    "padding": "14px 16px",
    "fontWeight": "700",
    "fontSize": "17px",
    "color": "#143757",
    "letterSpacing": "0.2px",
    "background": "linear-gradient(180deg, rgba(250,254,255,0.92) 0%, rgba(236,246,255,0.90) 100%)",
    "borderBottom": "1px solid #d7e4f2",
}
collapse_body_style = {"padding": "14px 16px 16px 16px"}

app.layout = html.Div([
    html.Div([
        html.Div([
            html.H2("MWIR Ship Signature Viewer", style={"margin": "0", "fontSize": "25px", "color": "#f2f7ff", "letterSpacing": "0.35px"}),
            html.Div("Realistic 3D rendering, thermal diagnostics, and plume analysis", style={"marginTop": "5px", "fontSize": "13px", "color": "rgba(233,244,255,0.90)"}),
        ]),
        html.Div([
            html.Span("Mesh + Sea + Plume", style=header_chip_style),
            html.Span("Responsive UI", style=header_chip_style),
        ], style={"display": "flex", "gap": "8px", "flexWrap": "wrap"}),
    ], style=header_style),
    html.Div([
        html.Details([
            html.Summary("1. Data Import", style=collapse_summary_style),
            html.Div([
                html.Div("Load only the five primary scene files. V4 spectral/environment/pose/optics dependencies are auto-loaded from the working directory.", style={"fontSize": "12px", "color": "#4f6782", "marginBottom": "10px"}),
                html.Div([
                    html.Div([dcc.Upload(id='up-nas', children=html.Div(['Model.nas']), style=upload_style), html.Div(id='status-nas', style=status_style)], style=upload_col_style),
                    html.Div([dcc.Upload(id='up-sea', children=html.Div(['Sea.nas']), style=upload_style), html.Div(id='status-sea', style=status_style)], style=upload_col_style),
                    html.Div([dcc.Upload(id='up-temp', children=html.Div(['Temp.csv']), style=upload_style), html.Div(id='status-temp', style=status_style)], style=upload_col_style),
                    html.Div([dcc.Upload(id='up-leave', children=html.Div(['Leave.csv']), style=upload_style), html.Div(id='status-leave', style=status_style)], style=upload_col_style),
                    html.Div([dcc.Upload(id='up-sensor', children=html.Div(['Sensor.csv']), style=upload_style), html.Div(id='status-sensor', style=status_style)], style=upload_col_style),
                ], style=row_style),
                html.Div(id="status-v4-builtins", children="MWIR resources: auto-loaded from packaged release resources at startup.", style={**status_style, "marginTop": "8px"}),
            ], style=collapse_body_style),
        ], open=False, style=collapse_card_style),

    html.Details([
        html.Summary("2. Controls", style=collapse_summary_style),
        html.Div([
        html.Div([
            html.Div([html.Div("Variable", style=label_style), dcc.Dropdown(id="var", options=[], clearable=False)], style=control_col_style),
            html.Div([html.Div("Palette", style=label_style), dcc.Dropdown(id="cmap", options=[{"label": k, "value": k} for k in IR_COLOR_SCALES.keys()], value="IronRed", clearable=False)], style=control_col_style),
            html.Div([html.Div("Range", style=label_style), dcc.Dropdown(id="range_mode", options=[{"label":"Auto(Frame)","value":"auto_frame"},{"label":"Auto(Global)","value":"auto_global"},{"label":"Manual","value":"manual"}], value="auto_frame", clearable=False)], style=control_col_style),
        ], style=row_style),
        html.Hr(style={"margin": "10px 0"}),
        html.Div([
            html.Div([html.Div("Robust %", style=label_style), dcc.Dropdown(id="robust_q", options=[{"label":"Off","value":0},{"label":"2-98%","value":2},{"label":"5-95%","value":5}], value=2, clearable=False)], style=control_col_style),
            html.Div([html.Div("Min", style=label_style), dcc.Input(id="manual_min", type="number", style=input_style)], style=control_col_style),
            html.Div([html.Div("Max", style=label_style), dcc.Input(id="manual_max", type="number", style=input_style)], style=control_col_style),
        ], style=row_style),
        html.Hr(style={"margin": "10px 0"}),
        html.Div([
            html.Div([
                html.Div("Fog Atmos Mode", style=label_style),
                dcc.RadioItems(
                    id="fog-atmos-mode",
                    options=[
                        {"label": "None", "value": "none"},
                        {"label": "Adaptive", "value": "adaptive"},
                        {"label": "Static", "value": "static"},
                    ],
                    value="none",
                    inline=True,
                    inputStyle={"marginRight": "5px", "marginLeft": "10px"},
                    labelStyle={"marginRight": "14px"},
                ),
            ], style={"padding": "6px 0 2px 0"}),
            html.Div([
                html.Div("Wet Ship BRDF", style=label_style),
                dcc.RadioItems(
                    id="wet-ship-brdf",
                    options=[
                        {"label": "Off", "value": "off"},
                        {"label": "On", "value": "on"},
                    ],
                    value="off",
                    inline=True,
                    inputStyle={"marginRight": "5px", "marginLeft": "10px"},
                    labelStyle={"marginRight": "14px"},
                ),
                html.Div(
                    "Wet BRDF only affects Hull + Hull-Underwater and only when a fog scheme is active.",
                    style={"fontSize": "12px", "color": "#4f6782", "marginTop": "4px"}
                ),
            ], style={"padding": "6px 0 2px 0"}),
        ], style={"padding": "8px 10px", "border": "1px solid #d2deeb", "borderRadius": "10px", "backgroundColor": "rgba(248,252,255,0.68)", "marginBottom": "10px"}),
        html.Div([
            html.Div("Processing Mode", style=label_style),
            dcc.RadioItems(
                id="v4-mode",
                options=[
                    {"label": "Quantitative / Strict", "value": "strict"},
                    {"label": "Enhanced / Visual", "value": "enhanced"},
                ],
                value="strict",
                inline=True,
                inputStyle={"marginRight": "5px", "marginLeft": "10px"},
                labelStyle={"marginRight": "14px"},
            ),
            html.Div(
                "Strict keeps raw radiance isolated; Enhanced enables display overlays without changing raw arrays.",
                style={"fontSize": "12px", "color": "#4f6782", "marginTop": "4px"}
            ),
        ], style={"padding": "8px 10px", "border": "1px solid #d2deeb", "borderRadius": "10px", "backgroundColor": "rgba(248,252,255,0.68)"}),
        html.Hr(style={"margin": "10px 0"}),
        
        # UAV Control Section
        html.Div([
            html.Div([
                html.Div("UAV Parameters", style=label_style),
                html.Div([
                    html.Div([html.Span("h [m]: ", style={"marginRight":"5px"}), dcc.Input(id="uav-h", type="number", value=150, style={"width":"60px"})], style={"display":"inline-block", "marginRight":"15px"}),
                    html.Div([html.Span("Zenith [deg]: ", style={"marginRight":"5px"}), dcc.Input(id="uav-zenith", type="number", value=110, style={"width":"60px"})], style={"display":"inline-block"}),
                ])
            ], style={"flex": "1"}),
            html.Div([
                html.Div("UAV Position (Quadrant)", style=label_style),
                dcc.RadioItems(
                    id="uav-quad",
                    options=[
                        {'label': 'Left-Front', 'value': 'lf'},
                        {'label': 'Right-Front', 'value': 'rf'},
                        {'label': 'Left-Rear', 'value': 'lr'},
                        {'label': 'Right-Rear', 'value': 'rr'},
                    ],
                    value='lr', # Default Left-Rear (Port-Aft)
                    inline=True,
                    inputStyle={"marginRight": "5px", "marginLeft": "10px"}
                )
            ], style={"flex": "2"}),
        ], style=row_style),
        
        html.Hr(style={"margin": "10px 0"}),
        html.Div([
            dcc.Checklist(
                id="toggles",
                options=[
                    {"label": " Wireframe", "value": "wire"},
                    {"label": " Probes", "value": "probes"},
                    {"label": " Axes (X-R,Y-G,Z-B)", "value": "axes"},
                    {"label": " UAV Info", "value": "uavinfo"},
                    {"label": " Smooth", "value": "smooth"},
                    {"label": " Realistic Light", "value": "real_light"},
                    {"label": " Dark BG", "value": "darkbg"},
                    {"label": " Decolor (Model Only)", "value": "decolor"},
                    {"label": " Plume", "value": "plume"},
                    {"label": " Sea Mesh", "value": "sea"},
                    {"label": " Sea Glint Overlay", "value": "glintadd"},
                    {"label": " Ship Glint Overlay", "value": "shipglintadd"},
                ],
                value=["probes", "axes", "smooth", "sea", "real_light"],
                inline=True,
                labelStyle={"marginRight": "10px"},
            ),
            html.Div([
                html.Span("Light profile:", style={"fontSize": "12px", "fontWeight": "700", "color": "#2f4d6b", "marginRight": "8px"}),
                dcc.Dropdown(
                    id="light_profile",
                    options=[
                        {"label": "Balanced (Recommended)", "value": "balanced"},
                        {"label": "Studio Bright", "value": "studio"},
                        {"label": "Cinematic Contrast", "value": "cinematic"},
                    ],
                    value="balanced",
                    clearable=False,
                    style={"width": "260px"},
                ),
            ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginTop": "8px", "marginBottom": "2px"}),
            dcc.Slider(id="smooth_strength", min=0, max=5, value=2, step=0.5),
            html.Div([
                html.Span(
                    "Ship Glint Gain:",
                    style={"fontSize": "12px", "fontWeight": "700", "color": "#2f4d6b", "marginRight": "8px"}
                ),
                dcc.Slider(
                    id="shipglintgain",
                    min=0.0, max=5.0, step=0.1, value=1.0,
                    marks={0.0: "0", 1.0: "1", 2.0: "2", 5.0: "5"},
                    tooltip={"placement": "bottom", "always_visible": False},
                    updatemode="drag",
                ),
            ], style={"maxWidth": "560px", "marginTop": "8px", "marginBottom": "4px"}),
            html.Details([
                html.Summary("Wake Tuning", style={"cursor": "pointer", "fontWeight": "700", "color": "#1f3552"}),
                html.Div([
                    html.Div([
                        html.Span("mix_gain x", style={"marginRight":"8px", "minWidth":"90px", "display":"inline-block"}),
                        dcc.Slider(
                            id="wake_mix_gain_scale",
                            min=0.0, max=2.5, step=0.05, value=1.0,
                            marks={0.0:"0.0", 0.5:"0.5", 1.0:"1.0", 1.5:"1.5", 2.0:"2.0", 2.5:"2.5"},
                            tooltip={"placement":"bottom","always_visible":False},
                            updatemode="drag"
                        )
                    ], style={"maxWidth":"560px", "marginTop":"4px"}),
                    html.Div([
                        html.Span("wake_hot x", style={"marginRight":"8px", "minWidth":"90px", "display":"inline-block"}),
                        dcc.Slider(
                            id="wake_hot_scale",
                            min=0.0, max=2.5, step=0.05, value=1.0,
                            marks={0.0:"0.0", 0.5:"0.5", 1.0:"1.0", 1.5:"1.5", 2.0:"2.0", 2.5:"2.5"},
                            tooltip={"placement":"bottom","always_visible":False},
                            updatemode="drag"
                        )
                    ], style={"maxWidth":"560px", "marginTop":"2px"}),
                    html.Div([
                        html.Span("eps delta", style={"marginRight":"8px", "minWidth":"90px", "display":"inline-block"}),
                        dcc.Slider(
                            id="wake_eps_delta",
                            min=0.0, max=0.12, step=0.002, value=0.03,
                            marks={0.0:"0.00", 0.03:"0.03", 0.06:"0.06", 0.09:"0.09", 0.12:"0.12"},
                            tooltip={"placement":"bottom","always_visible":False},
                            updatemode="drag"
                        )
                    ], style={"maxWidth":"560px", "marginTop":"2px"}),
                    html.Div(id="status-wake", style=status_style),
                ], style={"marginTop": "8px"}),
            ], open=False, style={"marginTop": "10px", "padding": "8px 10px", "border": "1px solid #d2deeb", "borderRadius": "10px", "backgroundColor": "rgba(248,252,255,0.68)"}),
        ]),
        html.Details([
            html.Summary("Plume options (reduced-order)", style={"cursor": "pointer", "fontWeight": "700", "color": "#1f3552"}),
            html.Div([
            dcc.RadioItems(id="wind_conv", options=[{"label":"Wind dir = FROM (met)","value":"from"},{"label":"Wind dir = TO","value":"to"}], value="from", inline=True, inputStyle={"marginRight":"5px","marginLeft":"10px"}),
            dcc.Checklist(id="plume_flip", options=[{"label":"Flip Forward Axis","value":"flip_f"},{"label":"Flip Beam Axis","value":"flip_b"}], value=[], inline=True, labelStyle={"marginRight":"10px"}, inputStyle={"marginRight":"5px","marginLeft":"10px"}),
            html.Div([
                html.Span("Opacity k0: ", style={"marginRight":"6px"}), dcc.Input(id="plume_k0", type="number", value=1.0, step=0.1, style={"width":"80px","marginRight":"18px"}),
                html.Span("Age scale: ", style={"marginRight":"6px"}), dcc.Input(id="plume_age_scale", type="number", value=1.0, step=0.05, style={"width":"80px"})
], style={"marginTop":"6px"}),
            html.Div([
                html.Span("Particle density: ", style={"marginRight":"6px"}),
                dcc.Slider(id="plume_density", min=1, max=8, step=1, value=2,
                           marks={1:"1",2:"2",4:"4",6:"6",8:"8"},
                           tooltip={"placement":"bottom","always_visible":False},
                           updatemode="drag")
            ], style={"marginTop":"10px","maxWidth":"420px"}),
            html.Div([
                html.Span("Axial jitter [0-1]: ", style={"marginRight":"6px"}),
                dcc.Slider(
                    id="plume_axial_jitter",
                    min=0.0, max=1.2, step=0.05, value=0.70,
                    marks={0.0:"0", 0.4:"0.4", 0.7:"0.7", 1.0:"1.0", 1.2:"1.2"},
                    tooltip={"placement":"bottom","always_visible":False},
                    updatemode="drag"
                )
            ], style={"marginTop":"10px","maxWidth":"420px"}),
            dcc.Checklist(
                id="plume_render",
                options=[
                    {"label":" Multi-scale particles","value":"multiscale"},
                    {"label":" Fog shell (tube)","value":"shell"}
                ],
                value=["multiscale","shell"],
                inline=True,
                labelStyle={"marginRight":"10px"},
                inputStyle={"marginRight":"5px","marginLeft":"10px"}
            ),
            dcc.RadioItems(
                id="plume_shell_style",
                options=[
                    {"label":"Shell style: Soft","value":"soft"},
                    {"label":"Medium","value":"medium"},
                    {"label":"Dense","value":"dense"}
                ],
                value="soft",
                inline=True,
                inputStyle={"marginRight":"5px","marginLeft":"10px"}
            ),
            dcc.RadioItems(id="plume_color_mode", options=[{"label":"Plume color: Auto (follow ship variable)","value":"auto"},{"label":"Plume color: Temperature (℃)","value":"temp"},{"label":"Plume color: MWIR 3-5 um Leave","value":"mwir_leave"},{"label":"Plume color: MWIR 3-5 um Sensor","value":"mwir_sensor"},{"label":"Plume color: Smoke (gray)","value":"smoke"}], value="auto", inline=True, inputStyle={"marginRight":"5px","marginLeft":"10px"}),
            html.Div([
                html.Span("Fallback T0 short (℃): ", style={"marginRight":"6px"}), dcc.Input(id="plume_T0_short", type="number", value=380, step=10, style={"width":"90px","marginRight":"18px"}),
                html.Span("Fallback T0 tall (℃): ", style={"marginRight":"6px"}), dcc.Input(id="plume_T0_tall", type="number", value=480, step=10, style={"width":"90px","marginRight":"18px"}),
                html.Span("TauT (s): ", style={"marginRight":"6px"}), dcc.Input(id="plume_tauT", type="number", value=25, step=1, style={"width":"80px"})
            ], style={"marginTop":"6px"}),

            html.Div([
                html.Span("kappa short (1/m): ", style={"marginRight":"6px"}), dcc.Input(id="plume_kappa_short", type="number", value=0.35, step=0.01, style={"width":"90px","marginRight":"18px"}),
                html.Span("kappa tall (1/m): ", style={"marginRight":"6px"}), dcc.Input(id="plume_kappa_tall", type="number", value=0.18, step=0.01, style={"width":"90px","marginRight":"18px"}),
                html.Span("View alpha (deg): ", style={"marginRight":"6px"}), dcc.Input(id="plume_view_alpha", type="number", value=20, step=1, style={"width":"70px","marginRight":"18px"}),
                html.Span("tau scale: ", style={"marginRight":"6px"}), dcc.Input(id="plume_tau_scale", type="number", value=1.0, step=0.1, style={"width":"70px","marginRight":"0px"}),
            ], style={"marginTop":"6px"}),

            dcc.RadioItems(id="plume_T0_mode", options=[{"label":"Plume temperature source: Manual","value":"fixed"},{"label":"Plume temperature source: Exhaust CSV + offset","value":"wall"}], value="fixed", inline=True, inputStyle={"marginRight":"5px","marginLeft":"10px"}),
            html.Div([
                html.Span("Offset short (℃): ", style={"marginRight":"6px"}), dcc.Input(id="plume_T0_off_short", type="number", value=150, step=10, style={"width":"90px","marginRight":"18px"}),
                html.Span("Offset tall (℃): ", style={"marginRight":"6px"}), dcc.Input(id="plume_T0_off_tall", type="number", value=200, step=10, style={"width":"90px"})
            ], style={"marginTop":"6px"}),

            html.Div([
                html.Span("Spread short (deg): ", style={"marginRight":"6px"}), dcc.Input(id="plume_spread_short", type="number", value=8, step=0.5, style={"width":"70px","marginRight":"18px"}),
                html.Span("Spread tall (deg): ", style={"marginRight":"6px"}), dcc.Input(id="plume_spread_tall", type="number", value=6, step=0.5, style={"width":"70px","marginRight":"18px"}),
                html.Span("Rmax short (m): ", style={"marginRight":"6px"}), dcc.Input(id="plume_rmax_short", type="number", value=18, step=1, style={"width":"70px","marginRight":"18px"}),
                html.Span("Rmax tall (m): ", style={"marginRight":"6px"}), dcc.Input(id="plume_rmax_tall", type="number", value=25, step=1, style={"width":"70px","marginRight":"18px"}),
                html.Span("Extent (x sigma): ", style={"marginRight":"6px"}), dcc.Input(id="plume_extent", type="number", value=1.8, step=0.1, style={"width":"70px"})
            ], style={"marginTop":"6px"}),
            ], style={"marginTop":"8px"}),
        ], style={"marginTop": "8px", "padding": "8px 10px", "border": "1px solid #d2deeb", "borderRadius": "10px", "backgroundColor": "rgba(248,252,255,0.68)"}),
    ], style=collapse_body_style),
    ], open=False, style=collapse_card_style),
    ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(360px, 1fr))", "gap": "14px", "alignItems": "start", "marginBottom": "4px"}),

    html.Div([
        html.Button("Play", id="play", style=button_style), html.Button("Pause", id="pause", style=button_style), html.Button("UAV View (Reset)", id="btn_uav", style=button_style),
        html.Button("View 20/120", id="btn_view_20_120", style=button_style),
        dcc.Slider(id="t_idx", min=0, max=0, step=1, value=0)
    ], style=playback_panel_style),

    html.Div([
        html.Div("Data Export", style={**label_style, "marginBottom": "6px"}),
        html.Div([
            html.Button("Export Global Stats CSV", id="btn_export_global", style=button_style),
            html.Button("Export Hotspot Frequency CSV", id="btn_export_hotspot", style=button_style),
        ], style={"display": "flex", "flexWrap": "wrap", "alignItems": "center", "gap": "8px"}),
        html.Div(id="status-export", style={**status_style, "marginTop": "6px"}),
        dcc.Download(id="download-global-stats"),
        dcc.Download(id="download-hotspot-freq"),
    ], style=export_panel_style),

    html.Div([
        html.Div("Current View High-Resolution Export", style={**label_style, "marginBottom": "6px"}),
        html.Div([
            html.Div([
                html.Span("Resolution", style={"marginRight": "6px"}),
                dcc.Dropdown(
                    id="current_view_export_resolution",
                    options=[
                        {"label": "Current screen ×1", "value": "screen_1x"},
                        {"label": "Current screen ×2", "value": "screen_2x"},
                        {"label": "Current screen ×3", "value": "screen_3x"},
                        {"label": "Current screen ×4", "value": "screen_4x"},
                    ],
                    value="screen_2x",
                    clearable=False,
                    style={"width": "190px"},
                ),
            ], style={"minWidth": "200px"}),
            html.Div([
                html.Span("Format", style={"marginRight": "6px"}),
                dcc.Dropdown(
                    id="current_view_export_format",
                    options=[{"label": "PNG", "value": "png"}, {"label": "TIFF", "value": "tiff"}],
                    value="png",
                    clearable=False,
                    style={"width": "110px"},
                ),
            ], style={"minWidth": "120px"}),
            html.Div([
                html.Span("Content", style={"marginRight": "6px"}),
                dcc.Dropdown(
                    id="current_view_export_content",
                    options=[
                        {"label": "Full current view", "value": "full"},
                        {"label": "Sea background only", "value": "sea_only"},
                        {"label": "Ship only", "value": "ship_only"},
                        {"label": "Ship + plume only", "value": "ship_plume_only"},
                        {"label": "Current view without plume", "value": "no_plume"},
                    ],
                    value="full",
                    clearable=False,
                    style={"width": "230px"},
                ),
            ], style={"minWidth": "240px"}),
            html.Button("Export Current View", id="btn_export_current_view_highres", style=button_style),
        ], style={"display": "flex", "flexWrap": "wrap", "gap": "10px", "alignItems": "center"}),
        html.Div(id="current-view-highres-status", style={**status_style, "marginTop": "6px"}),
        dcc.Download(id="download-current-view-highres"),
    ], style=export_panel_style),

    dcc.Graph(
        id="graph",
        config={"displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        style=main_graph_style
    ),
    html.Div([
        html.Div("Camera / View Status", style={**label_style, "marginBottom": "6px"}),
        html.Div(id="camera-view-status", children="Camera: not captured yet", style={**status_style, "fontFamily": "Consolas, monospace"}),
        html.Div(f"Preset button: VIEW_ELEV={VIEW_ELEV:g}, VIEW_AZIM={VIEW_AZIM:g}", style={**status_style, "marginTop": "6px"}),
    ], style={**export_panel_style, "marginTop": "8px"}),
    html.Div(id="footer-info", style={"textAlign": "center", "color": "#3f607f", "marginTop": "9px", "fontSize": "12px", "fontWeight": "600"}),
    html.Div([
        html.Div("Element Time Series (input Elem ID only)", style=label_style),
        html.Div([
            html.Span("Elem = ", style={"marginRight": "8px", "fontWeight": "600", "color": "#385068"}),
            dcc.Input(
                id="elem_manual",
                type="number",
                debounce=True,
                placeholder="Input Elem ID",
                style={**input_style, "width": "170px"}
            ),
            html.Button("Prev", id="btn_elem_prev", n_clicks=0, style=button_style),
            html.Button("Next", id="btn_elem_next", n_clicks=0, style=button_style),
            html.Button("Clear", id="btn_elem_clear", n_clicks=0, style=button_style),
        ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginBottom": "8px"}),
        dcc.Graph(id="elem-ts", config={"displaylogo": False}, style={"height": "300px", "border": "1px solid #cedaea", "borderRadius": "12px", "backgroundColor": "#fbfdff"}),
        html.Div(id="elem-ts-info", style={"fontSize": "12px", "color": "#4f647a", "marginTop": "6px"})
    ], style=elem_panel_style),

    dcc.Interval(id="tick", interval=350, disabled=True),
    dcc.Store(id="is_playing", data=False),
    dcc.Store(id="camera_store"), dcc.Store(id="ui_revision", data=0), dcc.Store(id="selected-elem", data=None),
    dcc.Store(id="current-color-range-store"),
    dcc.Store(id="signal-mesh"), dcc.Store(id="signal-sea"), dcc.Store(id="signal-csv"), dcc.Store(id="signal-env"), dcc.Store(id="signal-mwir"), dcc.Store(id="signal-wake"), dcc.Store(id="time-len", data=1)
], style=page_style)

# -----------------------------
# Callbacks
# -----------------------------
def _reset_sea_runtime_state():
    G_DATA.sea_elem_normals = None
    G_DATA.sea_centroids_m = None
    G_DATA.sea_scale_factor = 1.0
    G_DATA.sea_level_m = np.nan
    G_DATA.ship_fb_temp = None
    G_DATA.ship_fb_leave = None
    G_DATA.ship_fb_sensor = None


def process_upload(c, f, t):
    if not c:
        return None, "Not loaded"
    _v4_load_builtin_dependencies(force=False)
    decoded = base64.b64decode(c.split(',')[1])
    # be tolerant of non-UTF8 exports
    text = decoded.decode('utf-8', errors='ignore')
    buf = io.StringIO(text)
    try:
        # --- geometry
        if t == 'nas':
            G_DATA.mesh_data = parse_nastran_buffer(buf)
            G_DATA.ship_elem_pid_map = _parse_nastran_elem_pid_map(text.splitlines())
            _v4_update_ship_pid_array()
            _ensure_builtin_scheme_datasets_loaded(force=True)
            G_DATA.mesh_filename = f
            sea_msg = ""
            # Keep already selected sea mesh. If missing, try auto-load default sea file.
            if G_DATA.sea_mesh_data is None:
                sea_path = _resolve_default_sea_path()
                if sea_path.exists():
                    try:
                        with open(sea_path, "r", encoding="utf-8", errors="ignore") as sf:
                            G_DATA.sea_mesh_data = parse_nastran_buffer(sf)
                        G_DATA.sea_filename = sea_path.name
                    except Exception as e:
                        G_DATA.sea_mesh_data = None
                        G_DATA.sea_filename = "Not loaded"
                        _reset_sea_runtime_state()
                        sea_msg = f" | Sea auto-load failed: {type(e).__name__}"
                else:
                    sea_msg = " | Sea not auto-loaded (upload Sea.nas)"

            if G_DATA.sea_mesh_data is not None:
                _reset_sea_runtime_state()
                ok_sea, sea_msg2 = _ensure_active_runtime(force=True)
                sea_msg = f" | Sea={G_DATA.sea_filename}" + (f" | {sea_msg2}" if sea_msg2 else "")
            return True, f"Loaded: {f}{sea_msg}"

        if t == 'sea':
            G_DATA.sea_mesh_data = parse_nastran_buffer(buf)
            G_DATA.sea_filename = f
            _reset_sea_runtime_state()
            ok_sea, sea_msg = _ensure_active_runtime(force=True)
            return True, (f"Loaded: {f}" + (f" | {sea_msg}" if sea_msg else ""))

        # --- environment (TAITherm Natural Env)
        if t == 'env':
            env_times, env_df = parse_env_csv_buffer(buf)
            G_DATA.env_times = env_times
            G_DATA.env_df = env_df
            G_DATA.env_filename = f
            ok_sea, sea_msg = _ensure_active_runtime(force=True)
            return True, (f"Loaded: {f}" + (f" | {sea_msg}" if ok_sea else ""))

        # --- MWIR spectral response
        if t == 'rsr':
            w, R = parse_rsr_csv_buffer(buf)
            G_DATA.rsr_w_um = w
            G_DATA.rsr_R = R
            G_DATA.rsr_filename = f
            base_profile = _get_base_atmos_profile()
            if base_profile is not None:
                _set_base_atmos_profile_from_upload(
                    base_profile["times"], base_profile["lam"], base_profile["tau"],
                    base_profile["Lpath"], base_profile["Ldown"], base_profile["filename"], meta=base_profile.get("meta"),
                )
            ok_sea, sea_msg = _ensure_active_runtime(force=True)
            return True, (f"Loaded: {f}" + (f" | {sea_msg}" if ok_sea else ""))

        # --- MWIR time-varying spectral atmosphere
        if t == 'atmos':
            at, lam, tau, lp, ld = parse_atmos_spectral_buffer(buf)
            _set_base_atmos_profile_from_upload(at, lam, tau, lp, ld, f)
            ok_sea, sea_msg = _ensure_active_runtime(force=True)
            return True, (f"Loaded: {f}" + (f" | {sea_msg}" if ok_sea else ""))

        # --- temperature / radiance tables
        if not G_DATA.mesh_data:
            return False, "Load NAS first"
        times, vals, meta, gmin, gmax = parse_csv_buffer(buf, G_DATA.mesh_data[5])
        ds = Dataset({"temp":"Temp","leave":"Leave","sensor":"Sensor"}[t], _dataset_unit_for_key(t), vals, gmin, gmax)
        _set_base_dataset_from_upload(t, ds, times, f)
        if t == "temp":
            _ensure_active_runtime(force=True)
        return True, f"Loaded: {f}"
    except Exception as e:
        return False, str(e)[:160]
@app.callback(Output('signal-mesh', 'data'), Output('status-nas', 'children'), Input('up-nas', 'contents'), State('up-nas', 'filename'), prevent_initial_call=True)
def cb_nas(c, f): s, m = process_upload(c, f, 'nas'); return (1 if s else no_update), m

@app.callback(Output('signal-sea', 'data'), Output('status-sea', 'children'), Input('up-sea', 'contents'), State('up-sea', 'filename'), prevent_initial_call=True)
def cb_sea(c, f): s, m = process_upload(c, f, 'sea'); return (1 if s else no_update), m

@app.callback(Output('signal-csv', 'data'), Output('status-temp', 'children'), Output('status-leave', 'children'), Output('status-sensor', 'children'), Output('time-len', 'data'), Input('up-temp', 'contents'), State('up-temp', 'filename'), Input('up-leave', 'contents'), State('up-leave', 'filename'), Input('up-sensor', 'contents'), State('up-sensor', 'filename'), prevent_initial_call=True)
def cb_csv(ct, ft, cl, fl, cs, fs):
    trig = ctx.triggered_id
    tm, lm, sm = no_update, no_update, no_update
    up = False
    if trig == 'up-temp': s, tm = process_upload(ct, ft, 'temp'); up = s
    if trig == 'up-leave': s, lm = process_upload(cl, fl, 'leave'); up = s
    if trig == 'up-sensor': s, sm = process_upload(cs, fs, 'sensor'); up = s
    active_times = _get_scheme_times("base")
    tl = len(active_times) if active_times is not None else 1
    return (1 if up else no_update), tm, lm, sm, tl


@app.callback(
    Output("signal-wake", "data"),
    Output("status-wake", "children"),
    Input("wake_mix_gain_scale", "value"),
    Input("wake_hot_scale", "value"),
    Input("wake_eps_delta", "value"),
    prevent_initial_call=True,
)
def cb_wake(mix_gain_scale, wake_hot_scale, wake_eps_delta):
    G_DATA.wake_mix_gain_scale = float(np.clip(_safe_float(mix_gain_scale, 1.0), 0.0, 3.0))
    G_DATA.wake_hot_scale = float(np.clip(_safe_float(wake_hot_scale, 1.0), 0.0, 3.0))
    G_DATA.wake_eps_delta = float(np.clip(_safe_float(wake_eps_delta, 0.03), 0.0, 0.25))
    G_DATA._sea_runtime_signature = None
    ok, msg = _ensure_active_runtime(force=True)
    status = _format_wake_status(getattr(G_DATA, "wake_last_diag", {}) or {})
    if not ok and msg:
        status = f"Wake zero | reason={msg}"
    elif msg:
        status = f"{status} | {msg}"
    return {
        "mix": G_DATA.wake_mix_gain_scale,
        "hot": G_DATA.wake_hot_scale,
        "eps_delta": G_DATA.wake_eps_delta,
        "diag": dict(getattr(G_DATA, "wake_last_diag", {}) or {}),
    }, status

@app.callback(Output('var', 'options'), Output('var', 'value'), Input('signal-csv', 'data'), Input('signal-mesh', 'data'), Input("fog-atmos-mode", "value"), State('var', 'value'))
def cb_var(s, sig_mesh, fog_mode, v):
    _sync_fog_controls(fog_mode, "off" if not G_DATA.ship_wet_brdf_enable else "on")
    opts = [{'label': k.capitalize(), 'value': k} for k in ['temp','leave','sensor'] if _get_active_dataset(k) is not None]
    return opts, (v if v in [o['value'] for o in opts] else (opts[0]['value'] if opts else None))

@app.callback(
    Output("status-v4-builtins", "children"),
    Input("v4-mode", "value"),
    Input("fog-atmos-mode", "value"),
    Input("wet-ship-brdf", "value"),
    Input("signal-csv", "data"),
    Input("signal-wake", "data"),
)
def cb_v4_builtin_status(v4_mode, fog_mode, wet_ship_brdf, sig_csv, sig_wake):
    G_DATA.v4_mode = str(v4_mode or "strict").lower().strip()
    if G_DATA.v4_mode not in ("strict", "enhanced"):
        G_DATA.v4_mode = "strict"
    G_DATA.v4_time_alignment_mode = "strict" if G_DATA.v4_mode == "strict" else "relaxed"
    _sync_fog_controls(fog_mode, wet_ship_brdf)
    ok, msg = _v4_load_builtin_dependencies(force=False)
    _ensure_builtin_scheme_datasets_loaded(force=False)
    _ensure_active_runtime(force=False)
    prefix = "MWIR resources OK" if ok else "MWIR resources ERROR"
    active_scheme = _get_active_scheme()
    wet_txt = "ON" if G_DATA.ship_wet_brdf_enable else "OFF"
    file_diag = []
    for logical_name in ("base.atmos", "adaptive.atmos", "static.atmos", "adaptive.leave", "static.leave"):
        info = G_DATA.builtin_file_last_diag.get(logical_name, {})
        if info:
            suffix = "!" if info.get("match_kind") != "exact" else ""
            file_diag.append(f"{logical_name}={info.get('resolved_filename')}{suffix}")
    unavailable = getattr(G_DATA, "optional_strategy_status", "")
    if unavailable:
        file_diag.append(unavailable)
    return f"{prefix}: {msg} | mode={G_DATA.v4_mode} | fog={active_scheme} | wet={wet_txt} | " + " ; ".join(file_diag)

@app.callback(Output("is_playing", "data"), Output("tick", "disabled"), Input("play", "n_clicks"), Input("pause", "n_clicks"))
def cb_play(pl, pa): return (True, False) if ctx.triggered_id == "play" else (False, True)

@app.callback(Output("t_idx", "value"), Output("t_idx", "max"), Input("tick", "n_intervals"), Input("time-len", "data"), State("t_idx", "value"))
def cb_time(n, tl, t): return (0, tl-1) if ctx.triggered_id == "time-len" else ((t+1)%tl, no_update)


@app.callback(Output("camera_store", "data"), Output("ui_revision", "data"), Input("btn_uav", "n_clicks"), Input("btn_view_20_120", "n_clicks"), Input("graph", "relayoutData"), State("uav-h", "value"), State("uav-zenith", "value"), State("uav-quad", "value"), State("camera_store", "data"), State("ui_revision", "data"))
def cb_cam(btn_uav, btn_view, relayout, h, z, quad, cam, rev):
    uav_camera = None
    if ctx.triggered_id == "btn_uav" and G_DATA.mesh_data:
        uav_camera = make_fixed_observer_camera(G_DATA.mesh_data[0], h, z, quad)
    paper_camera = make_elev_azim_camera() if ctx.triggered_id == "btn_view_20_120" else None
    cam_out, needs_revision, _status = _resolve_camera_after_event(cam, relayout, uav_camera, paper_camera, ctx.triggered_id)
    if cam_out is no_update:
        return no_update, no_update
    rev_out = (rev or 0) + 1 if needs_revision else no_update
    return cam_out, rev_out


@app.callback(Output("camera-view-status", "children"), Input("camera_store", "data"))
def cb_camera_view_status(camera_data):
    return _format_camera_status(camera_data)


@app.callback(
    Output("selected-elem", "data"),
    Input("signal-mesh", "data"),
    Input("signal-sea", "data"),
    Input("toggles", "value"),
    Input("elem_manual", "value"),
    Input("btn_elem_prev", "n_clicks"),
    Input("btn_elem_next", "n_clicks"),
    Input("btn_elem_clear", "n_clicks"),
    State("selected-elem", "data"),
    prevent_initial_call=True,
)
def cb_pick_elem(sig_mesh, sig_sea, toggles, elem_manual, n_prev, n_next, n_clear, prev_elem):
    trig = ctx.triggered_id
    probes_on = "probes" in (toggles or [])

    # Reset selection when a new mesh is loaded.
    if trig in ("signal-mesh", "signal-sea"):
        return None
    if trig == "toggles":
        if not probes_on:
            return None
        if (G_DATA.mesh_data is not None or G_DATA.sea_mesh_data is not None) and elem_manual is not None:
            try:
                pick = int(round(float(elem_manual)))
                elem_ids = _all_elem_ids_combined()
                if np.any(elem_ids == pick):
                    return pick
            except Exception:
                pass
        return no_update
    if not probes_on:
        return None
    if G_DATA.mesh_data is None and G_DATA.sea_mesh_data is None:
        return no_update

    # Manual Elem input
    if trig == "elem_manual":
        if elem_manual is None:
            return no_update
        try:
            pick = int(round(float(elem_manual)))
        except Exception:
            return no_update
        elem_ids = _all_elem_ids_combined()
        if np.any(elem_ids == pick):
            try:
                if prev_elem is not None and int(prev_elem) == pick:
                    return no_update
            except Exception:
                pass
            return pick
        return no_update

    if trig == "btn_elem_clear":
        return None

    # Prev/Next over valid mesh element IDs.
    elem_ids = np.sort(_all_elem_ids_combined())
    if elem_ids.size == 0:
        return no_update

    try:
        curr = None if prev_elem is None else int(prev_elem)
    except Exception:
        curr = None

    if trig not in ("btn_elem_prev", "btn_elem_next"):
        return no_update

    if curr is None:
        return int(elem_ids[0] if trig == "btn_elem_next" else elem_ids[-1])

    idx = int(np.searchsorted(elem_ids, curr))
    if idx >= len(elem_ids) or int(elem_ids[idx]) != curr:
        idx = int(np.clip(idx, 0, len(elem_ids) - 1))

    if trig == "btn_elem_prev":
        idx = max(0, idx - 1)
    else:
        idx = min(len(elem_ids) - 1, idx + 1)
    return int(elem_ids[idx])


@app.callback(
    Output("download-global-stats", "data"),
    Output("download-hotspot-freq", "data"),
    Output("status-export", "children"),
    Input("btn_export_global", "n_clicks"),
    Input("btn_export_hotspot", "n_clicks"),
    State("uav-h", "value"),
    State("uav-zenith", "value"),
    State("uav-quad", "value"),
    prevent_initial_call=True,
)
def cb_export_data(n_global, n_hotspot, uh, uz, uq):
    trig = ctx.triggered_id
    try:
        if trig == "btn_export_global":
            df, msg = _build_global_timeseries_export(uh=uh, uz=uz, uq=uq)
            if df is None:
                return no_update, no_update, f"Export failed: {msg}"
            ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            fname = f"global_timeseries_stats_{ts}.csv"
            return dcc.send_data_frame(df.to_csv, fname, index=False), no_update, f"Exported: {fname} ({len(df)} rows)"

        if trig == "btn_export_hotspot":
            df, msg = _build_hotspot_frequency_export()
            if df is None:
                return no_update, no_update, f"Export failed: {msg}"
            ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            fname = f"spatial_hotspot_frequency_{ts}.csv"
            return no_update, dcc.send_data_frame(df.to_csv, fname, index=False), f"Exported: {fname} ({len(df)} rows)"
    except Exception as e:
        return no_update, no_update, f"Export failed: {type(e).__name__}: {str(e)[:120]}"
    return no_update, no_update, no_update


@app.callback(
    Output("download-current-view-highres", "data"),
    Output("current-view-highres-status", "children"),
    Input("btn_export_current_view_highres", "n_clicks"),
    State("graph", "figure"),
    State("current_view_export_resolution", "value"),
    State("current_view_export_format", "value"),
    State("current_view_export_content", "value"),
    prevent_initial_call=True,
)
def cb_export_current_view_highres(n_clicks, graph_fig, resolution, export_fmt, content_mode):
    if not n_clicks:
        raise PreventUpdate
    if not graph_fig:
        return no_update, "Export failed | render the main graph first."
    fmt = str(export_fmt or "png").lower().strip()
    ext = "tiff" if fmt in ("tiff", "tif") else "png"
    try:
        fig_export = _current_view_prepare_figure(graph_fig)
        content_key = str(content_mode or "full").lower().strip()
        content_diag = {"content_mode": content_key, "kept": {}, "hidden": {}, "unknown": 0}
        colorbar_diag = {"preserved": True, "migrated": False, "reason": "full mode"}
        strip_diag = {"removed_annotations": 0, "hidden_traces": 0}
        if content_key != "full":
            colorbar_snapshot = _capture_first_colorbar_snapshot(fig_export)
            content_diag = _apply_current_view_export_content(fig_export, content_key)
            colorbar_diag = _preserve_colorbar_for_visible_traces(fig_export, colorbar_snapshot)
            strip_diag = _strip_ui_only_camera_status_from_export(fig_export)
        base_w, base_h = _current_view_base_size(fig_export)
        export_scale = _current_view_export_scale(resolution, base_width=base_w)
        png_bytes, err = _current_view_plotly_png(fig_export, base_w, base_h, scale=export_scale)
        if err:
            return no_update, f"Export failed | {err}"
        out_bytes, fmt_err = _current_view_image_to_download_bytes(png_bytes, ext, dpi=300)
        if fmt_err:
            return no_update, f"Export failed | {fmt_err}"
        ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ship_view_current_{ts}.{ext}"
        mime = "image/tiff" if ext == "tiff" else "image/png"
        actual_w = int(round(base_w * float(export_scale)))
        actual_h = int(round(base_h * float(export_scale)))
        status = (
            f"Current view export ready | base={base_w}x{base_h} px | scale={float(export_scale):g}x"
            f" | actual={actual_w}x{actual_h} px | format={ext.upper()} | content={content_diag['content_mode']}"
            f" | hidden={sum(content_diag.get('hidden', {}).values())} | unknown={content_diag.get('unknown', 0)}"
            f" | colorbar={colorbar_diag.get('reason')} | camera_status_removed={strip_diag.get('removed_annotations', 0)}"
            f" | file={filename}"
        )
        return {
            "content": base64.b64encode(out_bytes).decode("ascii"),
            "filename": filename,
            "type": mime,
            "base64": True,
        }, status
    except Exception as exc:
        return no_update, f"Export failed | {type(exc).__name__}: {str(exc)[:240]}"


@app.callback(
    Output("elem-ts", "figure"),
    Output("elem-ts-info", "children"),
    Input("selected-elem", "data"),
    Input("t_idx", "value"),
    Input("toggles", "value"),
    Input("v4-mode", "value"),
    Input("fog-atmos-mode", "value"),
    Input("wet-ship-brdf", "value"),
    Input("shipglintgain", "value"),
    Input("uav-h", "value"),
    Input("uav-zenith", "value"),
    Input("uav-quad", "value"),
    Input("signal-csv", "data"),
    Input("signal-mesh", "data"),
    Input("signal-sea", "data"),
    Input("signal-env", "data"),
    Input("signal-mwir", "data"),
    Input("signal-wake", "data"),
)
def cb_elem_ts(selected_elem, t_idx, toggles, v4_mode, fog_mode, wet_ship_brdf, shipglintgain, uh, uz, uq, sig_csv, sig_mesh, sig_sea, sig_env, sig_mwir, sig_wake):
    G_DATA.v4_mode = str(v4_mode or "strict").lower().strip()
    if G_DATA.v4_mode not in ("strict", "enhanced"):
        G_DATA.v4_mode = "strict"
    G_DATA.v4_time_alignment_mode = "strict" if G_DATA.v4_mode == "strict" else "relaxed"
    _sync_fog_controls(fog_mode, wet_ship_brdf)
    _ensure_active_runtime(force=False)
    ship_glint_gain = float(np.clip(_safe_float(shipglintgain, 1.0), 0.0, 5.0))
    ts_layout_common = dict(
        template="plotly_white",
        paper_bgcolor="#f8fbff",
        plot_bgcolor="#fcfdff",
        font=dict(color="#1f3552", family="IBM Plex Sans, Segoe UI, sans-serif"),
        margin=dict(l=45, r=20, t=40, b=38),
    )

    def empty_fig(msg):
        fig = go.Figure()
        fig.update_layout(
            **ts_layout_common,
            xaxis_title="Time",
            yaxis_title="Value",
            annotations=[dict(
                x=0.5, y=0.5, xref="paper", yref="paper",
                text=msg, showarrow=False, font=dict(color="#52657a")
            )],
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(88,111,138,0.18)", zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor="rgba(88,111,138,0.18)", zeroline=False)
        return fig

    if G_DATA.mesh_data is None and G_DATA.sea_mesh_data is None:
        return empty_fig("Load NAS/CSV data first"), "No mesh loaded."
    if "probes" not in (toggles or []):
        return empty_fig("Enable Probes to view Elem information and curves"), "Probes is OFF."
    if selected_elem is None:
        return empty_fig("Input Elem = and press Enter"), "No element selected."

    ship_elem_ids = np.asarray(G_DATA.mesh_data[5]).astype(int) if G_DATA.mesh_data is not None else np.array([], dtype=int)
    sea_elem_ids = np.asarray(G_DATA.sea_mesh_data[5]).astype(int) if G_DATA.sea_mesh_data is not None else np.array([], dtype=int)

    match_ship = np.where(ship_elem_ids == int(selected_elem))[0]
    match_sea = np.where(sea_elem_ids == int(selected_elem))[0]
    is_ship = match_ship.size > 0
    is_sea = match_sea.size > 0
    if not is_ship and not is_sea:
        return empty_fig("Selected element is not in current mesh"), f"Element {selected_elem} not found in mesh."
    eidx_ship = int(match_ship[0]) if is_ship else -1
    eidx_sea = int(match_sea[0]) if is_sea else -1

    active_times = _get_active_times()
    if active_times is not None and len(active_times) > 0:
        x = pd.DatetimeIndex(active_times)
        x_label = "Time"
    elif G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0:
        x = pd.DatetimeIndex(G_DATA.sea_temp_times)
        x_label = "Time"
    elif G_DATA.env_times is not None and len(G_DATA.env_times) > 0:
        x = pd.DatetimeIndex(G_DATA.env_times)
        x_label = "Time"
    else:
        sea_lens = []
        if G_DATA.sea_temp_values is not None:
            sea_lens.append(G_DATA.sea_temp_values.shape[0])
        if G_DATA.sea_leave_values is not None:
            sea_lens.append(G_DATA.sea_leave_values.shape[0])
        if G_DATA.sea_sensor_values is not None:
            sea_lens.append(G_DATA.sea_sensor_values.shape[0])
        if G_DATA.sea_glint_values is not None:
            sea_lens.append(G_DATA.sea_glint_values.shape[0])
        n_max = max(
            [ds.values.shape[0] for ds in G_DATA.datasets.values() if ds is not None] + (sea_lens if sea_lens else [0])
        )
        x = np.arange(n_max, dtype=int)
        x_label = "Frame"

    fig = go.Figure()
    series_meta = [
        ("temp", "Temp", "#d1495b"),
        ("leave", "Leave", "#1f77b4"),
        ("sensor", "Sensor", "#2ca02c"),
        ("glint", "Glint", "#9467bd"),
    ]
    has_trace = False
    current_vals = []
    t_safe = int(t_idx or 0)
    sea_glint_series = None
    sea_tau_use_series = None
    glint_add_on = ("glintadd" in (toggles or []))
    ship_glint_add_on = ("shipglintadd" in (toggles or []))
    ship_glint_leave_series = None
    ship_glint_sensor_series = None

    for key, name, color in series_meta:
        ds = _get_active_dataset(key)
        if is_ship:
            if key == "glint":
                if ship_glint_sensor_series is None:
                    ship_glint_sensor_series = _compute_ship_glint_series_for_elem(eidx_ship, uh, uz, uq, key="sensor")
                if ship_glint_sensor_series is None:
                    current_vals.append(f"Ship {name}=N/A")
                    continue
                y = ship_glint_gain * np.asarray(ship_glint_sensor_series, dtype=float)
            if ds is None or ds.values is None or ds.values.ndim != 2 or eidx_ship >= ds.values.shape[1]:
                if key != "glint":
                    current_vals.append(f"{name}=N/A")
                    continue
            elif key != "glint":
                y = _ship_series_with_feedback(key, eidx_ship)
                if y is None:
                    current_vals.append(f"{name}=N/A")
                    continue
                if ship_glint_add_on and key in ("leave", "sensor"):
                    if key == "leave":
                        if ship_glint_leave_series is None:
                            ship_glint_leave_series = _compute_ship_glint_series_for_elem(eidx_ship, uh, uz, uq, key="leave")
                        gls = ship_glint_leave_series
                    else:
                        if ship_glint_sensor_series is None:
                            ship_glint_sensor_series = _compute_ship_glint_series_for_elem(eidx_ship, uh, uz, uq, key="sensor")
                        gls = ship_glint_sensor_series
                    if gls is not None:
                        n_use = int(min(len(y), len(gls)))
                        y = np.asarray(y, dtype=float).copy()
                        y[:n_use] = y[:n_use] + ship_glint_gain * np.asarray(gls[:n_use], dtype=float)
        else:
            if key == "glint":
                if sea_glint_series is None:
                    sea_glint_series = _compute_sea_glint_series_for_elem(eidx_sea, uh, uz, uq)
                    if sea_glint_series is None and G_DATA.sea_glint_values is not None and eidx_sea >= 0 and eidx_sea < G_DATA.sea_glint_values.shape[1]:
                        sea_glint_series = G_DATA.sea_glint_values[:, eidx_sea]
                if sea_glint_series is None:
                    current_vals.append(f"{name}=N/A")
                    continue
                y = np.asarray(sea_glint_series, dtype=float)
            else:
                sea_arr = None
                if key == "temp":
                    sea_arr = G_DATA.sea_temp_values
                elif key == "leave":
                    sea_arr = G_DATA.sea_leave_values
                elif key == "sensor":
                    sea_arr = G_DATA.sea_sensor_values
                if sea_arr is None or eidx_sea < 0 or eidx_sea >= sea_arr.shape[1]:
                    current_vals.append(f"{name}=N/A")
                    continue
                y = sea_arr[:, eidx_sea].astype(float)
                if glint_add_on and key in ("leave", "sensor"):
                    if sea_glint_series is None:
                        sea_glint_series = _compute_sea_glint_series_for_elem(eidx_sea, uh, uz, uq)
                        if sea_glint_series is None and G_DATA.sea_glint_values is not None and eidx_sea >= 0 and eidx_sea < G_DATA.sea_glint_values.shape[1]:
                            sea_glint_series = G_DATA.sea_glint_values[:, eidx_sea]
                    if sea_glint_series is not None:
                        gl = np.asarray(sea_glint_series, dtype=float)
                        n_use = int(min(len(y), len(gl)))
                        if n_use > 0:
                            y = y.copy()
                            g = np.asarray(gl[:n_use], dtype=float)
                            g_valid = np.isfinite(g)
                            if key == "leave":
                                y[:n_use][g_valid] = y[:n_use][g_valid] + g[g_valid]
                            else:
                                if sea_tau_use_series is None:
                                    ref_times = G_DATA.sea_temp_times if (G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0) else (
                                        active_times if (active_times is not None and len(active_times) > 0) else G_DATA.env_times
                                    )
                                    sea_tau_use_series = _sea_glint_sensor_tau_series_for_elem(eidx_sea, ref_times)
                                tau = np.asarray(sea_tau_use_series, dtype=float) if sea_tau_use_series is not None else np.ones((n_use,), dtype=float)
                                if tau.size < n_use:
                                    tau_use = np.ones((n_use,), dtype=float)
                                    tau_use[:tau.size] = tau
                                    tau = tau_use
                                y[:n_use][g_valid] = y[:n_use][g_valid] + tau[:n_use][g_valid] * g[g_valid]
        x_use = x[:len(y)] if len(x) >= len(y) else np.arange(len(y), dtype=int)
        fig.add_trace(go.Scatter(x=x_use, y=y, mode="lines", name=name, line=dict(color=color, width=2)))
        has_trace = True
        if y.size > 0:
            tt = int(np.clip(t_safe, 0, y.size - 1))
            v_now = y[tt]
            if np.isfinite(v_now):
                current_vals.append(f"{name}={v_now:.6g}" if key == "glint" else f"{name}={v_now:.3f}")
            else:
                current_vals.append(f"{name}=NaN")
        else:
            current_vals.append(f"{name}=N/A")

    if has_trace:
        # Current frame marker.
        x_len = len(x) if len(x) else 0
        if x_len > 0:
            tt_x = int(np.clip(t_safe, 0, x_len - 1))
            xv = x[tt_x]
            fig.add_vline(x=xv, line_dash="dash", line_color="#666", line_width=1.2)
        fig.update_layout(
            **ts_layout_common,
            xaxis_title=x_label,
            yaxis_title="Value",
            title=f"Element {int(selected_elem)} Time Series ({'Ship' if is_ship else 'Sea'})",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(88,111,138,0.18)", zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor="rgba(88,111,138,0.18)", zeroline=False)
    else:
        fig = empty_fig("No data series available for this element")

    info = f"Selected Elem {int(selected_elem)} ({'Ship' if is_ship else 'Sea'}) | " + " | ".join(current_vals)
    return fig, info

@app.callback(
    Output("graph", "figure"),
    Output("footer-info", "children"),
    Output("current-color-range-store", "data"),
    Output("manual_min", "value"),
    Output("manual_max", "value"),
    Input("t_idx", "value"), Input("var", "value"), Input("cmap", "value"),
    Input("range_mode", "value"), Input("robust_q", "value"),
    Input("manual_min", "value"), Input("manual_max", "value"),
    Input("toggles", "value"), Input("v4-mode", "value"),
    Input("fog-atmos-mode", "value"), Input("wet-ship-brdf", "value"),
    Input("shipglintgain", "value"),
    Input("smooth_strength", "value"), Input("light_profile", "value"),
    Input("uav-h", "value"), Input("uav-zenith", "value"), Input("uav-quad", "value"),
    Input("wind_conv", "value"), Input("plume_flip", "value"),
    Input("plume_k0", "value"), Input("plume_age_scale", "value"),
    Input("plume_density", "value"), Input("plume_axial_jitter", "value"),
    Input("plume_render", "value"), Input("plume_shell_style", "value"),
    Input("plume_color_mode", "value"), Input("plume_T0_short", "value"),
    Input("plume_T0_tall", "value"), Input("plume_tauT", "value"),
    Input("plume_kappa_short", "value"), Input("plume_kappa_tall", "value"),
    Input("plume_view_alpha", "value"), Input("plume_tau_scale", "value"),
    Input("plume_T0_mode", "value"), Input("plume_T0_off_short", "value"),
    Input("plume_T0_off_tall", "value"), Input("plume_spread_short", "value"),
    Input("plume_spread_tall", "value"), Input("plume_rmax_short", "value"),
    Input("plume_rmax_tall", "value"), Input("plume_extent", "value"),
    Input("selected-elem", "data"), Input("ui_revision", "data"),
    State("camera_store", "data"),
    Input("signal-mesh", "data"), Input("signal-sea", "data"),
    Input("signal-env", "data"), Input("signal-mwir", "data"), Input("signal-wake", "data"),
)
def update_graph(t_idx, var, cmap, r_mode, r_q, m_min, m_max, toggles, v4_mode, fog_mode, wet_ship_brdf, shipglintgain, smooth, light_profile, uh, uz, uq, wind_conv, plume_flip, plume_k0, plume_age_scale, plume_density, plume_axial_jitter, plume_render, plume_shell_style, plume_color_mode, plume_T0_short, plume_T0_tall, plume_tauT, plume_kappa_short, plume_kappa_tall, plume_view_alpha, plume_tau_scale, plume_T0_mode, plume_T0_off_short, plume_T0_off_tall, plume_spread_short, plume_spread_tall, plume_rmax_short, plume_rmax_tall, plume_extent, selected_elem, rev, cam, sig_mesh, sig_sea, sig_env, sig_mwir, sig_wake):
    G_DATA.v4_mode = str(v4_mode or "strict").lower().strip()
    if G_DATA.v4_mode not in ("strict", "enhanced"):
        G_DATA.v4_mode = "strict"
    G_DATA.v4_time_alignment_mode = "strict" if G_DATA.v4_mode == "strict" else "relaxed"
    _sync_fog_controls(fog_mode, wet_ship_brdf)
    _ensure_active_runtime(force=False)
    if not G_DATA.mesh_data:
        return go.Figure(), "Load Data", {}, no_update, no_update

    verts, tri_i, tri_j, tri_k, tri_parents, elem_ids, centroids = G_DATA.mesh_data
    unit_label = "mm" if np.max(np.abs(verts)) > 2000 else "m"
    toggles = toggles or []
    glint_add_on = ("glintadd" in (toggles or []))
    ship_glint_add_on = ("shipglintadd" in (toggles or []))
    ship_glint_gain = float(np.clip(_safe_float(shipglintgain, 1.0), 0.0, 5.0))
    decolor_on = ("decolor" in (toggles or []))
    time_align_warning = ""
    var_l = str(var).lower().strip()

    active_ds = _get_active_dataset(var) if var else None
    if not var or active_ds is None:
        preview = build_scene_visual_profile(verts, t_idx or 0, uh, uz, uq, cam=cam, dark_mode=("darkbg" in toggles), light_profile=light_profile)
        f = go.Figure(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=tri_i, j=tri_j, k=tri_k,
            color="lightgray",
            lighting=preview["ship_lighting"],
            lightposition=preview["lightposition"],
            hoverinfo="none"
        ))
        f.update_layout(
            title="Load CSV Data",
            scene=dict(
                aspectmode="data",
                bgcolor=preview["scene_bg"],
                xaxis=make_axis_dict("X", True, unit_label, preview["axis_text_color"], grid_color=preview["grid_color"]),
                yaxis=make_axis_dict("Y", True, unit_label, preview["axis_text_color"], grid_color=preview["grid_color"]),
                zaxis=make_axis_dict("Z", True, unit_label, preview["axis_text_color"], grid_color=preview["grid_color"]),
            ),
            paper_bgcolor=preview["paper_bg"],
            font=dict(color=preview["font_color"], family="IBM Plex Sans, Segoe UI, sans-serif"),
        )
        return f, "Loaded Mesh", {}, no_update, no_update

    ds = active_ds
    t = int(min(max(int(t_idx), 0), len(ds.values) - 1))

    time_str = ""
    t_now = None
    active_times = _get_active_times()
    if active_times is not None and len(active_times) > 0 and t < len(active_times):
        t_now = active_times[t]
        try:
            time_str = active_times[t].strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            time_str = str(active_times[t])

    eid_map_ship = {int(eid): i for i, eid in enumerate(np.asarray(elem_ids).astype(int))}
    tri_val_indices = np.array([eid_map_ship.get(int(eid), -1) for eid in np.asarray(tri_parents).astype(int)], dtype=int)
    row_curr = _ship_row_with_feedback(var, t, n_elem=len(elem_ids))
    ship_glint_now = None
    if ship_glint_add_on and var_l in ("leave", "leave_radiance", "lleave", "sensor", "sensor_radiance", "lsens"):
        ship_glint_now = _compute_ship_glint_frame(t, uh, uz, uq)
        if ship_glint_now is not None:
            gkey = "leave_overlay" if var_l in ("leave", "leave_radiance", "lleave") else "sensor_overlay"
            g = np.asarray(ship_glint_now.get(gkey, []), dtype=float)
            n_g = int(min(len(row_curr), g.size))
            if n_g > 0:
                row_curr = np.asarray(row_curr, dtype=float).copy()
                row_curr[:n_g] = row_curr[:n_g] + ship_glint_gain * g[:n_g]
    raw_val = row_curr[tri_val_indices]
    ship_nan_cells = int(np.sum(~np.isfinite(raw_val)))
    raw_val_render = _fill_cell_nans_neighbor(raw_val, tri_i, tri_j, tri_k, n_verts=len(verts), max_iter=12, fallback=0.0)

    show_smooth = "smooth" in toggles
    show_probes = ("probes" in toggles) and (not decolor_on)
    selected_elem_i = None
    try:
        if selected_elem is not None:
            selected_elem_i = int(round(float(selected_elem)))
    except Exception:
        selected_elem_i = None

    def _elem_vals_for_ship(key: str):
        y = _ship_row_with_feedback(key, t, n_elem=len(elem_ids))
        k = str(key or "").lower().strip()
        if ship_glint_add_on and k in ("leave", "sensor"):
            nonlocal_ship_glint = ship_glint_now
            if nonlocal_ship_glint is None:
                nonlocal_ship_glint = _compute_ship_glint_frame(t, uh, uz, uq)
            if nonlocal_ship_glint is not None:
                gkey = "leave_overlay" if k == "leave" else "sensor_overlay"
                g = np.asarray(nonlocal_ship_glint.get(gkey, []), dtype=float)
                n_g = int(min(len(y), g.size))
                if n_g > 0:
                    y = np.asarray(y, dtype=float).copy()
                    y[:n_g] = y[:n_g] + ship_glint_gain * g[:n_g]
        return y

    if show_smooth:
        valid_mask = np.isfinite(raw_val_render) & (tri_val_indices != -1)
        v_sum = np.zeros(len(verts)); v_cnt = np.zeros(len(verts))
        np.add.at(v_sum, tri_i[valid_mask], raw_val_render[valid_mask]); np.add.at(v_cnt, tri_i[valid_mask], 1)
        np.add.at(v_sum, tri_j[valid_mask], raw_val_render[valid_mask]); np.add.at(v_cnt, tri_j[valid_mask], 1)
        np.add.at(v_sum, tri_k[valid_mask], raw_val_render[valid_mask]); np.add.at(v_cnt, tri_k[valid_mask], 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            val_plot = v_sum / v_cnt
            val_plot[v_cnt == 0] = np.nan

        if smooth > 0:
            u_idx = np.concatenate([tri_i, tri_j, tri_k, tri_j, tri_k, tri_i])
            v_idx = np.concatenate([tri_j, tri_k, tri_i, tri_i, tri_j, tri_k])
            for _ in range(int(smooth)):
                valid_v = np.isfinite(val_plot)
                n_sum = np.zeros(len(verts)); n_cnt = np.zeros(len(verts))
                edge_mask = valid_v[v_idx]
                np.add.at(n_sum, u_idx[edge_mask], val_plot[v_idx][edge_mask]); np.add.at(n_cnt, u_idx[edge_mask], 1)
                with np.errstate(invalid='ignore'):
                    avg = n_sum / np.maximum(n_cnt, 1)
                    upd = n_cnt > 0
                    val_plot[upd] = 0.5 * np.nan_to_num(val_plot[upd]) + 0.5 * avg[upd]
        val_plot = _fill_vertex_nans_from_mesh(val_plot, tri_i, tri_j, tri_k, max_iter=8, fallback=float(np.nanmedian(raw_val_render)))
        intensity_mode = "vertex"; flat_shading = False
    else:
        val_plot = raw_val_render; intensity_mode = "cell"; flat_shading = True

    sea_render_on = False
    sea_vals_elem = None
    sea_raw_val = None
    sea_mesh = None
    sea_eid_map = {}
    sea_centroids = None
    sea_ti = None
    sea_glint_now_dynamic = None
    sea_glint_now_for_overlay = None
    sea_tau_bar_now = 1.0
    sea_glint_tau_local = None
    var_label, var_unit = _var_display_meta(var)
    cbar_title = f"{var_label} [{var_unit}]" if var_unit else var_label
    if var_l in ("temp", "temperature", "t"):
        sea_series = G_DATA.sea_temp_values
    elif var_l in ("leave", "leave_radiance", "lleave"):
        sea_series = G_DATA.sea_leave_values
    elif var_l in ("sensor", "sensor_radiance", "lsens"):
        sea_series = G_DATA.sea_sensor_values
    else:
        sea_series = None

    if ("sea" in toggles) and G_DATA.sea_mesh_data is not None and sea_series is not None:
        sea_mesh = G_DATA.sea_mesh_data
        s_verts, s_i, s_j, s_k, s_parent, s_elem_ids, s_centroids = sea_mesh
        sea_centroids = s_centroids

        if G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0:
            if t_now is not None:
                try:
                    ts = int(_v4_time_index(G_DATA.sea_temp_times, [pd.Timestamp(t_now)], mode=G_DATA.v4_time_alignment_mode)[0])
                except Exception as e:
                    if G_DATA.v4_mode == "strict":
                        time_align_warning = f" | TimeAlign=STRICT warning: {type(e).__name__}"
                    ts = int(np.clip(t, 0, sea_series.shape[0] - 1))
            else:
                ts = int(np.clip(t, 0, sea_series.shape[0] - 1))
        else:
            ts = int(np.clip(t, 0, sea_series.shape[0] - 1))

        sea_vals_elem = sea_series[ts, :]
        sea_ti = ts
        try:
            sea_glint_now_dynamic = _compute_sea_glint_frame(sea_ti, uh, uz, uq)
        except Exception:
            sea_glint_now_dynamic = None
        if sea_glint_now_dynamic is not None and len(sea_glint_now_dynamic) == len(s_elem_ids):
            sea_glint_now_for_overlay = np.asarray(sea_glint_now_dynamic, dtype=float)
        elif sea_ti is not None and G_DATA.sea_glint_values is not None and sea_ti < G_DATA.sea_glint_values.shape[0]:
            sea_glint_now_for_overlay = np.asarray(G_DATA.sea_glint_values[sea_ti, :], dtype=float)
        else:
            sea_glint_now_for_overlay = None

        if glint_add_on and var_l in ("leave", "leave_radiance", "lleave", "sensor", "sensor_radiance", "lsens") and sea_glint_now_for_overlay is not None:
            gl = np.asarray(sea_glint_now_for_overlay, dtype=float)
            if np.isfinite(gl).any():
                sea_vals_elem = np.asarray(sea_vals_elem, dtype=float).copy()
                if var_l in ("leave", "leave_radiance", "lleave"):
                    sea_vals_elem += gl
                else:
                    ref_times = G_DATA.sea_temp_times if (G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0) else (
                        active_times if (active_times is not None and len(active_times) > 0) else G_DATA.env_times
                    )
                    t_ref_sea = _time_ref_from_index(sea_ti, ref_times)
                    tau_base_now = _mwir_tau_bar_at_time(t_ref_sea, _get_scheme_mwir("base"))
                    tau_fog_now = _mwir_tau_bar_at_time(t_ref_sea, _get_active_mwir())
                    overlap = np.array([_sea_elem_fog_overlap_weight(sea_ti, i) for i in range(len(gl))], dtype=float)
                    sea_glint_tau_local = (1.0 - overlap) * tau_base_now + overlap * tau_fog_now
                    sea_tau_bar_now = float(np.nanmean(sea_glint_tau_local)) if sea_glint_tau_local.size else float(tau_base_now)
                    sea_vals_elem += sea_glint_tau_local * gl
        sea_eid_map = {int(eid): i for i, eid in enumerate(np.asarray(s_elem_ids).astype(int))}
        s_tri_idx = np.array([sea_eid_map.get(int(eid), -1) for eid in np.asarray(s_parent).astype(int)], dtype=int)
        sea_raw_val = np.full((len(s_tri_idx),), np.nan, dtype=float)
        ok = (s_tri_idx >= 0) & (s_tri_idx < sea_vals_elem.shape[0])
        sea_raw_val[ok] = sea_vals_elem[s_tri_idx[ok]]
        sea_raw_val = _fill_cell_nans_neighbor(sea_raw_val, s_i, s_j, s_k, n_verts=len(s_verts), max_iter=12, fallback=0.0)
        sea_render_on = True

    arr_range = val_plot
    gmin_use, gmax_use = ds.global_min, ds.global_max
    fb_global = None if str(getattr(G_DATA, "v4_mode", "strict")).lower() == "strict" else _ship_feedback_array_for_key(var)
    if fb_global is not None and np.ndim(fb_global) == 2:
        nt_fb = int(min(ds.values.shape[0], fb_global.shape[0]))
        ne_fb = int(min(ds.values.shape[1], fb_global.shape[1]))
        if nt_fb > 0 and ne_fb > 0:
            vv = np.asarray(ds.values[:nt_fb, :ne_fb], dtype=float) + np.asarray(fb_global[:nt_fb, :ne_fb], dtype=float)
            if np.isfinite(vv).any():
                gmin_use = float(np.nanmin(vv))
                gmax_use = float(np.nanmax(vv))
    if ship_glint_add_on and var_l in ("leave", "leave_radiance", "lleave", "sensor", "sensor_radiance", "lsens") and np.isfinite(row_curr).any():
        gmin_use = float(min(gmin_use, np.nanmin(row_curr)))
        gmax_use = float(max(gmax_use, np.nanmax(row_curr)))
    if sea_render_on and sea_raw_val is not None:
        arr_range = np.concatenate([np.ravel(val_plot), np.ravel(sea_raw_val)])
        if var_l in ("temp", "temperature", "t"):
            smin, smax = G_DATA.sea_temp_global
        elif var_l in ("leave", "leave_radiance", "lleave"):
            smin, smax = G_DATA.sea_leave_global
        else:
            smin, smax = G_DATA.sea_sensor_global
        if np.isfinite(smin) and np.isfinite(smax):
            gmin_use = float(min(gmin_use, smin))
            gmax_use = float(max(gmax_use, smax))
    global_true, global_robust, global_source = _compute_active_global_color_range(
        var, sea_on=bool(sea_render_on), robust_q=float(r_q)
    )
    if global_true is None:
        global_true = (gmin_use, gmax_use)
        global_source = "ship+sea" if sea_render_on else "ship"
    else:
        # Preserve existing global-range guards such as current-frame glint extensions.
        global_true = (float(min(global_true[0], gmin_use)), float(max(global_true[1], gmax_use)))
    cmin, cmax, color_range_diag = _color_range_with_diag(
        arr_range,
        r_mode,
        global_true,
        float(r_q),
        m_min,
        m_max,
        unit=_dataset_unit_for_key(var),
        var=var,
        g_robust=global_robust,
        source=global_source if str(r_mode or "").lower().strip() == "auto_global" else "frame",
    )

    dark_mode = ("darkbg" in toggles)
    real_light_on = ("real_light" in toggles)
    scene_profile = build_scene_visual_profile(verts, t, uh, uz, uq, cam=cam, dark_mode=dark_mode, light_profile=light_profile)
    ship_lighting = scene_profile["ship_lighting"] if real_light_on else MESH_LIGHTING_FLAT
    sea_lighting = scene_profile["sea_lighting"] if real_light_on else MESH_LIGHTING_FLAT
    highlight_lighting = scene_profile["highlight_lighting"] if real_light_on else MESH_LIGHTING_FLAT
    light_pos = scene_profile["lightposition"]
    sea_z_offset = 0.0
    if sea_render_on:
        dd = float(max(scene_profile["diag"], 1.0))
        sea_z_offset = -float(np.clip(dd * 1.2e-4, 0.001, dd * 0.004))

    f = go.Figure()

    if sea_render_on:
        s_verts, s_i, s_j, s_k, s_parent, s_elem_ids, s_centroids = sea_mesh
        if decolor_on:
            f.add_trace(go.Mesh3d(
                x=s_verts[:,0], y=s_verts[:,1], z=s_verts[:,2] + sea_z_offset,
                i=s_i, j=s_j, k=s_k,
                color="rgb(152,170,184)",
                showscale=False,
                flatshading=True,
                lighting=sea_lighting,
                lightposition=light_pos,
                hoverinfo="none",
                opacity=0.55 if real_light_on else 0.62,
                name="Sea",
                showlegend=False,
                meta={"component": "sea"},
            ))
        else:
            f.add_trace(go.Mesh3d(
                x=s_verts[:,0], y=s_verts[:,1], z=s_verts[:,2] + sea_z_offset,
                i=s_i, j=s_j, k=s_k,
                intensity=sea_raw_val, intensitymode="cell",
                colorscale=IR_COLOR_SCALES.get(cmap, cmap),
                cmin=cmin, cmax=cmax,
                showscale=False,
                flatshading=True,
                lighting=sea_lighting,
                lightposition=light_pos,
                hoverinfo="none",
                opacity=0.86 if real_light_on else 0.88,
                name="Sea",
                showlegend=False,
                meta={"component": "sea"},
            ))

    if decolor_on:
        f.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=tri_i, j=tri_j, k=tri_k,
            color="rgb(182,182,182)",
            showscale=False,
            flatshading=True,
            lighting=ship_lighting,
            lightposition=light_pos,
            opacity=1.0,
            hoverinfo="none",
            name="Ship",
            meta={"component": "ship"},
        ))
    else:
        f.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=tri_i, j=tri_j, k=tri_k,
            intensity=val_plot,
            intensitymode=intensity_mode,
            colorscale=IR_COLOR_SCALES.get(cmap, cmap),
            cmin=cmin,
            cmax=cmax,
            showscale=True,
            colorbar=dict(
                title=dict(text=cbar_title, side="top"),
                thickness=14,
                len=0.7,
                bgcolor="rgba(245,250,255,0.78)" if not dark_mode else "rgba(20,28,38,0.64)",
                bordercolor="rgba(45,68,94,0.28)",
                borderwidth=1,
            ),
            flatshading=flat_shading,
            lighting=ship_lighting,
            lightposition=light_pos,
            opacity=1.0,
            hoverinfo="none",
            name="Ship",
            meta={"component": "ship"},
        ))

    if "wire" in toggles:
        xe, ye, ze = build_wireframe_edges(tri_i, tri_j, tri_k, verts)
        if decolor_on:
            wire_col = "rgba(210,210,210,0.48)" if dark_mode else "rgba(120,120,120,0.40)"
        else:
            wire_col = "rgba(219,235,252,0.38)" if dark_mode else "rgba(20,40,68,0.28)"
        f.add_trace(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines", line=dict(color=wire_col, width=1.6), hoverinfo="skip", name="Ship wire", meta={"component": "ship"}))

    if show_probes and selected_elem_i is not None:
        try:
            tri_parent_i = np.asarray(tri_parents).astype(int)
            tri_sel = (tri_parent_i == selected_elem_i)
            if np.any(tri_sel):
                f.add_trace(go.Mesh3d(
                    x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                    i=tri_i[tri_sel], j=tri_j[tri_sel], k=tri_k[tri_sel],
                    color="rgb(255,196,64)",
                    opacity=0.72,
                    flatshading=True,
                    lighting=highlight_lighting,
                    lightposition=light_pos,
                    hoverinfo="skip",
                    showscale=False,
                    name="Selected face",
                    showlegend=False,
                    meta={"component": "probe"},
                ))
        except Exception:
            pass

        if sea_render_on:
            try:
                s_verts, s_i, s_j, s_k, s_parent, s_elem_ids, s_centroids = sea_mesh
                s_parent_i = np.asarray(s_parent).astype(int)
                s_sel = (s_parent_i == selected_elem_i)
                if np.any(s_sel):
                    f.add_trace(go.Mesh3d(
                        x=s_verts[:,0], y=s_verts[:,1], z=s_verts[:,2] + sea_z_offset,
                        i=s_i[s_sel], j=s_j[s_sel], k=s_k[s_sel],
                        color="rgb(76,214,255)",
                        opacity=0.78,
                        flatshading=True,
                        lighting=highlight_lighting,
                        lightposition=light_pos,
                        hoverinfo="skip",
                        showscale=False,
                        name="Selected sea face",
                        showlegend=False,
                        meta={"component": "probe"},
                    ))
            except Exception:
                pass

    plume_error = None
    try:
        plume_traces = build_plume_traces(
            verts, elem_ids, centroids,
            t, active_times, G_DATA.env_times, G_DATA.env_df,
            toggles, wind_conv, plume_flip or [],
            cmap=cmap,
            color_mode=("smoke" if decolor_on else (plume_color_mode or "temp")),
            T0_short=float(plume_T0_short) if plume_T0_short is not None else 380.0,
            T0_tall=float(plume_T0_tall) if plume_T0_tall is not None else 480.0,
            tauT=float(plume_tauT) if plume_tauT is not None else 25.0,
            T0_mode=(plume_T0_mode or "fixed"),
            T0_off_short=float(plume_T0_off_short) if plume_T0_off_short is not None else 150.0,
            T0_off_tall=float(plume_T0_off_tall) if plume_T0_off_tall is not None else 200.0,
            spread_short_deg=float(plume_spread_short) if plume_spread_short is not None else 8.0,
            spread_tall_deg=float(plume_spread_tall) if plume_spread_tall is not None else 6.0,
            rmax_short_m=float(plume_rmax_short) if plume_rmax_short is not None else 18.0,
            rmax_tall_m=float(plume_rmax_tall) if plume_rmax_tall is not None else 25.0,
            extent=float(plume_extent) if plume_extent is not None else 1.8,
            temp_ds=_get_active_dataset("temp"),
            k0=float(plume_k0) if plume_k0 is not None else 1.0,
            age_scale=float(plume_age_scale) if plume_age_scale is not None else 1.0,
            density=float(plume_density) if plume_density is not None else 2.0,
            axial_jitter=float(plume_axial_jitter) if plume_axial_jitter is not None else 0.70,
            render_modes=(plume_render or ["multiscale","shell"]),
            shell_style=(plume_shell_style or "soft"),
            ship_var=str(var).lower().strip(),
            mwir=_get_scheme_mwir("base"),
            mwir_base=_get_scheme_mwir("base"),
            mwir_fog=_get_active_mwir(),
            fog_strategy=_get_active_scheme(),
            kappa_short=float(plume_kappa_short) if plume_kappa_short is not None else 0.35,
            kappa_tall=float(plume_kappa_tall) if plume_kappa_tall is not None else 0.18,
            view_alpha_deg=float(plume_view_alpha) if plume_view_alpha is not None else 20.0,
            tau_scale=float(plume_tau_scale) if plume_tau_scale is not None else 1.0,
            plume_cmin=cmin,
            plume_cmax=cmax,
            probes_on=(show_probes and (not decolor_on))
        )
        for tr in plume_traces:
            f.add_trace(tr)
    except Exception as e:
        plume_error = f"Plume error: {type(e).__name__}: {e}"

    if show_probes and centroids is not None and len(centroids) == len(elem_ids):
        temp_now = _elem_vals_for_ship("temp")
        leave_now = _elem_vals_for_ship("leave")
        sensor_now = _elem_vals_for_ship("sensor")
        picker_custom = np.column_stack([
            np.asarray(elem_ids, dtype=float),
            temp_now,
            leave_now,
            sensor_now,
        ])
        f.add_trace(go.Scatter3d(
            x=centroids[:, 0], y=centroids[:, 1], z=centroids[:, 2],
            mode="markers",
            marker=dict(size=3.8, color=("rgba(250,255,255,0.30)" if dark_mode else "rgba(255,255,255,0.22)"), line=dict(width=0)),
            customdata=picker_custom,
            hovertemplate="<b>Ship Elem %{customdata[0]:.0f}</b><br>"
                          "Temp=%{customdata[1]:.3f}<br>"
                          "Leave=%{customdata[2]:.3f}<br>"
                          "Sensor=%{customdata[3]:.3f}<extra></extra>",
            name="Ship elem picker",
            showlegend=False,
            meta={"component": "probe"},
        ))

    if show_probes and sea_render_on and sea_centroids is not None:
        s_verts, s_i, s_j, s_k, s_parent, s_elem_ids, s_centroids = sea_mesh
        sea_temp_now = sea_vals_elem if sea_vals_elem is not None else np.full((len(s_elem_ids),), np.nan, dtype=float)
        if sea_ti is not None and G_DATA.sea_leave_values is not None and sea_ti < G_DATA.sea_leave_values.shape[0]:
            sea_leave_now = G_DATA.sea_leave_values[sea_ti, :]
        else:
            sea_leave_now = np.full((len(s_elem_ids),), np.nan, dtype=float)
        if sea_ti is not None and G_DATA.sea_sensor_values is not None and sea_ti < G_DATA.sea_sensor_values.shape[0]:
            sea_sensor_now = G_DATA.sea_sensor_values[sea_ti, :]
        else:
            sea_sensor_now = np.full((len(s_elem_ids),), np.nan, dtype=float)
        if sea_glint_now_dynamic is not None and len(sea_glint_now_dynamic) == len(s_elem_ids):
            sea_glint_now = np.asarray(sea_glint_now_dynamic, dtype=float)
        elif sea_ti is not None and G_DATA.sea_glint_values is not None and sea_ti < G_DATA.sea_glint_values.shape[0]:
            sea_glint_now = G_DATA.sea_glint_values[sea_ti, :]
        else:
            sea_glint_now = np.full((len(s_elem_ids),), np.nan, dtype=float)
        if glint_add_on:
            if np.isfinite(sea_glint_now).any():
                sea_leave_now = np.asarray(sea_leave_now, dtype=float) + np.asarray(sea_glint_now, dtype=float)
                if sea_glint_tau_local is not None and len(sea_glint_tau_local) == len(sea_glint_now):
                    sea_sensor_now = np.asarray(sea_sensor_now, dtype=float) + np.asarray(sea_glint_tau_local, dtype=float) * np.asarray(sea_glint_now, dtype=float)
                else:
                    sea_sensor_now = np.asarray(sea_sensor_now, dtype=float) + float(sea_tau_bar_now) * np.asarray(sea_glint_now, dtype=float)
        sea_custom = np.column_stack([
            np.asarray(s_elem_ids, dtype=float),
            np.asarray(sea_temp_now, dtype=float),
            np.asarray(sea_leave_now, dtype=float),
            np.asarray(sea_sensor_now, dtype=float),
            np.asarray(sea_glint_now, dtype=float),
        ])
        f.add_trace(go.Scatter3d(
            x=s_centroids[:, 0], y=s_centroids[:, 1], z=s_centroids[:, 2],
            mode="markers",
            marker=dict(size=2.8, color=("rgba(130,232,255,0.34)" if dark_mode else "rgba(120,220,255,0.24)"), line=dict(width=0)),
            customdata=sea_custom,
            hovertemplate="<b>Sea Elem %{customdata[0]:.0f}</b><br>"
                          "Temp=%{customdata[1]:.3f} C<br>"
                          "Leave=%{customdata[2]:.3f}<br>"
                          "Sensor=%{customdata[3]:.3f}<br>"
                          "Glint=%{customdata[4]:.6g}<extra></extra>",
            name="Sea elem picker",
            showlegend=False,
            meta={"component": "probe"},
        ))

    if show_probes and selected_elem_i is not None:
        try:
            if selected_elem_i in eid_map_ship and centroids is not None and len(centroids) == len(elem_ids):
                p = centroids[eid_map_ship[selected_elem_i]]
                f.add_trace(go.Scatter3d(
                    x=[p[0]], y=[p[1]], z=[p[2]],
                    mode="markers+text",
                    marker=dict(size=9.5, color="rgba(255,196,64,0.95)", line=dict(color="rgba(30,30,30,0.95)", width=1.2)),
                    text=[f"Elem {selected_elem_i}"],
                    textposition="top center",
                    textfont=dict(size=11, color="#ffe28a"),
                    hovertemplate="Selected Ship Elem %{text}<extra></extra>",
                    name="Selected Elem",
                    showlegend=False,
                    meta={"component": "probe"},
                ))
            elif sea_render_on and selected_elem_i in sea_eid_map:
                p = sea_centroids[sea_eid_map[selected_elem_i]]
                f.add_trace(go.Scatter3d(
                    x=[p[0]], y=[p[1]], z=[p[2]],
                    mode="markers+text",
                    marker=dict(size=9.2, color="rgba(88,220,255,0.95)", line=dict(color="rgba(20,40,50,0.95)", width=1.2)),
                    text=[f"Sea Elem {selected_elem_i}"],
                    textposition="top center",
                    textfont=dict(size=11, color="#8edfff"),
                    hovertemplate="Selected Sea Elem %{text}<extra></extra>",
                    name="Selected Sea Elem",
                    showlegend=False,
                    meta={"component": "probe"},
                ))
        except Exception:
            pass

    if "uavinfo" in toggles:
        uav, tgt, base, hm, dm, Rm, sc = get_uav_geometry_robust(verts, uh, uz, uq)
        col_los = "#cfd6dd" if decolor_on else "#00AA00"
        col_aux = "#8f969d" if decolor_on else "#333333"
        col_uav = "#f2f2f2" if decolor_on else "blue"
        col_arc = "#d8dde2" if decolor_on else "#dc3545"
        f.add_trace(go.Scatter3d(x=[uav[0],tgt[0]], y=[uav[1],tgt[1]], z=[uav[2],tgt[2]], mode="lines", line=dict(color=col_los, width=6), hoverinfo="skip", name="UAV LOS", meta={"component": "probe"}))
        f.add_trace(go.Scatter3d(x=[uav[0],base[0],tgt[0]], y=[uav[1],base[1],tgt[1]], z=[uav[2],base[2],tgt[2]], mode="lines", line=dict(color=col_aux, width=3), hoverinfo="skip", name="UAV auxiliary", meta={"component": "probe"}))
        f.add_trace(go.Scatter3d(x=[uav[0]], y=[uav[1]], z=[uav[2]], mode="markers", marker=dict(size=12, color=col_uav), hoverinfo="skip", name="UAV marker", meta={"component": "probe"}))
        vec_up, vec_los = np.array([0,0,1]), (tgt-uav)/np.linalg.norm(tgt-uav)
        omega = math.acos(np.clip(np.dot(vec_up, vec_los), -1, 1))
        arc_pts = np.array([uav + (math.sin((1-i/20)*omega)*vec_up + math.sin(i/20*omega)*vec_los)/math.sin(omega)*Rm*0.2*sc for i in range(21)]) if omega>1e-6 else np.array([uav])
        f.add_trace(go.Scatter3d(x=arc_pts[:,0], y=arc_pts[:,1], z=arc_pts[:,2], mode="lines", line=dict(color=col_arc, width=5), hoverinfo="skip", name="UAV arc", meta={"component": "probe"}))
        txt_pos = (uav+tgt)/2
        f.add_trace(go.Scatter3d(x=[txt_pos[0]], y=[txt_pos[1]], z=[txt_pos[2]], mode="text", text=[f"R={Rm:.0f}m<br>h={hm:.0f}m<br>d={dm:.0f}m"], textfont=dict(color=scene_profile["font_color"], size=14), hoverinfo="skip", name="UAV info", meta={"component": "probe"}))

    bg = scene_profile["scene_bg"]
    tc = scene_profile["font_color"]
    scene_camera = cam if isinstance(cam, dict) else make_fixed_observer_camera(verts, uh or 150, uz or 110, uq or "lr")
    f.update_layout(
        scene=dict(
            aspectmode="data",
            bgcolor=bg,
            camera=scene_camera,
            dragmode="orbit",
            xaxis=make_axis_dict("X", "axes" in toggles, unit_label, scene_profile["axis_text_color"], grid_color=scene_profile["grid_color"]),
            yaxis=make_axis_dict("Y", "axes" in toggles, unit_label, scene_profile["axis_text_color"], grid_color=scene_profile["grid_color"]),
            zaxis=make_axis_dict("Z", "axes" in toggles, unit_label, scene_profile["axis_text_color"], grid_color=scene_profile["grid_color"]),
        ),
        paper_bgcolor=scene_profile["paper_bg"],
        font=dict(color=tc, family="IBM Plex Sans, Segoe UI, sans-serif"),
        margin=dict(l=0, r=0, t=0, b=0),
        uirevision=rev,
        annotations=[dict(
            x=0.02,
            y=0.95,
            xref="paper",
            yref="paper",
            text=time_str,
            showarrow=False,
            font=dict(size=14, color=tc, family="Consolas, monospace"),
            bgcolor=scene_profile["annotation_bg"],
            borderpad=5
        )]
    )

    glint_diag_txt = ""
    try:
        if G_DATA.env_df is not None and G_DATA.env_times is not None and len(G_DATA.env_times) > 0:
            ref_times = G_DATA.sea_temp_times if (G_DATA.sea_temp_times is not None and len(G_DATA.sea_temp_times) > 0) else (
                active_times if (active_times is not None and len(active_times) > 0) else G_DATA.env_times
            )
            env_map_diag = _build_time_index_map(G_DATA.env_times, ref_times)
            if env_map_diag.size > 0:
                t_diag = int(np.clip((sea_ti if sea_ti is not None else t), 0, env_map_diag.size - 1))
                env_i_diag = int(env_map_diag[t_diag])
                env_row_diag = G_DATA.env_df.iloc[env_i_diag]
                mesh_ref_diag = np.asarray(G_DATA.mesh_data[0], dtype=float) if G_DATA.mesh_data is not None else np.asarray(G_DATA.sea_mesh_data[0], dtype=float)
                _, _, _, d = _sun_vector_beam_from_env(env_row_diag, mesh_ref_diag, with_diag=True)
                z = d.get("sun_zen", np.nan)
                b = d.get("direct_beam", np.nan)
                gate = bool(d.get("gate_on", False))
                z_txt = f"{float(z):.2f}" if np.isfinite(z) else "N/A"
                b_txt = f"{float(b):.3f}" if np.isfinite(b) else "N/A"
                glint_diag_txt = f" | SunZen={z_txt} deg | DirectBeam={b_txt} W/m^2 | Gate={'ON' if gate else 'OFF'}(physics)"
    except Exception:
        pass

    wake_diag_footer = dict(getattr(G_DATA, "wake_last_diag", {}) or {})
    wake_mix_footer = _safe_float(wake_diag_footer.get("wake_mix_max", 0.0), 0.0)
    wake_hot_footer = _safe_float(wake_diag_footer.get("wake_hot_max", 0.0), 0.0)
    wake_nonzero_footer = _safe_float(wake_diag_footer.get("wake_nonzero_ratio", 0.0), 0.0)
    wake_hint_footer = str(wake_diag_footer.get("visibility_hint") or "").strip()
    footer = (
        f"T={t} | {time_str} | Env={G_DATA.env_filename}"
        f" | Mode={G_DATA.v4_mode.upper()}"
        f" | Builtins={'OK' if bool(G_DATA.v4_paths) and _get_scheme_mwir('base') is not None else 'CHECK'}"
        f" | FogMode={_get_active_scheme().upper()}"
        f" | WetBRDF={'ON' if G_DATA.ship_wet_brdf_enable else 'OFF'}"
        f" | Light={'ENV' if scene_profile['has_env_light'] else 'CAM'}"
        f" | Profile={scene_profile.get('light_profile', 'balanced')}"
        f" | Daylight={scene_profile['daylight']:.2f}"
        f" | Wake(mix x{float(getattr(G_DATA, 'wake_mix_gain_scale', 1.0)):.2f},"
        f" hot x{float(getattr(G_DATA, 'wake_hot_scale', 1.0)):.2f},"
        f" eps d{float(getattr(G_DATA, 'wake_eps_delta', 0.03)):.3f})"
        f" | WakeDiag mix_max={wake_mix_footer:.3f} hot_max={wake_hot_footer:.3f} nonzero={100.0 * wake_nonzero_footer:.2f}%"
        f" | Decolor={'ON' if decolor_on else 'OFF'}"
        f" | SeaGlint={'ON' if glint_add_on else 'OFF'}"
        f" | ShipGlint={'ON' if ship_glint_add_on else 'OFF'}"
        f" | ShipGlintGain={ship_glint_gain:.2f}{glint_diag_txt}"
        f"{time_align_warning}"
    )
    if wake_hint_footer:
        footer += f" | WakeHint={wake_hint_footer}"
    ship_glint_mean = 0.0
    if ship_glint_now is not None:
        try:
            sg = np.asarray(ship_glint_now.get("sensor_overlay" if var_l in ("sensor", "sensor_radiance", "lsens") else "leave_overlay"), dtype=float)
            diag_sg = ship_glint_now.get("diagnostics", {}) or {}
            if ship_glint_add_on and var_l in ("leave", "leave_radiance", "lleave", "sensor", "sensor_radiance", "lsens"):
                ship_glint_mean = float(np.nanmean(ship_glint_gain * sg)) if sg.size else 0.0
            footer += (
                f" | ShipGlint mean={ship_glint_mean:.6g} nonzero={int(diag_sg.get('nonzero', 0))}"
                f" | SCwet={float((G_DATA.wet_brdf_last_diag or {}).get('wetness_mean', 0.0)):.3f}"
            )
        except Exception:
            footer += " | ShipGlint mean=0"
    else:
        footer += " | ShipGlint mean=0"
    sea_glint_mean = 0.0
    if sea_render_on and sea_vals_elem is not None:
        if var_l in ("temp", "temperature", "t"):
            footer += f" | Sea={G_DATA.sea_filename} | SeaTemp mean={float(np.nanmean(sea_vals_elem)):.2f} C"
        elif var_l in ("leave", "leave_radiance", "lleave"):
            footer += f" | Sea={G_DATA.sea_filename} | SeaLeave mean={float(np.nanmean(sea_vals_elem)):.6g}"
        elif var_l in ("sensor", "sensor_radiance", "lsens"):
            footer += f" | Sea={G_DATA.sea_filename} | SeaSensor mean={float(np.nanmean(sea_vals_elem)):.6g}"
        else:
            footer += f" | Sea={G_DATA.sea_filename}"
        if glint_add_on and var_l in ("leave", "leave_radiance", "lleave", "sensor", "sensor_radiance", "lsens"):
            if sea_glint_now_dynamic is not None:
                sea_glint_mean = float(np.nanmean(sea_glint_now_dynamic))
            elif sea_ti is not None and G_DATA.sea_glint_values is not None and sea_ti < G_DATA.sea_glint_values.shape[0]:
                sea_glint_mean = float(np.nanmean(G_DATA.sea_glint_values[sea_ti, :]))
        footer += f" | SeaGlint mean={sea_glint_mean:.6g}"
    else:
        footer += " | SeaGlint mean=0"
    if plume_error:
        footer += " | " + plume_error
    footer += " | " + _format_color_range_footer(color_range_diag)
    if G_DATA.builtin_file_last_diag:
        logicals = []
        for logical_name in ("base.atmos", "adaptive.atmos", "static.atmos", "adaptive.leave", "static.leave"):
            info = G_DATA.builtin_file_last_diag.get(logical_name)
            if info:
                logicals.append(f"{logical_name}:{info.get('resolved_filename')}[{info.get('match_kind')}]")
        if logicals:
            footer += " | Files=" + ",".join(logicals)
    if show_probes and selected_elem_i is not None:
        source = "Ship" if selected_elem_i in eid_map_ship else ("Sea" if selected_elem_i in sea_eid_map else "Unknown")
        footer += f" | Selected Elem={selected_elem_i} ({source})"
    if ship_nan_cells > 0:
        footer += f" | ShipMissingCells={ship_nan_cells} (render-filled)"
    if str((color_range_diag or {}).get("mode", "")).lower().strip() == "manual":
        min_backfill = no_update
        max_backfill = no_update
    else:
        min_backfill = _color_range_backfill_value(cmin, m_min)
        max_backfill = _color_range_backfill_value(cmax, m_max)
    return f, footer, color_range_diag, min_backfill, max_backfill

_v4_load_builtin_dependencies(force=False)

if __name__ == '__main__':
    app.run(host='127.0.1.7', port=8050, debug=False)

