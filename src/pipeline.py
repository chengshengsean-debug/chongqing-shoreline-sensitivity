"""Ecological sensitivity of the Yangtze / Jialing shoreline corridor in Chongqing's main urban area.

A Python re-implementation of an ArcGIS coursework study (AHP-weighted overlay of 7 factors),
extended with (1) a weight-sensitivity Monte Carlo and (2) a direction-corrected scenario.

Run:  python -m src.pipeline            (writes outputs/ and figures/)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import jenkspy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
CRS = "EPSG:4544"  # CGCS2000 / 3-degree Gauss-Kruger CM 105E (the paper used CGCS2000 GK)
RES = 30.0

# Weights from Table 1 of the original paper (AHP). They equal integer ratios 1:2:3:3:15:7:4 over 35.
WEIGHTS = {
    "slope": 0.0286, "elevation": 0.0571, "landuse": 0.0857, "water_dist": 0.0857,
    "ndvi": 0.4286, "erosivity": 0.2000, "geohazard": 0.1143,
}
CLASS_NAMES = ["Not sensitive", "Low", "Moderate", "High", "Extreme"]
CLASS_COLORS = ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]


# ---------------------------------------------------------------- grid helpers
@dataclass
class Grid:
    transform: rasterio.Affine
    width: int
    height: int
    mask: np.ndarray = field(repr=False)          # True inside study area
    segment: np.ndarray = field(repr=False)       # 1 = Jialing, 2 = Yangtze

    @property
    def shape(self):
        return (self.height, self.width)


def make_grid(study: gpd.GeoDataFrame) -> Grid:
    s = study.to_crs(CRS)
    minx, miny, maxx, maxy = s.total_bounds
    minx, miny = np.floor(minx / RES) * RES - RES, np.floor(miny / RES) * RES - RES
    maxx, maxy = np.ceil(maxx / RES) * RES + RES, np.ceil(maxy / RES) * RES + RES
    w, h = int((maxx - minx) / RES), int((maxy - miny) / RES)
    tr = rasterio.transform.from_origin(minx, maxy, RES, RES)
    seg = rasterize(((g, 1 if n == "jialing" else 2) for g, n in zip(s.geometry, s["segment"])),
                    out_shape=(h, w), transform=tr, fill=0, dtype="uint8")
    return Grid(tr, w, h, seg > 0, seg)


def warp(path: Path, grid: Grid, resampling=Resampling.bilinear, dtype="float32") -> np.ndarray:
    with rasterio.open(path) as src:
        dst = np.full(grid.shape, np.nan, dtype=dtype) if dtype.startswith("float") else np.zeros(grid.shape, dtype=dtype)
        reproject(rasterio.band(src, 1), dst, dst_transform=grid.transform, dst_crs=CRS,
                  resampling=resampling, src_nodata=src.nodata, dst_nodata=np.nan if dtype.startswith("float") else 0)
    return dst


def classify(x: np.ndarray, edges: list[float], scores: list[int]) -> np.ndarray:
    """Map values to scores; edges are ascending upper bounds, len(scores) == len(edges) + 1."""
    idx = np.digitize(x, edges, right=False)
    out = np.asarray(scores, dtype="float32")[idx]
    out[np.isnan(x)] = np.nan
    return out


# ---------------------------------------------------------------- factors (Table 1)
def factor_slope(dem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(dem, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return slope, classify(slope, [5, 15, 25, 35], [1, 2, 3, 4, 5])


def factor_elevation(dem):
    return dem, classify(dem, [200, 400, 600, 800], [1, 2, 3, 4, 5])


# CLCD codes: 1 cropland, 2 forest, 3 shrub, 4 grassland, 5 water, 6 snow/ice, 7 barren, 8 impervious, 9 wetland
LANDUSE_SCORE = {1: 3, 2: 4, 3: 4, 4: 3, 5: 5, 6: 1, 7: 1, 8: 1, 9: 5}


def factor_landuse(lu: np.ndarray):
    score = np.full(lu.shape, np.nan, dtype="float32")
    for code, s in LANDUSE_SCORE.items():
        score[lu == code] = s
    return lu, score


def factor_water_distance(water: np.ndarray):
    dist = ndimage.distance_transform_edt(~water) * RES
    score = classify(dist, [1e-6, 30, 80, 200], [5, 4, 3, 2, 1])
    return dist, score


def factor_ndvi(ndvi, direction="paper"):
    # Paper: low NDVI = extreme sensitivity. "corrected": dense vegetation = more sensitive.
    scores = [5, 4, 3, 2, 1] if direction == "paper" else [1, 2, 3, 4, 5]
    return ndvi, classify(ndvi, [0.06, 0.3, 0.45, 0.6], scores)


def rainfall_erosivity(p_mm: np.ndarray) -> np.ndarray:
    """Renard & Freimund (1994) annual-precipitation model, MJ·mm·ha⁻¹·h⁻¹·a⁻¹."""
    return np.where(p_mm <= 850, 0.0483 * p_mm ** 1.61, 587.8 - 1.219 * p_mm + 0.004105 * p_mm ** 2)


def factor_erosivity(r, mask, direction="paper"):
    breaks = jenkspy.jenks_breaks(np.unique(np.round(r[mask & ~np.isnan(r)], 1)), n_classes=5)
    scores = [5, 4, 3, 2, 1] if direction == "paper" else [1, 2, 3, 4, 5]
    return r, classify(r, breaks[1:-1], scores), breaks


def factor_geohazard(grid: Grid, buffers: gpd.GeoDataFrame):
    b = buffers.to_crs(CRS).sort_values("distance", ascending=False)
    ring_score = {50: 5, 100: 5, 200: 4, 500: 3, 1000: 2}
    score = rasterize(((g, ring_score[int(d)]) for g, d in zip(b.geometry, b["distance"])),
                      out_shape=grid.shape, transform=grid.transform, fill=1, dtype="uint8").astype("float32")
    return score, score


# ---------------------------------------------------------------- overlay
def overlay(scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    return sum(scores[k] * (w / total) for k, w in weights.items())


def natural_breaks(values: np.ndarray, n=5, sample=20000, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    v = values[~np.isnan(values)]
    if v.size > sample:
        v = rng.choice(v, sample, replace=False)
    return jenkspy.jenks_breaks(v, n_classes=n)


def to_classes(index: np.ndarray, breaks: list[float]) -> np.ndarray:
    c = np.digitize(index, breaks[1:-1], right=True) + 1
    return np.where(np.isnan(index), 0, c).astype("uint8")


def area_table(classes: np.ndarray, grid: Grid) -> dict:
    px_ha = RES * RES / 1e4
    res = {}
    for seg_id, seg in [(1, "jialing"), (2, "yangtze"), (0, "total")]:
        m = grid.mask if seg_id == 0 else grid.segment == seg_id
        m = m & (classes > 0)
        n = m.sum()
        res[seg] = {CLASS_NAMES[k - 1]: {"ha": round(float((classes[m] == k).sum() * px_ha), 1),
                                         "pct": round(float((classes[m] == k).mean() * 100), 2)} for k in range(1, 6)}
        res[seg]["_total_ha"] = round(float(n * px_ha), 1)
    return res


def monte_carlo(scores, weights, breaks, mask, n=300, concentration=150, seed=42):
    """Perturb AHP weights with a Dirichlet centred on the published weights (~±15 %)."""
    rng = np.random.default_rng(seed)
    keys = list(weights)
    base = np.array([weights[k] for k in keys]) / sum(weights.values())
    S = np.stack([scores[k][mask] for k in keys], axis=1)
    base_cls = np.digitize(S @ base, breaks[1:-1], right=True) + 1
    same = np.zeros(mask.sum(), dtype="float32")
    shares = []
    for _ in range(n):
        w = rng.dirichlet(base * concentration)
        idx = S @ w
        b = jenkspy.jenks_breaks(rng.choice(idx, min(20000, idx.size), replace=False), n_classes=5)
        cls = np.digitize(idx, b[1:-1], right=True) + 1
        same += cls == base_cls
        shares.append(np.bincount(cls, minlength=6)[1:] / cls.size * 100)
    stab = np.full(mask.shape, np.nan, dtype="float32")
    stab[mask] = same / n
    shares = np.array(shares)
    return stab, {"draws": n, "concentration": concentration,
                  "mean_stability": round(float(np.nanmean(stab)), 4),
                  "share_pixels_stable_90pct": round(float(np.nanmean(stab[mask] >= 0.9)), 4),
                  "class_share_p05": np.percentile(shares, 5, axis=0).round(2).tolist(),
                  "class_share_p95": np.percentile(shares, 95, axis=0).round(2).tolist()}


# ---------------------------------------------------------------- figures
def _show(ax, arr, grid, title, cmap, vmin=None, vmax=None, study=None):
    a = np.where(grid.mask, arr, np.nan)
    rows, cols = np.where(grid.mask)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    im = ax.imshow(a[r0:r1 + 1, c0:c1 + 1], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    return im


def plot_factors(scores, grid, path):
    cmap = ListedColormap(CLASS_COLORS)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    titles = {"slope": "Slope", "elevation": "Elevation", "landuse": "Land use", "water_dist": "Distance to water",
              "ndvi": "NDVI (paper direction)", "erosivity": "Rainfall erosivity", "geohazard": "Geohazard proximity"}
    for ax, (k, t) in zip(axes.flat, titles.items()):
        _show(ax, scores[k], grid, f"{t}  (w = {WEIGHTS[k]:.3f})", cmap, 1, 5)
    axes.flat[-1].set_axis_off()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS]
    axes.flat[-1].legend(handles, [f"{i + 1} · {n}" for i, n in enumerate(CLASS_NAMES)], loc="center", frameon=False, title="Score")
    fig.suptitle("Single-factor sensitivity scores · Yangtze & Jialing shoreline, Chongqing main urban area", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_result(classes, grid, title, path):
    cmap = ListedColormap(["#ffffff"] + CLASS_COLORS)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    _show(ax, classes.astype(float), grid, title, cmap, 0, 5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS]
    ax.legend(handles, CLASS_NAMES, loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stability(stab, grid, path):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = _show(ax, stab, grid, "Class stability under ±15 % AHP weight perturbation (share of 300 draws)", "viridis", 0, 1)
    fig.colorbar(im, ax=ax, shrink=.7, label="P(same class as baseline)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare(tables: dict, path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(5)
    wbar = 0.8 / len(tables)
    for i, (name, t) in enumerate(tables.items()):
        ax.bar(x + i * wbar, [t[c] for c in CLASS_NAMES], wbar, label=name)
    ax.set_xticks(x + wbar * (len(tables) - 1) / 2, CLASS_NAMES)
    ax.set_ylabel("% of study area")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(n_draws=300) -> dict:
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    study = gpd.read_file(RAW / "study_area.gpkg")
    grid = make_grid(study)

    dem = warp(RAW / "dem_aster30m.tif", grid)
    lu = warp(RAW / "landuse_clcd30m.tif", grid, Resampling.nearest, "uint8")
    ndvi = warp(RAW / "ndvi_modis500m_2019193.tif", grid)
    precip = warp(RAW / "precip_annual_2017_1km.tif", grid)
    rivers = gpd.read_file(RAW / "rivers.gpkg").to_crs(CRS)
    water = rasterize(((g, 1) for g in rivers.geometry), out_shape=grid.shape, transform=grid.transform, fill=0).astype(bool) | (lu == 5)
    hazard = gpd.read_file(RAW / "geohazard_buffers.gpkg")

    raw, scores = {}, {}
    raw["slope"], scores["slope"] = factor_slope(dem)
    raw["elevation"], scores["elevation"] = factor_elevation(dem)
    raw["landuse"], scores["landuse"] = factor_landuse(lu)
    raw["water_dist"], scores["water_dist"] = factor_water_distance(water)
    raw["ndvi"], scores["ndvi"] = factor_ndvi(ndvi, "paper")
    r = rainfall_erosivity(precip)
    raw["erosivity"], scores["erosivity"], ero_breaks = factor_erosivity(r, grid.mask, "paper")
    raw["geohazard"], scores["geohazard"] = factor_geohazard(grid, hazard)

    valid = grid.mask & np.all([~np.isnan(scores[k]) for k in scores], axis=0)
    for k in scores:
        scores[k] = np.where(valid, scores[k], np.nan)
    grid.mask = valid

    # A · faithful reproduction
    idx_a = overlay(scores, WEIGHTS)
    br_a = natural_breaks(idx_a[valid])
    cls_a = to_classes(np.where(valid, idx_a, np.nan), br_a)
    tab_a = area_table(cls_a, grid)

    # B · direction-corrected scenario (dense vegetation and high erosivity = more sensitive)
    sc_b = dict(scores)
    sc_b["ndvi"] = np.where(valid, factor_ndvi(ndvi, "corrected")[1], np.nan)
    sc_b["erosivity"] = np.where(valid, factor_erosivity(r, valid, "corrected")[1], np.nan)
    idx_b = overlay(sc_b, WEIGHTS)
    br_b = natural_breaks(idx_b[valid])
    cls_b = to_classes(np.where(valid, idx_b, np.nan), br_b)
    tab_b = area_table(cls_b, grid)
    agree = float((cls_a[valid] == cls_b[valid]).mean())

    # C · weight-sensitivity Monte Carlo on scenario A
    stab, mc = monte_carlo(scores, WEIGHTS, br_a, valid, n=n_draws)

    factor_stats = {k: {"mean_score": round(float(np.nanmean(scores[k])), 3),
                        "share_score_ge4": round(float(np.nanmean(scores[k][valid] >= 4)), 4)} for k in scores}
    paper_total = {"Not sensitive": 22.23, "Low": 17.70, "Moderate": 17.61, "High": 20.28, "Extreme": 22.17}
    result = {
        "grid": {"crs": CRS, "res_m": RES, "pixels": int(valid.sum()), "area_ha": round(float(valid.sum() * RES * RES / 1e4), 1)},
        "weights": WEIGHTS, "erosivity_breaks": [round(float(b), 1) for b in ero_breaks],
        "scenario_A_paper": {"breaks": [round(float(b), 4) for b in br_a], "areas": tab_a},
        "scenario_B_corrected": {"breaks": [round(float(b), 4) for b in br_b], "areas": tab_b},
        "A_vs_B_pixel_agreement": round(agree, 4),
        "monte_carlo": mc, "factor_stats": factor_stats,
        "paper_reported_total_pct": paper_total,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float))

    plot_factors(scores, grid, FIG / "01_factor_scores.png")
    plot_result(cls_a, grid, "Scenario A · reproduction of the published AHP overlay", FIG / "02_sensitivity_paper.png")
    plot_result(cls_b, grid, "Scenario B · NDVI & erosivity directions corrected", FIG / "03_sensitivity_corrected.png")
    plot_stability(stab, grid, FIG / "04_weight_stability.png")
    plot_compare({"Paper (ArcGIS, 2024)": paper_total,
                  "A · Python reproduction": {c: tab_a["total"][c]["pct"] for c in CLASS_NAMES},
                  "B · direction-corrected": {c: tab_b["total"][c]["pct"] for c in CLASS_NAMES}}, FIG / "05_class_shares.png")
    with rasterio.open(OUT / "sensitivity_scenarioA.tif", "w", driver="GTiff", height=grid.height, width=grid.width, count=1,
                       dtype="uint8", crs=CRS, transform=grid.transform, nodata=0, compress="deflate") as d:
        d.write(cls_a, 1)
    return result


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: res[k] for k in ["grid", "A_vs_B_pixel_agreement", "monte_carlo", "erosivity_breaks"]}, indent=2, default=float))
    for s in ["scenario_A_paper", "scenario_B_corrected"]:
        print(s, {c: v["pct"] for c, v in res[s]["areas"]["total"].items() if not c.startswith("_")})
