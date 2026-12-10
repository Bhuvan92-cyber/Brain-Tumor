"""Stage 3 & 4 Thesis Pipeline: SynthSeg Atlas Overlap + Artifact-Free 3D Mesh Export.

Implements:
1. Connected-component cleanup (scipy.ndimage.label) to prevent stray voxel spikes.
2. Exact 3D structure overlap (%) and minimum surface distance (mm) via distance_transform_edt.
3. Marching Cubes (skimage) + Taubin smoothing (trimesh) -> compressed .glb export.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import ndimage


def keep_largest_components(mask: np.ndarray, min_voxels: int = 25) -> np.ndarray:
    """Remove stray noise voxels before meshing so triangular spikes cannot form."""
    labeled, num = ndimage.label(mask > 0)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask > 0, labeled, range(1, num + 1))
    clean = np.zeros_like(mask, dtype=bool)
    for idx, sz in enumerate(sizes, start=1):
        if sz >= min_voxels:
            clean |= labeled == idx
    return clean


def compute_structure_involvement(
    tumor_mask: np.ndarray,
    atlas_parcellation: np.ndarray,
    label_names: dict[int, str],
    voxel_spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[dict]:
    """Compute exact 3D voxel overlap (%) and shortest surface distance (mm) per structure."""
    tumor_bin = tumor_mask > 0
    if not np.any(tumor_bin):
        return []

    dist_field = ndimage.distance_transform_edt(~tumor_bin, sampling=voxel_spacing_mm)
    results: list[dict] = []

    for label_id, name in label_names.items():
        struct_bin = atlas_parcellation == label_id
        struct_voxels = int(struct_bin.sum())
        if struct_voxels == 0:
            continue
        inter_voxels = int((tumor_bin & struct_bin).sum())
        overlap_pct = round((inter_voxels / struct_voxels) * 100.0, 2)
        min_dist_mm = round(float(dist_field[struct_bin].min()), 2) if inter_voxels == 0 else 0.0
        results.append(
            {
                "label_id": label_id,
                "structure": name,
                "overlap_pct": overlap_pct,
                "min_distance_mm": min_dist_mm,
            }
        )

    results.sort(key=lambda r: (-r["overlap_pct"], r["min_distance_mm"]))
    return results


def export_smooth_glb(
    masks_by_name: dict[str, np.ndarray],
    output_glb: Path,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Path:
    """Extract smooth, spike-free 3D meshes via Marching Cubes + Taubin smoothing."""
    from skimage.measure import marching_cubes
    import trimesh

    scene = trimesh.Scene()
    for name, raw_mask in masks_by_name.items():
        clean = keep_largest_components(raw_mask)
        if not np.any(clean):
            continue
        smoothed_vol = ndimage.gaussian_filter(clean.astype(np.float32), sigma=1.0)
        verts, faces, _, _ = marching_cubes(smoothed_vol, level=0.5, spacing=spacing)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=10)
        scene.add_geometry(mesh, node_name=name)

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(output_glb))
    return output_glb
