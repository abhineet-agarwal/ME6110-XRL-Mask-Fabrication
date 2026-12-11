"""
Example 06: 2-D Aerial Image Simulation
========================================

Demonstrates the 2-D extension of the XRL aerial image simulator.
Four-panel figure showing:

  1. 2-D mask transmission at gap=0 (sharp rectangular feature pattern)
  2. 2-D aerial image at gap=10 µm (corner rounding from Fresnel diffraction)
  3. 1-D central slice comparison — 2-D row vs 1-D compute_aerial_image
  4. Corner detail zoom — 0.8×0.8 µm inset around one feature corner

Prints: contrast, corner-rounding metric.

Author: Abhineet Agarwal
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from xrl import XRayMask, AerialImageSimulator
from xrl.resist import ResistExposureModel, REFERENCE_FLUX
from xrl.materials import RESISTS
from xrl.plotting import plot_aerial_image_2d

# ------------------------------------------------------------------
# Simulation parameters
# ------------------------------------------------------------------
ENERGY_KEV = 1.5
GAP_UM = 10.0
FEATURE_SIZE = 0.5   # µm
PITCH = 1.0          # µm
X_RANGE = 3.0        # µm  (covers 3 periods)
Y_RANGE = 3.0        # µm

RESOLUTION = 400     # pixels per dimension (balanced speed / detail)

# ------------------------------------------------------------------
# Build mask and simulator
# ------------------------------------------------------------------
mask = XRayMask(
    absorber_material='Ta',
    absorber_thickness=0.5,
    membrane_material='Si3N4',
    membrane_thickness=2.0,
    feature_size=FEATURE_SIZE,
    pitch=PITCH,
)

sim_gap = AerialImageSimulator(mask, gap=GAP_UM)
sim_contact = AerialImageSimulator(mask, gap=0.0)

# ------------------------------------------------------------------
# Compute images
# ------------------------------------------------------------------
print("Computing 2-D mask transmission (gap=0)...")
x, y, T_mask = sim_contact.compute_aerial_image_2d(
    ENERGY_KEV,
    x_range=X_RANGE, y_range=Y_RANGE,
    resolution_x=RESOLUTION, resolution_y=RESOLUTION,
)

print(f"Computing 2-D aerial image at gap={GAP_UM} µm...")
x, y, I_2d = sim_gap.compute_aerial_image_2d(
    ENERGY_KEV,
    x_range=X_RANGE, y_range=Y_RANGE,
    resolution_x=RESOLUTION, resolution_y=RESOLUTION,
)

# Normalise to open-area peak of T_mask for fair comparison
open_peak = float(np.max(T_mask))
T_norm = T_mask / open_peak
I_norm = I_2d / open_peak

# 1-D reference (central row of 2-D image)
mid_row = RESOLUTION // 2
slice_2d = I_norm[mid_row, :]

# 1-D from dedicated compute_aerial_image (same x-range, resolution)
x_1d, I_1d = sim_gap.compute_aerial_image(
    ENERGY_KEV, x_range=X_RANGE, resolution=RESOLUTION
)
I_1d_norm = I_1d / float(np.max(T_mask))

# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
contrast_2d = sim_gap.calculate_contrast_2d(I_2d)

# Corner-rounding metric: intensity at feature corner / open-area peak
# Feature corner at (x, y) ≈ (feature_size/2, feature_size/2) from
# the nearest absorber edge, i.e. (feature_size, feature_size) in mask
# coordinates.  We sample the corner and the open-area centre.
dx = x[1] - x[0]
dy = y[1] - y[0]
# Find index closest to (feature_size, feature_size) in array coords
# Array extent is [-X_RANGE/2, X_RANGE/2]; origin offset in modulo pattern
# Use a corner near (0, 0) in the image which is a feature corner edge
corner_x_idx = int((FEATURE_SIZE - (-X_RANGE / 2)) / dx) % RESOLUTION
corner_y_idx = int((FEATURE_SIZE - (-Y_RANGE / 2)) / dy) % RESOLUTION
I_corner = float(I_norm[corner_y_idx, corner_x_idx])

# Open-area centre: pitch/2 offset from any absorber edge
open_x_idx = int((FEATURE_SIZE + PITCH / 2 - (-X_RANGE / 2)) / dx) % RESOLUTION
open_y_idx = int((FEATURE_SIZE + PITCH / 2 - (-Y_RANGE / 2)) / dy) % RESOLUTION
I_open = float(I_norm[open_y_idx, open_x_idx])

corner_ratio = I_corner / I_open if I_open > 0 else float('nan')

print(f"\n  2-D Michelson contrast   : {contrast_2d:.3f}")
print(f"  Corner intensity ratio   : {corner_ratio:.3f}  (1=no rounding, <1=rounded)")
print(f"  (open-area intensity     : {I_open:.3f})")

# ------------------------------------------------------------------
# Four-panel figure
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle(
    f'2-D XRL Aerial Image  |  E={ENERGY_KEV} keV, gap={GAP_UM} µm, '
    f'Ta {mask.absorber_thickness} µm / Si₃N₄ {mask.membrane_thickness} µm',
    fontsize=13, fontweight='bold',
)

# --- Panel 1: mask transmission (gap=0) -------------------------
ax1 = axes[0, 0]
im1 = ax1.imshow(
    T_norm,
    extent=[x[0], x[-1], y[0], y[-1]],
    origin='lower', aspect='equal', cmap='gray', vmin=0, vmax=1,
)
ax1.set_title('(a) Mask Transmission  [gap = 0]', fontsize=11)
ax1.set_xlabel('x (µm)'); ax1.set_ylabel('y (µm)')
fig.colorbar(im1, ax=ax1, label='Normalised transmission')

# --- Panel 2: aerial image (gap=10 µm) --------------------------
ax2 = axes[0, 1]
im2 = ax2.imshow(
    I_norm,
    extent=[x[0], x[-1], y[0], y[-1]],
    origin='lower', aspect='equal', cmap='hot', vmin=0,
)
ax2.set_title(f'(b) Aerial Image  [gap = {GAP_UM} µm]', fontsize=11)
ax2.set_xlabel('x (µm)'); ax2.set_ylabel('y (µm)')
fig.colorbar(im2, ax=ax2, label='Normalised intensity')

# Mark zoom region for panel 4
zoom_cx, zoom_cy = float(FEATURE_SIZE), float(FEATURE_SIZE)
zoom_half = 0.4
rect = patches.Rectangle(
    (zoom_cx - zoom_half, zoom_cy - zoom_half), 2 * zoom_half, 2 * zoom_half,
    linewidth=1.5, edgecolor='cyan', facecolor='none', linestyle='--',
)
ax2.add_patch(rect)
ax2.text(zoom_cx - zoom_half, zoom_cy + zoom_half + 0.05, 'Panel (d)',
         color='cyan', fontsize=8)

# --- Panel 3: 1-D slice comparison ------------------------------
ax3 = axes[1, 0]
ax3.plot(x_1d, I_1d_norm, 'b-', linewidth=2, label='1-D compute_aerial_image')
ax3.plot(x, slice_2d, 'r--', linewidth=1.5, label='2-D central row slice')
ax3.set_xlabel('x (µm)'); ax3.set_ylabel('Normalised intensity')
ax3.set_title('(c) 1-D Slice Comparison  [central row]', fontsize=11)
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)
ax3.set_xlim(x[0], x[-1])

# --- Panel 4: corner detail zoom --------------------------------
ax4 = axes[1, 1]
# Crop the 2-D image to the zoom region
ix_lo = int((zoom_cx - zoom_half - x[0]) / dx)
ix_hi = int((zoom_cx + zoom_half - x[0]) / dx)
iy_lo = int((zoom_cy - zoom_half - y[0]) / dy)
iy_hi = int((zoom_cy + zoom_half - y[0]) / dy)

ix_lo = max(ix_lo, 0); ix_hi = min(ix_hi, RESOLUTION)
iy_lo = max(iy_lo, 0); iy_hi = min(iy_hi, RESOLUTION)

I_zoom = I_norm[iy_lo:iy_hi, ix_lo:ix_hi]
x_zoom = x[ix_lo:ix_hi]
y_zoom = y[iy_lo:iy_hi]

if I_zoom.size > 0:
    im4 = ax4.imshow(
        I_zoom,
        extent=[x_zoom[0], x_zoom[-1], y_zoom[0], y_zoom[-1]],
        origin='lower', aspect='equal', cmap='hot',
    )
    fig.colorbar(im4, ax=ax4, label='Normalised intensity')
else:
    ax4.text(0.5, 0.5, 'Zoom region outside image', ha='center',
             va='center', transform=ax4.transAxes)

ax4.set_title(f'(d) Corner Detail Zoom  [{2*zoom_half:.1f}×{2*zoom_half:.1f} µm]', fontsize=11)
ax4.set_xlabel('x (µm)'); ax4.set_ylabel('y (µm)')

fig.tight_layout()
outfile = 'examples/06_2d_aerial_image.png'
fig.savefig(outfile, dpi=150, bbox_inches='tight')
print(f"\nFigure saved to: {outfile}")
plt.show()
