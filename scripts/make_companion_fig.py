import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np

# Ephemeris for TIC 354032501.02
TIC_ID = 354032501
PERIOD = 1.627028
T0_BTJD = 3352.415907
DUR_HR = 2.0
DEPTH_PPM = 5908.6

# 1. Fetch & detrend Sector 75 SPOC 2-min light curve
sr = lk.search_lightcurve(f"TIC {TIC_ID}", mission="TESS", author="SPOC", sector=75, exptime=120)
lc = sr.download()
lc = lc.remove_nans()

# Trim 1.5 d from orbit edges & mask flares
t = np.asarray(lc.time.value, dtype=float)
raw_flux = np.asarray(lc.flux.value, dtype=float)
flux = raw_flux / np.nanmedian(raw_flux)
cx = (np.asarray(lc["mom_centr1"].value, dtype=float) - np.nanmedian(lc["mom_centr1"].value)) * 21.0
cy = (np.asarray(lc["mom_centr2"].value, dtype=float) - np.nanmedian(lc["mom_centr2"].value)) * 21.0


# Split at downlink gap (> 1.0 d) and trim 1.5 d edges
gap_idx = np.where(np.diff(t) > 1.0)[0]
keep = np.zeros(len(t), dtype=bool)
splits = np.split(np.arange(len(t)), gap_idx + 1)
for seg in splits:
    if len(seg) > 0:
        t_seg = t[seg]
        trim = min(1.5, 0.25 * (t_seg[-1] - t_seg[0]))
        keep[seg] = (t_seg >= t_seg[0] + trim) & (t_seg <= t_seg[-1] - trim)

t, flux, cx, cy = t[keep], flux[keep], cx[keep], cy[keep]

# Out-of-transit running median detrending (1.0 d window)
phase_days = ((t - T0_BTJD + 0.5 * PERIOD) % PERIOD) - 0.5 * PERIOD
in_transit = np.abs(phase_days) <= (0.5 * DUR_HR / 24.0)
oot_flux = np.where(in_transit, np.nan, flux)

trend = np.ones_like(flux)
for i, ti in enumerate(t):
    win = np.abs(t - ti) <= 0.5
    if np.any(np.isfinite(oot_flux[win])):
        trend[i] = np.nanmedian(oot_flux[win])
detr_flux_ppm = (flux / trend - 1.0) * 1e6

# Secondary phase around phi = 0.5
sec_phase_days = ((t - T0_BTJD) % PERIOD) - 0.5 * PERIOD

# 2. Build 2-panel publication figure
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.1})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

# --- Panel A: Zoomed Primary Transit vs. Secondary Eclipse Window ---
zoom_hr = 6.0
p_hr = phase_days * 24.0
s_hr = sec_phase_days * 24.0

m_prim = np.abs(p_hr) <= zoom_hr
m_sec = np.abs(s_hr) <= zoom_hr

ax1.scatter(p_hr[m_prim], detr_flux_ppm[m_prim], s=6, color="#94a3b8", alpha=0.35, label="Unbinned 2-min cadences")

# 15-minute bins for primary and secondary
bins = np.arange(-zoom_hr, zoom_hr + 0.25, 0.25)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
prim_means, prim_errs, sec_means, sec_errs = [], [], [], []
for b0, b1 in zip(bins[:-1], bins[1:]):
    vp = detr_flux_ppm[(p_hr >= b0) & (p_hr < b1)]
    vs = detr_flux_ppm[(s_hr >= b0) & (s_hr < b1)]
    prim_means.append(np.nanmean(vp) if len(vp) else np.nan)
    prim_errs.append(np.nanstd(vp) / np.sqrt(len(vp)) if len(vp) > 1 else np.nan)
    sec_means.append(np.nanmean(vs) if len(vs) else np.nan)
    sec_errs.append(np.nanstd(vs) / np.sqrt(len(vs)) if len(vs) > 1 else np.nan)

prim_means = np.asarray(prim_means, dtype=float)
prim_errs = np.asarray(prim_errs, dtype=float)
sec_means = np.asarray(sec_means, dtype=float)
sec_errs = np.asarray(sec_errs, dtype=float)

ax1.errorbar(bin_centers, prim_means, yerr=prim_errs, fmt="o", ms=5, color="#1d4ed8", elinewidth=1.2, capsize=2, label="Primary transit (15-min bins)")
ax1.errorbar(bin_centers, sec_means, yerr=sec_errs, fmt="s", ms=4.5, color="#d97706", alpha=0.85, elinewidth=1.0, capsize=2, label="Secondary window φ=0.5 (15-min bins)")

# Box transit model overlay
t_grid = np.linspace(-zoom_hr, zoom_hr, 500)
box_model = np.where(np.abs(t_grid) <= 0.5 * DUR_HR, -DEPTH_PPM, 0.0)
ax1.plot(t_grid, box_model, color="#111827", lw=1.8, linestyle="--", label=f"Box model (−{DEPTH_PPM:.0f} ppm, {DUR_HR:.1f} hr)")
ax1.axhline(0, color="#64748b", lw=0.8, linestyle=":")
ax1.axvspan(-0.5 * DUR_HR, 0.5 * DUR_HR, color="#dbeafe", alpha=0.45, zorder=0)

ax1.set_xlim(-zoom_hr, zoom_hr)
ax1.set_xlabel("Time from Mid-Transit / Mid-Eclipse (hours)")
ax1.set_ylabel("Relative Flux (ppm)")
ax1.set_title("(a) Zoomed Phase-Folded Transit & Secondary Check")
ax1.legend(loc="lower left", fontsize=8.2, frameon=True)

# --- Panel B: In-Transit vs. Out-of-Transit Centroid Stability ---
# Subtract local out-of-transit baseline per transit epoch so Orbit 1 & Orbit 2 align
cx_rel = np.full_like(cx, np.nan)
cy_rel = np.full_like(cy, np.nan)
n_epochs = np.round((t - T0_BTJD) / PERIOD).astype(int)

for ep in np.unique(n_epochs):
    m_ep = np.abs(t - (T0_BTJD + ep * PERIOD)) <= (2.5 * DUR_HR / 24.0)
    m_ep_oot = m_ep & (~in_transit)
    if np.any(m_ep_oot):
        cx_rel[m_ep] = cx[m_ep] - np.nanmedian(cx[m_ep_oot])
        cy_rel[m_ep] = cy[m_ep] - np.nanmedian(cy[m_ep_oot])

local_oot = (~in_transit) & np.isfinite(cx_rel)
local_in = in_transit & np.isfinite(cx_rel)

ax2.scatter(cx_rel[local_oot], cy_rel[local_oot], s=10, color="#94a3b8", alpha=0.45, label=f"Out-of-transit (N={np.sum(local_oot)})")
ax2.scatter(cx_rel[local_in], cy_rel[local_in], s=18, color="#dc2626", alpha=0.75, label=f"In-transit (N={np.sum(local_in)})")

med_oot_x, med_oot_y = np.nanmedian(cx_rel[local_oot]), np.nanmedian(cy_rel[local_oot])
med_in_x, med_in_y = np.nanmedian(cx_rel[local_in]), np.nanmedian(cy_rel[local_in])
shift_arcsec = np.hypot(med_in_x - med_oot_x, med_in_y - med_oot_y)

ax2.scatter([med_oot_x], [med_oot_y], s=130, marker="*", color="#1e293b", zorder=5, label="Median OOT centroid")
ax2.scatter([med_in_x], [med_in_y], s=130, marker="*", color="#facc15", edgecolor="#1e293b", lw=1.0, zorder=6, label=f"Median In-Transit (Δr = {shift_arcsec:.3f}\")")

# 2.0 arcsec vetting threshold circle
theta = np.linspace(0, 2 * np.pi, 200)
ax2.plot(med_oot_x + 2.0 * np.cos(theta), med_oot_y + 2.0 * np.sin(theta), color="#0f766e", lw=1.3, linestyle="--", label="Vetting limit (2.0\" radius)")

ax2.set_xlim(-2.6, 2.6)
ax2.set_ylim(-2.6, 2.6)
ax2.set_aspect("equal", adjustable="box")
ax2.set_xlabel("Relative Column Offset ΔX (arcsec)")
ax2.set_ylabel("Relative Row Offset ΔY (arcsec)")
ax2.set_title("(b) SPOC Photocenter Localization")
ax2.legend(loc="upper right", fontsize=8.2, frameon=True)


plt.tight_layout()
plt.savefig("docs/images/TIC354032501_companion.png", dpi=300)
print(f"Saved docs/images/TIC354032501_companion.png (measured centroid shift = {shift_arcsec:.3f}\")")
