"""End-to-end example on the IMEM2 test file (run from the repository root):

    python examples/basic_workflow.py [path/to/file.sei]

Reads a .sei file, queries flux, re-bins, rotates, samples impacts and applies
isotropic focusing, printing what each step does. Outputs go to examples/out/.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stenvi_toolkit.sei_io import read_sei, write_sei
from stenvi_toolkit.flux import integrate, integrate_with_error, differential, rebin_axis
from stenvi_toolkit.grids import RectGrid, IglooGrid, rebin_angular
from stenvi_toolkit.selection import select
from stenvi_toolkit.frames import rotate, frame_matrix
from stenvi_toolkit.sampling import FlatPlate, Sphere, expected_counts, sample_impacts, mission_years
from stenvi_toolkit.gravity_focus import apply_isotropic_focusing

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "test" / "sun_stenvi_2025-1T_2025-2T.sei"
out = ROOT / "examples" / "out"
out.mkdir(exist_ok=True)

data = read_sei(src)
print(f"{src.name}: shape {data.flux.shape}, total flux {data.total():.4g} 1/(m^2 yr)")

# 1. flux between arbitrary limits (limits may fall inside bins)
print("flux 11.2-30 km/s     :", integrate(data, vel=(11.2, 30.0)))
best, uni, err = integrate_with_error(data, vel=(11.2, 30.0))
print(f"  pchip {best:.4g} vs uniform {uni:.4g} -> interpolation uncertainty {err:.2g}")
print("flux d >= 100 um      :", integrate(data, dia=(1e-4, None)))

# 2. differential (per sr, per km/s, per log10 m, per g/cm^3) representation
dens, units = differential(data)
print("max differential flux :", np.nanmax(dens), units)

# 3. directional selection combined with property limits
sel = select(data, cone=((0.0, 0.0), 30.0), vel=(11.0, 40.0), mass=(1e-6, None))
print("cone 30 deg @ (0,0), 11-40 km/s, m >= 1 ug:", sel.total())

# 4. angular rebinning (exact overlap and PCHIP) and an igloo grid
fine = rebin_angular(data, RectGrid.regular(72, 36), method="pchip")
write_sei(fine, out / "rebinned_5deg.sei")
igloo = rebin_angular(data, IglooGrid.equal_area(15.0))
print(f"igloo grid: {igloo.grid.n} cells, total {igloo.total():.6g}")
v2 = rebin_axis(data, "vel", np.arange(0, 101, 2.0))
print("velocity re-binned to 2 km/s:", v2.total())

# 5. rotation equatorial -> ecliptic J2000 (assumes the file is in EQJ2000: example only)
ecl = rotate(data, frame_matrix("EQJ2000", "ECLJ2000"))
print(ecl.history[-1])
write_sei(ecl, out / "rotated_ecliptic.sei")

# 6. impacts on a 1 m^2 plate facing +x and on a sphere
plate = FlatPlate(normal=(1, 0, 0), area=1.0)
T = mission_years(data)
print(f"plate: {expected_counts(data, plate, T):.4g} impacts in {T:.4g} yr; "
      f"sphere r=0.5 m: {expected_counts(data, Sphere(0.5), T):.4g}")
hits = sample_impacts(data, plate, 1000, rng=1)
print("mean impact speed on the plate:", np.average(hits["vel"]), "km/s")

# 7. isotropic gravitational focusing (ONLY for unfocused, planet-relative input!)
foc = apply_isotropic_focusing(data, r_km=6778.0, R_block=6471.0)
print(foc.history[-1])
