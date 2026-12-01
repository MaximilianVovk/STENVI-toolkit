# STENVI-toolkit conventions

This page sets out how the toolkit reads a STENVI `.sei` file. Each statement is marked:

- **[spec]**: stated in IADC-23-03 Rev. 1.0.
- **[verified]**: checked numerically on the IMEM2 test files in `test/`.
- **[toolkit]**: a choice made by the toolkit and applied everywhere.
- **[open]**: not settled by the specification or by the data. These conventions are exposed as parameters, never assumed silently.

## 1. What a `DISTSET` value is

| Statement | Status |
| --- | --- |
| Each `DISTSET` row gives the flux contribution of one six-dimensional bin (azimuth, elevation, velocity, diameter, argument of true latitude, density). | [spec] |
| The flux is a **cross-sectional** flux in 1/(m² yr). This is the number of particles crossing a unit area held perpendicular to their direction. | [spec] |
| Values are **bin-integrated totals**, not densities per degree, km/s, sr or log d. IMEM2 writes `# Flux is the total flux in each bin.` | [spec] + IMEM2 comment |
| Totals are additive in angle. The 5° IMEM2 file (`sunoriented.sei`), summed into 10° bins, reproduces the 10° file (`sunoriented_nozeroes.sei`) to 2·10⁻⁵ relative, which is the 5-digit print limit. | [verified] |
| Values are **not cumulative** in diameter. This is assumed from the IMEM2 "total flux in each bin" comment and has not been checked independently. | [toolkit] |
| Rows that are missing have **zero** flux. The standard writes only rows with flux > 0. | [spec] |
| IMEM2 adds `# CAUTION! Non-standard units [1/m^2/year]`. Flux values are never converted. | IMEM2 comment |

The derived quantities are as follows:

- **Total flux**: the sum of all bins. `SeiData.total()`.
- **Bin-average differential flux**: the total divided by the bin measure. `flux.differential()`. The measures are:
  - solid angle in sr (exact, see §3);
  - Δv in km/s;
  - Δlog₁₀ d, or Δd in m;
  - Δρ in g/cm³.

  Zero-width bins, such as `DISTDEN 2.8 2.8` in the specification example, are point masses. Their density is undefined (NaN).
- **Cumulative flux** C(x) along an axis: `flux.cumulative()`.

## 2. Bin edges and bin centres

- The `DIST*` lines give the bin edges and are authoritative. The `AZIMUTH`/`VELOCITY`/… summary cards are only summaries. [toolkit]
- Bins are stored in **physical order**, sorted by their edges, not in the order of the `DIST*` lines. The original 1-based numbers are kept in `SeiData.ids`. [toolkit]
- Bin centres, used only for plotting or for representative values, are:
  - arithmetic for velocity, density and latitude;
  - geometric √(d_lo·d_hi) for diameter;
  - the equal-area mid-point arcsin(½(sin e_lo + sin e_hi)) for elevation. [toolkit]
- On writing, edges keep the classic 3-digit layout when that is exact. Otherwise they get up to 7 significant digits, so that grids such as 2.5° or 3.162·10⁻⁶ m survive a round trip; `sei_formatfix` and `zero_mass` apply the same rule. Flux keeps the standard `0.dddddE±xx` format, which has 5 significant digits. [toolkit]

## 3. Directions

The internal convention is right-handed. A direction (az, el) in degrees is the unit vector

```
u = (cos el · cos az,  cos el · sin az,  sin el)
```

Azimuth runs from +x towards +y (counter-clockwise seen from +z). Elevation is measured from the x–y plane towards +z, in [−90°, 90°]. [toolkit]

The solid angle of a bin is exact: Ω = Δaz[rad] · (sin el_hi − sin el_lo). [toolkit]

| Question | Status |
| --- | --- |
| Elevation of the IMEM2 `sunoriented` and `ecliptic` files is the same quantity, with the same sign. Their elevation marginals agree to 5 digits even though they are not symmetric. | [verified] |
| Reference plane of the elevation. `coordinate_system.png` draws the ecliptic, but it shows how a surface normal is defined, not the `.sei` axes. | **[open]** (ecliptic likely) |
| Origin of azimuth (Sun direction? vernal equinox?) and its sense (towards +y or clockwise). | **[open]** |
| Whether u is the **radiant** (where particles come from) or the **travel** direction. The STENVI card titles say "Impact Azimuth/Declination", which does not decide this. | **[open]** |

The toolkit assumes **radiant** and **counter-clockwise** by default. This matters for `sampling` (projected area max(0, n·u)) and `gravity_focus`. A file with another convention is converted explicitly:

```python
from stenvi_toolkit.frames import AngularConvention, convert_convention
file_conv = AngularConvention(az_offset_deg=0, az_sense=-1, direction="travel")
data_internal = convert_convention(data, file_conv, AngularConvention())
```

A convention change with `az_sense = -1` is a reflection and changes handedness. `frames.check_rotation` refuses improper matrices (det = −1) unless `allow_improper=True` is given. A plain matrix is never allowed to hide a convention change.

## 4. Frames

- Matrices transform vector *components*: `u_dst = R @ u_src`. This is passive, and is the same convention as SPICE `pxform`. [toolkit]
- Equatorial J2000 → ecliptic J2000 is a rotation about +x by the IAU 1976 obliquity 84381.448″ = 23.4392911°. This is the SPICE `ECLIPJ2000` definition, checked against `spiceypy.pxform` to 10⁻¹². [verified]
- Local and orbital frames (Sun-oriented, LVLH, instrument) need orbit state and attitude. They are built explicitly with `frame_from_vectors`, `lvlh_matrix` or `spice.frame_matrix`. `frame_matrix("EQJ2000", "LVLH")` raises an error rather than guessing. [toolkit]
- The argument-of-true-latitude axis (`LATITUDE`) is passed through unchanged. If the attitude changes along the orbit, give one matrix per LAT bin (an `R` of shape `(n_lat, 3, 3)`). [toolkit]

## 5. Inside a bin, and outside the data

There are two models inside a bin, applied cell by cell along one axis so that the joint distribution of every other axis is kept [toolkit]:

- `uniform`: flux uniform in the axis coordinate, so C(x) is piecewise linear.
- `pchip`: monotone cubic (Fritsch–Carlson) interpolation of C(x) at the bin edges. It never produces negative flux and reproduces every whole-bin total exactly.

The interpolation coordinates are:

- linear for azimuth, velocity, density and latitude;
- log₁₀ d for diameter;
- sin(el) for elevation.

When `method=None`, the default is `pchip` for azimuth, elevation and velocity and `uniform` for the other axes. This comes from a refinement test (`tests/test_flux.py`, `tests/test_grids.py`): coarsen by 2 and refine again. The errors were:

| Axis | uniform | pchip |
| --- | --- | --- |
| Angle | 7.1 % | 4.4 % |
| Velocity | 25 % | 15 % |
| Diameter | 36 % | 38 % |

For diameter, pchip is no better than uniform on the irregular IMEM2 bins.

Where each default applies:

- **Per-axis `flux.py` functions** (`integrate`, `select_range`, `rebin_axis`): use the default above.
- **`grids.rebin_angular`**: default `method="exact"`, i.e. uniform per steradian with exact overlaps, because it works for every grid type. Use `method="pchip"` for the separable PCHIP on rectangular grids.
- **`selection` box and cone weights, `frames` rotations, and `sampling`**: always uniform per steradian inside a cell.

Limits outside the data range raise `ValueError` by default (`outside="error"`). With `outside="clip"` the limits are clipped and a note is written to the processing history. There is never silent extrapolation.

Gravitational focusing uses constant phase-space density inside each speed bin, so φ ∝ v³. See `docs/stenvi_toolkit_methods.tex`.

## 6. Provenance

Every operation appends a line to `SeiData.history`. The line records:

- the method;
- the quadrature resolution;
- an error estimate, which is the difference from half resolution, or PCHIP minus uniform;
- any clipped limits.

`write_sei` stores these lines as `#` comments in the header, so a processed file records how it was made.
