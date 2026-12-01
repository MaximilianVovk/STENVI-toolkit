# STENVI-toolkit
A Python toolkit for visualizing and processing STENVI particle environments, with tools for flux queries, directional selection, particle sampling, angular rebinning, and reference-frame conversion.

## Purpose

Provide a reusable Python interface for working with STENVI environment files. The planned toolkit will evaluate flux over user-defined particle-property ranges and arrival directions, generate representative particle samples, and convert distributions between angular grids and reference frames.

The aim is to make different applications use the same documented interpretation of the environment data. The current tools are written for and tested on IMEM2 `.sei` files.

## STENVI file format

The STENVI (Standard Environment Interface) `.sei` file format is defined in the IADC document included in this repository: [IADC-23-03 Standard Environment Interface (STENVI), Rev. 1.0](<IADC-23-03_Standard_Environment_Interface(STENVI)_Rev.1.0.pdf>). It explains what a STENVI file is, the header cards, bin definitions, `DISTSET` flux rows and their conventions. Refer to it when reading or writing `.sei` files with this toolkit.

## Current tools

Requires Python >= 3.9, NumPy, SciPy and Matplotlib. HEALPix grids and SPICE frames are optional extras, and the tests need pytest:

```
python -m pip install numpy scipy matplotlib
python -m pip install "astropy-healpix<1.1" spiceypy pytest     # optional, NumPy 1.x
python -m pip install astropy-healpix spiceypy pytest            # optional, NumPy 2.x
```

Newer `astropy-healpix` wheels are built for NumPy 2. Installing them into a NumPy 1.x environment upgrades NumPy and breaks SciPy builds pinned to NumPy < 2, so use the `<1.1` line there. `healpy` has no Windows wheels.

Each module runs as a script from inside `stenvi_toolkit/`, or as `python -m stenvi_toolkit.<module>` from the repository root. Run any of them with `-h` for the full option list.

### `sei_formatfix.py`: fix the format of `.sei` files

Corrects the layout of a STENVI file and fixes common formatting errors that stop `.sei` files from being read correctly. Each line is rewritten in the fixed-column layout that the STENVI reading software expects:

- Header cards (`MODNAME`, `MISSBEGIN`/`MISSEND`, orbit, spectrum, `DIST*` intervals) and `DISTSET` flux rows are realigned to fixed columns.
- Numbers are written in Fortran-style `0.dddE+xx` notation.
- Line endings are set to CRLF.
- Uncommented separator or end-of-file lines (starting with `-`) are commented out.
- A model name written without its `MODNAME` card is given the card again.
- Missing minutes/seconds in mission dates are padded with `00`.
- Column-header comments are realigned, and two known flux-note comments that break the reader (`# Flux is the total flux in each bin.` and `# CAUTION! Non-standard units [1/m^2/year]`) are removed.

Flux values and units are not converted; only the formatting changes. The input file is left unchanged.

```
python sei_formatfix.py --sei IN.sei            # writes IN_fmt.sei
python sei_formatfix.py --sei IN.sei -o OUT.sei
```

The module also provides helpers for writing `.sei` files from other code: `normalize_header()` for header lines and `write_distset()` for flux rows.

### `zero_mass.py`: remove small-mass and zero-flux rows

Drops `DISTSET` rows whose diameter/density bin gives a spherical particle mass (m = ρ·π/6·d³) below a threshold, together with rows of zero flux. The output is written in the `sei_formatfix` layout. Large files are processed one line at a time.

```
python zero_mass.py --sei IN.sei                         # threshold 1e-6 g -> IN_mgt1e-06.sei
python zero_mass.py --sei IN.sei -m 1e-5 --mode lower -o OUT.sei
```

`--mode` chooses which value of each diameter/density bin is compared to the threshold: `center` (default), `lower` or `upper`.

### `plotting.py`: Aitoff sky maps

Plots the flux-weighted mean velocity and density (and diameter, with `--show-diameter`) in each azimuth/elevation bin on Aitoff maps, one figure per latitude bin. `--density-cuts` adds flux and mean-velocity maps per density class. `--confront OTHER.sei` compares the flux with a second file, re-binned onto the same angular grid.

```
python plotting.py IN.sei
python plotting.py path/to/folder --recursive -o plots
python plotting.py IN.sei --confront OTHER.sei
```

### `sei_io.py`: read and write `.sei` files as one array

`read_sei` loads a file into a `SeiData` object:

- `flux` is a 6-D array `[azi, ele, vel, dia, lat, den]` of **bin-integrated cross-sectional flux** in 1/(m² yr). Rows missing from the file are 0.
- `edges[axis]` holds the `(n, 2)` bin borders, in physical order.
- `header` holds the mission and orbit cards.
- `history` collects processing notes.

`write_sei` writes the `sei_formatfix` layout. Edges that are not exact with the classic 3 digits get up to 7 significant digits, so that grids such as 2.5° survive. `sei_formatfix` and `zero_mass` keep that precision too. The processing history is stored as `#` comments in the header (`history=True`, default), in a `<file>.history.txt` sidecar (`history="sidecar"`), or dropped (`history=False`). Use the sidecar or `False` if a downstream reader rejects extra comment lines; this has not been tested with the official STENVI reader.

```python
from stenvi_toolkit.sei_io import read_sei, write_sei
data = read_sei("test/sunoriented.sei")
data.total(), data.marginal("vel"), data.edges["dia"]
write_sei(data, "copy.sei")
```

### `flux.py`: differential flux, interpolation, integration between limits

- `differential(data)`: bin-average flux per sr, per km/s, per log₁₀(m) and per g/cm³.
- `integrate(data, vel=(11.2, 30), dia=(1e-4, None))`: total flux between any limits, including limits inside a bin.
- `select_range(...)`: the same selection, returned as a new `SeiData`.
- `integrate_with_error(...)`: the PCHIP and uniform estimates and their difference.
- `rebin_axis(data, "vel", new_edges)`: flux-conserving re-binning of one axis.
- `select_mass(data, 1e-6, None)`: mass cut with exact fractions of partial (d, ρ) bins.

Inside a bin, the model is either `uniform` or `pchip` (monotone cubic interpolation of the cumulative flux). The default per axis comes from a comparison on the IMEM2 files (see `docs/conventions.md`). Limits outside the data raise an error unless you pass `outside="clip"`, and a clip is recorded in `history`.

### `grids.py`: solid angles, igloo/HEALPix grids, angular re-binning

Solid angles and overlaps of az/el cells are exact, Δaz·Δsin(el), including azimuth wrap-around and the poles. The module provides `RectGrid`, `IglooGrid.equal_area(step)` and `HealpixGrid(nside)` (needs `astropy-healpix`). `rebin_angular` conserves the integrated flux.

```
python -m stenvi_toolkit.grids --sei IN.sei --naz 36 --nel 18                 # exact overlap
python -m stenvi_toolkit.grids --sei IN.sei --naz 72 --nel 36 --method pchip -o OUT.sei
```

### `selection.py`: flux in a direction region combined with property limits

`select(data, box=..., cone=..., vel=..., dia=..., den=..., mass=...)` covers:

- an azimuth/elevation box (exact, may cross ±180°);
- a cone around any pointing direction, poles included.

Bins cut by the boundary count with their partial solid angle.

```
python -m stenvi_toolkit.selection --sei IN.sei --cone 0 0 30 --vel 11,40 --mass 1e-6,
python -m stenvi_toolkit.selection --sei IN.sei --box 170 -170 -10 10 -o band.sei
```

### `sampling.py`: impacts on an aperture, expected counts, particle samples

The impact rate on a surface is `F·A·max(0, n·u)`. A sphere gets `F·πR²`.

The directions `u` are taken as **radiants**, the direction particles come from. For IMEM2 files this is still unconfirmed (see `docs/conventions.md`). If a file stores travel directions, convert it first with `frames.convert_convention`, or flip the plate normal.

- `expected_counts(data, FlatPlate(normal, area), years)`: expected number of impacts. `Sphere(radius)` is also available.
- `sample_particles(data, n)`: particles weighted by flux.
- `sample_impacts(data, aperture, n)`: direction, speed, size and impact position.
- `poisson_realisation(...)`: one random mission.

```
python -m stenvi_toolkit.sampling --sei IN.sei --plate 1 0 0 1.0            # 1 m^2 plate facing +x
python -m stenvi_toolkit.sampling --sei IN.sei --sphere 0.5 --sample 1000 -o impacts.csv
```

### `frames.py`: conventions, rotation matrices and rotated re-binning

`rotate(data, R, dst_grid)` redistributes flux onto any grid, using `u_dst = R @ u_src` and equal-area quadrature. It conserves the all-sky total to machine precision for any proper rotation, and the redistribution error estimate goes into `history`.

The module also provides:

- `frame_matrix("EQJ2000", "ECLJ2000")`: inertial frames, with the ecliptic using the IAU 1976 obliquity, as in SPICE.
- `frame_from_vectors` and `lvlh_matrix`: local frames built from orbit and attitude vectors.
- `AngularConvention` and `convert_convention`: explicit azimuth origin and sense, elevation or colatitude, radiant or travel direction.

Improper matrices (handedness changes) are refused unless explicitly allowed.

STENVI has no frame card, so a `SeiData` carries no frame label. `--frames EQJ2000 ECLJ2000` rotates whatever it is given. The assumed FROM→TO is recorded in the history, but checking that the source frame is right is up to you.

```
python -m stenvi_toolkit.frames --sei IN.sei --frames EQJ2000 ECLJ2000 -o OUT.sei
python -m stenvi_toolkit.frames --sei IN.sei --matrix R.txt --naz 72 --nel 36
```

### `spice.py`: optional SPICE frames (spiceypy)

`frame_matrix(src, dst, et=..., utc=...)` wraps `pxform`, and `sun_direction(...)` gives the direction to the Sun. J2000↔ECLIPJ2000 needs no kernels. Other frames and UTC strings need NAIF kernels (LSK, PCK, SPK, FK/CK), loaded with `load_kernels`. Tested: `frame_matrix` without kernels, and UTC epochs plus `IAU_EARTH` with the NAIF LSK and PCK. `sun_direction` needs an SPK and has not been run here.

### `gravity_focus.py`: gravitational focusing and planetary shielding

`focus(data, r_vec_km)` maps the distribution from infinity to a position `r` near a planet using a phase-space mapping (Liouville's theorem), tracing hyperbolic trajectories back to infinity:

- radiants are deflected and speeds increase, with flux factor (v/v∞)³;
- shielding removes trajectories whose perigee is below the blocking radius (default 6471 km = Earth + 100 km, as in NASA MEM 3).

It reproduces Öpik's factor 1 + v_esc²/v∞². `apply_isotropic_focusing` is the speed-only version. `galilean_shift` changes the velocity reference, for example planet-relative to spacecraft-relative.

**Only use it on an unfocused, planet-centred distribution.** Spacecraft `.sei` files are spacecraft-relative and may already include focusing and shielding.

```
python -m stenvi_toolkit.gravity_focus --sei IN.sei --r 6778 0 0            # directional
python -m stenvi_toolkit.gravity_focus --sei IN.sei --r 6778 --isotropic    # speed-only
```

### Documentation, examples and tests

- `docs/conventions.md`: what a `DISTSET` value is, units, edges vs centres, direction conventions (verified, assumed or open), frames and extrapolation policy.
- `docs/stenvi_toolkit_methods.tex` (and `.pdf`): how every function works, with derivations, numerical choices and validation numbers.
- `examples/basic_workflow.py`: end-to-end example on a test file.
- `tests/`: 74 numerical checks, run with `python -m pytest tests`. One of them is skipped unless kernels are available. Set `STENVI_SPICE_KERNELS=<folder with naif0012.tls, pck00011.tpc>` to include the SPICE kernel test.

## Repository organization

| Path | Responsibility |
| --- | --- |
| `README.md` | Purpose, current capabilities, examples, and roadmap |
| `docs/IADC-23-03_Standard_Environment_Interface(STENVI)_Rev.1.0.pdf` | IADC specification of the STENVI `.sei` file format |
| `docs/conventions.md` | File semantics, units, directions, frames, and numerical assumptions |
| `docs/stenvi_toolkit_methods.tex` | How each function works: derivations, numerics, validation (PDF alongside) |
| `stenvi_toolkit/sei_formatfix.py` | Corrects `.sei` formatting and fixes common format/read errors (existing) |
| `stenvi_toolkit/plotting.py` | Existing plots and future visualization helpers |
| `stenvi_toolkit/zero_mass.py` | Existing zero-mass functionality |
| `stenvi_toolkit/sei_io.py` | Dense `SeiData` reader/writer used by the new modules |
| `stenvi_toolkit/flux.py` | Differential representation, interpolation, and integration |
| `stenvi_toolkit/selection.py` | Particle-property limits and directional masks |
| `stenvi_toolkit/sampling.py` | Weighted particle and aperture sampling, expected counts |
| `stenvi_toolkit/grids.py` | Angular geometry, solid angles, igloo/HEALPix grids, and rebinning |
| `stenvi_toolkit/frames.py` | Matrix-based direction transformations, conventions, and rotated rebinning |
| `stenvi_toolkit/spice.py` | Optional SPICE integration (spiceypy) |
| `stenvi_toolkit/gravity_focus.py` | Gravitational focusing and planetary shielding (Liouville mapping) |
| `examples/` | Small reproducible workflows (`basic_workflow.py`) |
| `tests/` | Numerical checks and small synthetic fixtures (pytest) |


## Implementation roadmap

### 1. Standardize the data interface

- [x] Document which quantities are bin-integrated, cumulative, or differential; distinguish bin edges from bin centers.
- [ ] Explicitly record angular conventions: axis directions, azimuth origin and sense, elevation definition, handedness, and incoming-radiant versus particle-travel direction.
  - Partly done. The toolkit convention and `AngularConvention` are documented in `docs/conventions.md`. Still open: the azimuth origin and sense, the elevation reference plane, and radiant vs travel direction for IMEM2 files. Neither the IADC spec nor the data settles them.

### 2. Rebin and convert angular grids

- [x] Derive a bin-average differential representation from the stored flux, using the correct bin measure and units.
- [x] Change angular resolution and bin boundaries while conserving integrated flux within a stated numerical tolerance.
- [x] Investigate PCHIP interpolation as discussed; compare it with a simple baseline before selecting a default.
- [x] Integrate above a threshold or between arbitrary limits, including limits inside a source bin.
- [x] Extend selection to speed and other particle properties actually present in the input file, preserving their joint distribution.
- [x] Define behavior outside the available data range; avoid silent extrapolation.
- [x] Investigate igloo and HEALPix grids as separate optional grid types; they are not interchangeable names.
- [x] Compare an integration-based approach with a numerical sampling approach for estimating contributions to destination bins.
- [x] Record interpolation assumptions, sampling settings, and numerical error estimates in the outputs.

### 3. Select arrival directions and sample particles

- [x] Evaluate flux within an azimuth/elevation region or a circular cone around a specified pointing direction.
- [x] Support sampling onto a user-defined aperture, with the projected-area treatment matched to the source flux convention.
- [x] Handle bins partly intersected by the selection boundary instead of selecting solely by bin-center position.
- [x] Use spherical solid angles, with correct treatment of azimuth wraparound and the poles.
- [x] Combine directional selection with mass/size and speed limits.
- [x] Convert incident flux to expected counts for a specified collecting geometry and exposure time.

### 4. Rotate into a different reference frame

- [x] Accept a supplied rotation matrix first, independently of SPICE or orbit propagation.
- [x] Transform directions and redistribute flux onto the destination angular grid, including overlaps between rotated source bins and destination bins.
- [x] Preserve total all-sky flux for a pure rotation, without masking or clipping.
- [x] Explicitly distinguish equatorial J2000, ecliptic J2000, and any local/orbital frame.
- [x] Handle handedness and angular-convention changes explicitly; do not assume a proper rotation matrix alone resolves them.
- [x] Later add optional SPICE support to obtain transformations from named frames, epochs, and the required kernels/frame definitions.
- [x] Require orbit/state and attitude information when necessary to define the requested local or instrument frame.

### 5. Add Gravitational

- [x] Apply gravitational focussing matrix.
- [x] potentially could result in gavitational shielding when close enough 
