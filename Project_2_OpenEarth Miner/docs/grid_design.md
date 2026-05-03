\# Spatial Grid Design



\## 1. Purpose



This document defines the spatial grid system used in \*\*OpenEarth Miner\*\* for aggregating

heterogeneous geospatial data (raster and point-based) into a fixed, reproducible

unit of analysis.



The spatial grid provides:

\- A consistent unit for feature aggregation

\- A stable key (`grid\_id`) for merging datasets

\- Support for spatially aware validation and ranking

\- Deterministic mapping between ML outputs and geographic locations



All downstream modeling, evaluation, and inference depend on this grid definition.



---



\## 2. Coordinate Reference System (CRS)



\*\*CRS:\*\* EPSG:32643 — \*WGS 84 / UTM Zone 43N\*



\### Rationale

\- Uses meters as units, enabling fixed-size grids

\- Preserves distance and area relationships

\- Matches the CRS of all raster inputs (BP1–BP17)

\- Suitable for regional-scale geospatial analysis



All spatial inputs are assumed to be in EPSG:32643.  

Any data in other CRS must be reprojected before grid assignment.



---



\## 3. Grid Resolution



\*\*Grid cell size:\*\* \*\*1 km × 1 km (1000 m × 1000 m)\*\*



\### Rationale

\- Balances spatial resolution with sparse geochemical sampling

\- Reduces noise from point-level variability

\- Avoids excessive empty cells

\- Consistent with regional mineral prospectivity studies

\- Appropriate for ranking-based decision systems rather than local prediction



The grid resolution is fixed and must not be changed mid-project, as it would

invalidate comparability and reproducibility.



---



\## 4. Raster Extent Analysis



The project uses 17 raster layers (BP1–BP17).  

Each raster was individually inspected, and slight differences in extents were observed due to:



\- NODATA trimming

\- Source coverage differences

\- Preprocessing variations



One raster (BP9) has a significantly larger spatial extent than the others.



\### Design Decision

The spatial grid is defined using the \*\*common overlapping extent\*\* of the core raster layers,

rather than the union of all extents.



\### Rationale

\- Ensures complete feature coverage across all grid cells

\- Avoids introducing systematic missing values

\- Prevents spatial bias where coverage itself becomes a predictive signal

\- Aligns with extracted raster sample points already used in the pipeline



BP9 is treated as a regional raster and must be clipped or masked to the master grid extent

before feature extraction.



---



\## 5. Master Grid Extent



\*\*Master grid extent (EPSG:32643):\*\*



\- \*\*X Min:\*\* 373611.8958 m  

\- \*\*Y Min:\*\* 2600322.5064 m  

\- \*\*X Max:\*\* 449111.8958 m  

\- \*\*Y Max:\*\* 2792422.5064 m  



This extent corresponds to the largest guaranteed overlapping area across

BP1–BP17 (excluding BP9).



The grid origin is defined at `(X Min, Y Min)`.



---



\## 6. Grid Cell Indexing



Each grid cell is indexed using integer row and column indices derived from spatial position.



For any point with coordinates `(x, y)` in EPSG:32643:



col = floor((x - X\_min) / cell\_size)

row = floor((y - Y\_min) / cell\_size)



Where:

\- `cell\_size = 1000 m`

\- `X\_min`, `Y\_min` are the master grid origin



---



\## 7. Grid Identifier (`grid\_id`)



Each grid cell is assigned a deterministic identifier:



grid\_id = G\_R{row}\_C{col}





\### Example



\### Properties

\- Human-readable

\- Spatially meaningful

\- Deterministic and reproducible

\- Stable across pipeline stages

\- Used as the primary key for merging datasets



The `grid\_id` uniquely represents a \*\*1 km² spatial polygon\*\* and can be

mapped back to geographic coordinates at any time.



---



\## 8. Spatial Interpretation



Each `grid\_id` corresponds to a fixed spatial area defined by:



\- Lower-left corner:

x = X\_min + col \* cell\_size

y = Y\_min + row \* cell\_size





\- Upper-right corner:

x + cell\_size

y + cell\_size





\- Cell center (used for point visualization):

x\_center = x + cell\_size / 2

y\_center = y + cell\_size / 2





This enables direct visualization of model outputs as grid polygons or center points

on maps.



---



\## 9. Grid Usage in the Pipeline



The spatial grid is used to:



\- Assign grid\_id to point-level raster extractions

\- Aggregate raster features to grid level

\- Aggregate weak labels to grid level

\- Enable spatial train/validation splitting

\- Support ranking-based inference and mapping



Grid generation and alignment are performed \*\*before\*\* feature table construction.

Feature tables assume `grid\_id` already exists.



---



\## 10. Immutability Guarantee



The following grid properties are \*\*locked\*\* for the lifetime of the project:



\- CRS

\- Grid resolution

\- Master extent

\- grid\_id format



Any change to these parameters requires:

\- Explicit versioning

\- Regeneration of all downstream artifacts

\- Clear documentation of incompatibility



---



\## 11. Summary



The OpenEarth Miner spatial grid provides a stable, interpretable, and reproducible

foundation for spatial ML under weak supervision. By explicitly defining grid

resolution, extent, and identifiers, the project ensures that all predictions

can be reliably mapped back to real geographic locations.



This design prioritizes scientific validity, spatial consistency, and engineering

discipline over ad hoc convenience.



