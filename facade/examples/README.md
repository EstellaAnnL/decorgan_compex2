# Your own geometry

Copy `my_building.json`, change the numbers, then run (from the repository folder, `decorgan/`):

```bash
bash facade/run.sh show facade/examples/my_building.json
```

This generates the case(s) into `facade/custom/<id>_<variant>/` (same format as the dataset)
and opens it in the interactive 3D explorer window.

| Field | Meaning | Allowed |
|---|---|---|
| `id` | name of the building | any text without spaces, e.g. `MY01` |
| `width_m` | façade length (x) | multiple of 0.1 m; 3.4–12.0 m |
| `depth_m` | building depth (y) | multiple of 0.1 m; ≤ 10.0 m |
| `storeys` | number of floors | ≥ 2; total height ≤ 12.4 m |
| `floor_height_m` | floor-to-floor height | multiple of 0.1 m |
| `facade_azimuth_deg` | compass bearing the façade faces (180 = south) | 0–359 |
| `balcony_depth_m` | how far balconies project | 0.1–1.6 m, multiple of 0.1 |
| `loggia_depth_m` | how far loggias are recessed | 0.1–1.6 m, multiple of 0.1 |
| `variants` | which versions to build | any of `flat`, `balcony`, `loggia`, `mixAB`, `mixBA`, or `["all"]` |

Custom cases are for looking and testing; they are not added to the training split
(`facade/cases/index.json`) unless you regenerate the dataset with them.

To feed a custom building to the model, it must also leave the top 0.8 m of the 12.8 m grid
empty (the exporter moves every shape up by 0.8 m; it stops with a clear message if a shape is
too tall).
