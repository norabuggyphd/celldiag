# Data

## What is here

| File | In git | Description |
| --- | --- | --- |
| `oxford_subset.npz` | yes | Every cell, characterization point and segment of the Oxford dataset, each curve downsampled to at most 1,000 evenly spaced points |
| `raw/Oxford_Battery_Degradation_Dataset_1.mat` | no (266 MB) | The original file; get it with `scripts/fetch_full_dataset.py` |
| `raw/calce/*.zip` | no | CALCE INR 18650-20R low-current OCV tests; get them with `scripts/fetch_calce.py` |

The subset is enough to run every example and test. Rebuild it from the full file with `python scripts/build_subset.py`.

## CALCE INR 18650-20R low-current OCV tests

Not included (no redistribution license on the source page). `python scripts/fetch_calce.py` downloads the three zip files (Sample 1 at 0, 25 and 45 °C) into `raw/calce/`, or prints the links if your network blocks the site. See `src/celldiag/calce.py` for the format details and known issues. Cite F. Zheng et al., *Applied Energy* 183, 513 (2016).

## Oxford Battery Degradation Dataset 1

Eight Kokam SLPB533459H4 740 mAh pouch cells cycled in a thermal chamber at 40 °C with an urban Artemis drive-cycle profile. Every 100 cycles, a characterization test recorded a 1C (740 mA) charge and discharge and a 40 mA pseudo-OCV charge and discharge.

Units after loading with `celldiag.oxford`: time in seconds from segment start, voltage in V, capacity in mAh (positive on charge), temperature in °C. The original readme gives `t` in seconds, but the stored values are MATLAB datenums in days; the loader converts them.

### Known data quality issues

`celldiag.oxford.quality_flags()` detects these, and the tests check that it finds exactly these:

| Cells | Cycle | Segments | Issue |
| --- | --- | --- | --- |
| Cell1 | 1600 | all | Temperature reads 0.52 °C throughout: thermocouple fault, not a cold cell |
| All | 3500 | OCVch | Pseudo-OCV run near 22 °C instead of 40 °C |
| All | 3700 | OCVch, OCVdc | Pseudo-OCV runs near 23 °C instead of 40 °C |
| Cell1 | 3200, 4500 | OCVch, OCVdc | Two runs about 6 days apart in one segment, capacity counter reset; use `oxford.last_run()` |

### License and citation

The dataset and the derived subset are made available under the [Open Database License (ODbL) 1.0](http://opendatacommons.org/licenses/odbl/1.0/); individual contents under the [Database Contents License (DbCL) 1.0](http://opendatacommons.org/licenses/dbcl/1.0/). See `LICENSE` in this folder. The code in this repository is separately licensed under MIT.

Please cite:

- C. Birkl, *Oxford Battery Degradation Dataset 1*, University of Oxford (2017). https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac
- C. R. Birkl, "Diagnosis and Prognosis of Degradation in Lithium-Ion Batteries," PhD thesis, Department of Engineering Science, University of Oxford (2017).
