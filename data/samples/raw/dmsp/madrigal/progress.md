# DMSP download progress (2026-11-26 03:10 UTC)

Order: G5 -> G4 -> G3 -> G2 -> G1 -> active (Kp >= 4-) -> random third of quiet days.
`weight_now` = population days / days with data in that stratum (what training would use if stopped now).

| stratum   |   pop_days |   planned_days |   attempted_days |   days_with_data |   ok_sat_days |   gb_downloaded |   gb_kept |   weight_now |
|:----------|-----------:|---------------:|-----------------:|-----------------:|--------------:|----------------:|----------:|-------------:|
| G5        |          3 |              3 |                3 |                3 |             4 |           0.384 |     0.011 |        1     |
| G4        |         17 |             17 |               17 |               17 |            51 |           2.913 |     0.14  |        1     |
| G3        |         32 |             32 |               32 |               32 |            94 |           7.893 |     0.244 |        1     |
| G2        |        131 |            131 |              131 |              129 |           380 |          29.75  |     1.01  |        1.016 |
| G1        |        382 |            382 |              382 |              373 |          1116 |          92.062 |     2.946 |        1.024 |
| active    |        875 |            875 |              746 |              727 |          2175 |         178.614 |     5.701 |        1.204 |
| quiet     |       4039 |           1346 |              490 |              472 |          1411 |         115.865 |     3.683 |        8.557 |
| total     |       5479 |           2786 |             1801 |             1753 |          5231 |         427.481 |    13.735 |      nan     |
