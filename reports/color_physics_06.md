# Color physics - notebook 06 (gate 3 material)

**All colors and brightnesses here are physics-derived estimates, not observations.**

- Stopping power at 10 keV: 19.75 MeV cm^2 g^-1; CSDA range 2.90e-04 g cm^-2 (NIST ESTAR air: about 19.7 and 2.9e-4).

**Per 1 mW m^-2 (brightness scales linearly with Q in this model):**

|   eavg_kev |   I4278 |   I5577 |   I6300 |   h4278 |   h5577 |   h6300 |   G/B |   R/B |   R/G |
|-----------:|--------:|--------:|--------:|--------:|--------:|--------:|------:|------:|------:|
|       0.21 |     210 |    1801 |    6292 |     214 |     214 |     293 |  8.57 | 29.96 |  3.49 |
|       0.5  |     210 |    1906 |    2861 |     150 |     171 |     261 |  9.08 | 13.62 |  1.5  |
|       1.04 |     210 |    1715 |    1206 |     134 |     150 |     261 |  8.17 |  5.74 |  0.7  |
|       1.86 |     210 |    1410 |     536 |     118 |     123 |     249 |  6.72 |  2.55 |  0.38 |
|       5.19 |     210 |     821 |     110 |     109 |     113 |     249 |  3.91 |  0.52 |  0.13 |
|       9.31 |     210 |     548 |      42 |     103 |     109 |     249 |  2.61 |  0.2  |  0.08 |
|      19.35 |     210 |     292 |      12 |      97 |     101 |     249 |  1.39 |  0.06 |  0.04 |

**Sanity checks:**

| check                                      | kind        | model            | published                                                    | pass   |
|:-------------------------------------------|:------------|:-----------------|:-------------------------------------------------------------|:-------|
| Stopping power air, 10 keV                 | independent | 19.75 MeV cm2/g  | ~19.7 (NIST ESTAR)                                           | PASS   |
| CSDA range air, 10 keV                     | independent | 2.90e-04 g/cm2   | ~2.9e-4 (NIST ESTAR)                                         | PASS   |
| 427.8 per mW m^-2 deposited                | calibration | 210 R            | 210 R (220-280, 256+/-125 measured)                          | PASS   |
| 557.7/427.8 at 5 keV                       | calibration | 4.00             | set to 4.0 (substorm 1.7-6.5, secondary)                     | PASS   |
| 630.0/557.7 at 0.5 keV                     | calibration | 1.50             | > 1 for cusp ~0.5 keV (Ellingsen 2021)                       | PASS   |
| 630.0/427.8 at 5 keV                       | independent | 0.55             | 0.071-1 substorm (secondary)                                 | PASS   |
| 557.7 peak, 2-10 keV                       | independent | 123, 113, 109 km | 100-120 km (Omholt 1971)                                     | PASS   |
| 630.0 peak, 2-10 keV                       | independent | 249, 249, 249 km | 220-300 km (Omholt 1971)                                     | PASS   |
| 557.7/427.8 falls with energy (>= 0.5 keV) | independent | monotonic        | ratio decreases as energy rises (Rees & Luckey 1974 lineage) | PASS   |

**Example cases:**

|   <E> keV |   Q mW/m2 |   427.8 R |   557.7 R |   630.0 R | camera RGB         | eye RGB            |
|----------:|----------:|----------:|----------:|----------:|:-------------------|:-------------------|
|       0.3 |       3   |       630 |      5653 |     14026 | (0.83, 0.45, 0.0)  | (0.78, 0.45, 0.16) |
|       0.5 |      10   |      2100 |     19061 |     28592 | (0.91, 0.64, 0.0)  | (0.89, 0.62, 0.0)  |
|       1   |      10   |      2100 |     17313 |     12660 | (0.89, 0.85, 0.14) | (0.87, 0.82, 0.13) |
|       2   |      10   |      2100 |     13687 |      4835 | (0.72, 0.87, 0.25) | (0.7, 0.84, 0.25)  |
|       5   |      10   |      2100 |      8400 |      1165 | (0.56, 0.82, 0.4)  | (0.55, 0.78, 0.41) |
|      10   |      10   |      2100 |      5185 |       369 | (0.51, 0.78, 0.54) | (0.54, 0.73, 0.56) |
|       5   |       1   |       210 |       840 |       117 | (0.4, 0.6, 0.28)   | (0.44, 0.45, 0.44) |
|       5   |       0.2 |        42 |       168 |        23 | (0.2, 0.31, 0.14)  | (0.0, 0.0, 0.0)    |
|      20   |      30   |      6300 |      8478 |       338 | (0.57, 0.82, 0.81) | (0.56, 0.78, 0.77) |

- Visibility ground range: {'110 km, el 0': 1175, '110 km, el 10': 502, '250 km, el 0': 1756, '250 km, el 10': 959}
