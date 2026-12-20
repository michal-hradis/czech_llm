# Dataset statistics – v0.1 (preliminary, without semANT; splits not frozen)

Total: **51,362 documents**, 41.9M words, 266.2M characters.

## Splits

| split | docs | words | chars |
|---|---:|---:|---:|
| train | 48,626 | 39.5M | 250.9M |
| validation | 1,058 | 860.9k | 5.5M |
| test | 1,678 | 1.6M | 9.8M |

## By source

| source | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| butlcc | 19,498 | 11.6M | 27.8 | 586 | 372 |
| psp | 1,280 | 3.1M | 7.4 | 36 | 19 |
| ud | 8,761 | 3.5M | 8.3 | 263 | 182 |
| wikipedia | 9,919 | 6.5M | 15.6 | 296 | 200 |
| wikisource | 11,549 | 17.0M | 40.7 | 484 | 276 |
| wmt | 355 | 104.0k | 0.2 | 13 | 9 |

## By period

| period | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| pre1800 | 96 | 107.0k | 0.3 | 1 | 2 |
| 1800-1849 | 158 | 140.9k | 0.3 | 42 | 2 |
| 1850-1899 | 5,265 | 8.1M | 19.4 | 169 | 123 |
| 1900-1944 | 3,857 | 5.2M | 12.4 | 161 | 95 |
| 1945-1989 | 1,546 | 2.8M | 6.8 | 72 | 30 |
| 1990-2009 | 8,818 | 3.9M | 9.2 | 287 | 186 |
| 2010+ | 28,788 | 18.4M | 44.0 | 842 | 576 |
| unknown | 2,834 | 3.2M | 7.6 | 104 | 44 |

## By genre

| genre | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| news | 9,943 | 3.6M | 8.5 | 328 | 203 |
| periodical | 349 | 143.2k | 0.3 | 11 | 8 |
| fiction | 6,126 | 8.7M | 20.7 | 261 | 114 |
| nonfiction | 3,545 | 6.4M | 15.2 | 126 | 119 |
| scientific | 268 | 360.6k | 0.9 | 10 | 3 |
| administrative | 1,621 | 4.2M | 10.1 | 48 | 29 |
| spoken | 4,518 | 4.9M | 11.8 | 137 | 90 |
| encyclopedic | 11,434 | 7.5M | 18.0 | 343 | 236 |
| web | 12,059 | 5.7M | 13.6 | 354 | 228 |
| other | 1,499 | 415.9k | 1.0 | 60 | 28 |

## By text_origin

| text_origin | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| born_digital | 35,587 | 20.9M | 50.0 | 1,050 | 702 |
| ocr | 2,708 | 3.3M | 7.9 | 96 | 47 |
| transcription | 13,067 | 17.7M | 42.1 | 532 | 309 |

## By redistribution

| redistribution | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| allowed | 22,989 | 27.0M | 64.5 | 823 | 500 |
| noncommercial | 8,473 | 3.0M | 7.2 | 254 | 177 |
| restricted | 19,498 | 11.6M | 27.8 | 586 | 372 |
| unknown | 402 | 206.8k | 0.5 | 15 | 9 |

## Period × genre (documents / words)

| period | news | periodical | fiction | nonfiction | scientific | administrative | spoken | encyclopedic | web | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pre1800 |  |  | 45 / 53.7k | 51 / 53.3k |  |  |  |  |  |  |
| 1800-1849 | 20 / 19.4k |  | 83 / 67.1k | 55 / 54.4k |  |  |  |  |  |  |
| 1850-1899 | 59 / 49.8k |  | 3,111 / 4.8M | 1,078 / 2.1M |  | 285 / 625.8k |  | 732 / 539.6k |  |  |
| 1900-1944 |  |  | 1,430 / 1.7M | 1,321 / 2.1M |  | 361 / 1.0M |  | 745 / 439.7k |  |  |
| 1945-1989 | 52 / 162.8k |  | 695 / 864.1k | 256 / 573.3k | 68 / 211.8k | 475 / 1.0M |  |  |  |  |
| 1990-2009 | 6,322 / 2.0M | 349 / 143.2k | 139 / 271.6k | 82 / 211.2k | 200 / 148.8k | 207 / 512.0k | 1,518 / 610.2k | 1 / 5.9k |  |  |
| 2010+ | 3,490 / 1.4M |  | 22 / 71.3k | 247 / 414.7k |  | 22 / 34.1k | 3,000 / 4.3M | 9,948 / 6.5M | 12,059 / 5.7M |  |
| unknown |  |  | 601 / 867.4k | 455 / 868.3k |  | 271 / 1.0M |  | 8 / 9.7k |  | 1,499 / 415.9k |

## Document length in words, by source

| source | p10 | median | p90 | max |
|---|---:|---:|---:|---:|
| butlcc | 150 | 312 | 1,187 | 8,625 |
| psp | 929 | 2,286 | 4,029 | 12,204 |
| ud | 77 | 264 | 749 | 21,016 |
| wikipedia | 251 | 436 | 1,229 | 9,146 |
| wikisource | 131 | 632 | 3,296 | 237,779 |
| wmt | 122 | 278 | 473 | 681 |
