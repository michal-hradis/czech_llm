# Dataset statistics – v0.2

Size and composition of the source dataset v0.2, whose splits are fixed ([dataset.md](dataset.md)).
This is a copy of `$CZECH_CORPUS_DATA/dataset/v0.2/stats.md`, written by `czech-corpus build`
(or `czech-corpus stats DIR`). Words are `\w+` tokens (`count_words` in `czech_corpus/schema.py`).

Total: **60,805 documents**, 56.7M words, 358.8M characters.

## Splits

| split | docs | words | chars |
|---|---:|---:|---:|
| train | 57,624 | 53.8M | 340.4M |
| validation | 1,163 | 969.0k | 6.1M |
| test | 2,018 | 1.9M | 12.2M |

## By source

| source | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| butlcc | 19,498 | 11.6M | 20.5 | 586 | 372 |
| psp | 1,280 | 3.1M | 5.4 | 36 | 20 |
| semant | 9,443 | 14.8M | 26.2 | 327 | 133 |
| ud | 8,761 | 3.5M | 6.2 | 263 | 181 |
| wikipedia | 9,919 | 6.5M | 11.5 | 298 | 201 |
| wikisource | 11,549 | 17.0M | 30.0 | 495 | 247 |
| wmt | 355 | 104.0k | 0.2 | 13 | 9 |

## By period

| period | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| pre1800 | 293 | 350.7k | 0.6 | 8 | 6 |
| 1800-1849 | 1,515 | 2.4M | 4.2 | 37 | 6 |
| 1850-1899 | 8,017 | 12.6M | 22.2 | 354 | 136 |
| 1900-1944 | 6,618 | 9.6M | 17.0 | 257 | 163 |
| 1945-1989 | 2,879 | 4.9M | 8.7 | 79 | 43 |
| 1990-2009 | 9,503 | 4.8M | 8.4 | 319 | 188 |
| 2010+ | 29,068 | 18.7M | 33.0 | 875 | 579 |
| unknown | 2,912 | 3.3M | 5.8 | 89 | 42 |

## By genre

| genre | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| news | 10,731 | 4.8M | 8.5 | 327 | 225 |
| periodical | 6,257 | 9.3M | 16.4 | 221 | 86 |
| fiction | 6,126 | 8.7M | 15.3 | 311 | 81 |
| nonfiction | 6,287 | 10.7M | 18.9 | 206 | 158 |
| scientific | 268 | 360.6k | 0.6 | 10 | 2 |
| administrative | 1,621 | 4.2M | 7.5 | 47 | 28 |
| spoken | 4,518 | 4.9M | 8.7 | 137 | 90 |
| encyclopedic | 11,434 | 7.5M | 13.3 | 345 | 237 |
| web | 12,059 | 5.7M | 10.0 | 354 | 228 |
| other | 1,504 | 422.1k | 0.7 | 60 | 28 |

## By text_origin

| text_origin | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| born_digital | 35,587 | 20.9M | 36.9 | 1,052 | 702 |
| ocr | 12,151 | 18.1M | 32.0 | 423 | 181 |
| transcription | 13,067 | 17.7M | 31.1 | 543 | 280 |

## By redistribution

| redistribution | docs | words | % words | test docs | validation docs |
|---|---:|---:|---:|---:|---:|
| allowed | 22,989 | 27.0M | 47.6 | 836 | 473 |
| noncommercial | 8,473 | 3.0M | 5.3 | 254 | 176 |
| restricted | 24,635 | 19.5M | 34.4 | 781 | 445 |
| unknown | 4,708 | 7.2M | 12.6 | 147 | 69 |

## Period × genre (documents / words)

| period | news | periodical | fiction | nonfiction | scientific | administrative | spoken | encyclopedic | web | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pre1800 |  | 9 / 14.0k | 45 / 53.7k | 238 / 281.6k |  |  |  |  |  | 1 / 1.4k |
| 1800-1849 | 252 / 408.3k | 729 / 1.2M | 83 / 67.1k | 450 / 723.0k |  |  |  |  |  | 1 / 824 |
| 1850-1899 | 364 / 545.7k | 1,642 / 2.6M | 3,111 / 4.8M | 1,882 / 3.4M |  | 285 / 625.8k |  | 732 / 539.6k |  | 1 / 2.2k |
| 1900-1944 | 143 / 231.3k | 1,776 / 2.8M | 1,430 / 1.7M | 2,162 / 3.5M |  | 361 / 1.0M |  | 745 / 439.7k |  | 1 / 1.5k |
| 1945-1989 | 138 / 301.2k | 916 / 1.4M | 695 / 864.1k | 587 / 1.1M | 68 / 211.8k | 475 / 1.0M |  |  |  |  |
| 1990-2009 | 6,324 / 2.0M | 929 / 935.9k | 139 / 271.6k | 185 / 332.6k | 200 / 148.8k | 207 / 512.0k | 1,518 / 610.2k | 1 / 5.9k |  |  |
| 2010+ | 3,510 / 1.4M | 235 / 256.6k | 22 / 71.3k | 272 / 439.2k |  | 22 / 34.1k | 3,000 / 4.3M | 9,948 / 6.5M | 12,059 / 5.7M |  |
| unknown |  | 21 / 29.2k | 601 / 867.4k | 511 / 951.7k |  | 271 / 1.0M |  | 8 / 9.7k |  | 1,500 / 416.2k |

## Document length in words, by source

| source | p10 | median | p90 | max |
|---|---:|---:|---:|---:|
| butlcc | 150 | 312 | 1,187 | 8,625 |
| psp | 929 | 2,286 | 4,029 | 12,204 |
| semant | 1,441 | 1,615 | 1,785 | 2,556 |
| ud | 77 | 264 | 749 | 21,016 |
| wikipedia | 251 | 436 | 1,229 | 9,146 |
| wikisource | 131 | 632 | 3,296 | 237,779 |
| wmt | 122 | 278 | 473 | 681 |
