| Set             | Mode     |    n | Metric | Error % | B-WER % | U-WER % | Terms right | List words inserted | Empty | s/item | Speed (x real time) |
|-----------------|----------|------|--------|---------|---------|---------|-------------|---------------------|-------|--------|---------------------|
| libri_clean     | none     |  300 | WER    |     1.4 |     6.4 |     0.8 |           - |                   0 |     0 |   0.76 |                  18 |
| libri_clean     | ctx      |  300 | WER    |     1.3 |     4.4 |     0.9 |           - |                   0 |     0 |   0.53 |                  22 |
| libri_clean     | distract |  300 | WER    |     1.5 |     6.7 |     0.9 |           - |                   0 |     0 |   0.47 |                  25 |
| libri_other     | none     |  300 | WER    |     3.5 |    15.5 |     2.2 |           - |                   0 |     0 |   0.66 |                  16 |
| libri_other     | ctx      |  300 | WER    |     3.2 |    11.7 |     2.3 |           - |                   0 |     0 |   0.48 |                  21 |
| libri_other     | distract |  300 | WER    |     3.9 |    16.4 |     2.5 |           - |                   0 |     0 |   0.42 |                  24 |
| ami             | none     |  300 | WER    |    12.2 |       - |       - |           - |                   0 |     1 |   0.41 |                  11 |
| ami             | distract |  300 | WER    |    12.3 |       - |       - |           - |                   0 |     2 |   0.29 |                  16 |
| earnings22      | none     |  300 | WER    |    11.4 |       - |       - |           - |                   0 |     0 |   0.53 |                  14 |
| earnings22      | distract |  300 | WER    |    12.5 |       - |       - |           - |                   0 |     0 |   0.35 |                  20 |
| voxpopuli       | none     |  300 | WER    |     5.8 |       - |       - |           - |                   0 |     0 |   0.49 |                  14 |
| voxpopuli       | distract |  300 | WER    |     5.5 |       - |       - |           - |                   0 |     0 |   0.32 |                  21 |
| aishell1        | none     |  300 | CER    |     3.2 |       - |       - |           - |                   0 |     1 |   0.49 |                  20 |
| aishell1        | distract |  300 | CER    |     3.3 |       - |       - |           - |                   0 |     1 |   0.34 |                  29 |
| ascend          | none     |  400 | MER    |    10.2 |       - |       - |           - |                   0 |     0 |   0.49 |                  15 |
| ascend          | distract |  400 | MER    |    11.6 |       - |       - |           - |                   0 |     1 |   0.33 |                  22 |
| ctx_zh          | none     |  200 | CER    |     2.1 |       - |       - |   1059/1301 |                   0 |     0 |   4.31 |                  22 |
| ctx_zh          | ctx      |  200 | CER    |     1.4 |       - |       - |   1260/1301 |                   0 |     0 |   3.11 |                  31 |
| ctx_zh          | distract |  200 | CER    |     2.3 |       - |       - |   1054/1301 |                   2 |     0 |   3.09 |                  31 |
| ctx_en          | none     |  200 | WER    |     7.5 |       - |       - |   1144/1577 |                   0 |     0 |   4.00 |                  23 |
| ctx_en          | ctx      |  200 | WER    |     5.6 |       - |       - |   1362/1577 |                   0 |     0 |   3.05 |                  30 |
| ctx_en          | distract |  200 | WER    |     7.0 |       - |       - |   1139/1577 |                   3 |     0 |   2.92 |                  31 |
| ctx_zh_dialog   | none     |   19 | CER    |     2.4 |       - |       - |     137/174 |                   0 |     0 |  13.92 |                  23 |
| ctx_zh_dialog   | ctx      |   19 | CER    |     1.4 |       - |       - |     169/174 |                   0 |     0 |  10.04 |                  33 |
| ctx_zh_dialog   | distract |   19 | CER    |     2.5 |       - |       - |     139/174 |                   0 |     0 |   9.94 |                  33 |
| noise           | none     |   60 | output |     0.0 |       - |       - |           - |             0 items |     - |   0.26 |                  51 |
| noise           | distract |   60 | output |     0.0 |       - |       - |           - |             0 items |     - |   0.23 |                  58 |
| lecture_0819    | none     |    1 | WER    |    11.7 |       - |       - |           - |                   0 |     0 |  17.50 |                  34 |
| lecture_0819    | distract |    1 | WER    |    13.5 |       - |       - |           - |                   0 |     0 |  17.56 |                  34 |
| lectures_plaud  | none     |    3 | WER    |    64.1 |       - |       - |           - |                   0 |     0 |  59.38 |                  42 |
| lectures_plaud  | distract |    3 | WER    |    61.6 |       - |       - |           - |                   0 |     0 |  60.42 |                  43 |
