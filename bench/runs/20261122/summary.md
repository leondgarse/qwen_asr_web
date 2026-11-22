| Set             | Mode     |    n | Metric | Error % | B-WER % | U-WER % | Terms right | List words inserted | Empty | s/item | Speed (x real time) |
|-----------------|----------|------|--------|---------|---------|---------|-------------|---------------------|-------|--------|---------------------|
| libri_clean     | none     |  300 | WER    |     1.4 |     6.4 |     0.8 |           - |                   0 |     0 |   0.76 |                  18 |
| libri_clean     | ctx      |  300 | WER    |     1.2 |     3.9 |     0.9 |           - |                   0 |     0 |   0.88 |                  14 |
| libri_clean     | distract |  300 | WER    |     1.5 |     6.7 |     0.9 |           - |                   0 |     0 |   0.47 |                  20 |
| libri_other     | none     |  300 | WER    |     3.5 |    15.5 |     2.2 |           - |                   0 |     0 |   0.66 |                  16 |
| libri_other     | ctx      |  300 | WER    |     3.2 |    11.7 |     2.3 |           - |                   0 |     0 |   0.81 |                  14 |
| libri_other     | distract |  300 | WER    |     3.9 |    16.4 |     2.5 |           - |                   0 |     0 |   0.42 |                  24 |
| ami             | none     |  300 | WER    |    12.2 |       - |       - |           - |                   0 |     1 |   0.41 |                  11 |
| ami             | distract |  300 | WER    |    13.9 |       - |       - |           - |                   0 |     2 |   0.29 |                  16 |
| earnings22      | none     |  300 | WER    |    11.4 |       - |       - |           - |                   0 |     0 |   0.53 |                  14 |
| earnings22      | distract |  300 | WER    |    13.4 |       - |       - |           - |                   0 |     0 |   0.35 |                  21 |
| voxpopuli       | none     |  300 | WER    |     5.8 |       - |       - |           - |                   0 |     0 |   0.49 |                  14 |
| voxpopuli       | distract |  300 | WER    |     5.4 |       - |       - |           - |                   0 |     0 |   0.32 |                  21 |
| aishell1        | none     |  300 | CER    |     3.2 |       - |       - |           - |                   0 |     1 |   0.49 |                  20 |
| aishell1        | distract |  300 | CER    |     3.3 |       - |       - |           - |                   0 |     1 |   0.34 |                  29 |
| ascend          | none     |  400 | MER    |    10.2 |       - |       - |           - |                   0 |     0 |   0.49 |                  15 |
| ascend          | distract |  400 | MER    |    11.8 |       - |       - |           - |                   0 |     1 |   0.34 |                  22 |
| ctx_zh          | none     |  200 | CER    |     2.1 |       - |       - |   1059/1301 |                   0 |     0 |   4.31 |                  22 |
| ctx_zh          | ctx      |  200 | CER    |     1.7 |       - |       - |   1257/1301 |                   0 |     0 |   4.42 |                  23 |
| ctx_zh          | distract |  200 | CER    |     2.4 |       - |       - |   1051/1301 |                   1 |     0 |   4.44 |                  22 |
| ctx_en          | none     |  200 | WER    |     7.5 |       - |       - |   1144/1577 |                   0 |     0 |   4.00 |                  23 |
| ctx_en          | ctx      |  200 | WER    |     5.7 |       - |       - |   1357/1577 |                   0 |     0 |   4.05 |                  22 |
| ctx_en          | distract |  200 | WER    |     7.4 |       - |       - |   1124/1577 |                   3 |     0 |   4.13 |                  22 |
| ctx_zh_dialog   | none     |   19 | CER    |     2.4 |       - |       - |     137/174 |                   0 |     0 |  13.92 |                  23 |
| ctx_zh_dialog   | ctx      |   19 | CER    |     1.3 |       - |       - |     169/174 |                   0 |     0 |  14.11 |                  23 |
| ctx_zh_dialog   | distract |   19 | CER    |     2.5 |       - |       - |     140/174 |                   0 |     0 |  14.07 |                  23 |
| noise           | none     |   60 | output |     0.0 |       - |       - |           - |             0 items |     - |   0.26 |                  51 |
| noise           | distract |   60 | output |     0.0 |       - |       - |           - |             0 items |     - |   0.32 |                  46 |
| lecture_0819    | none     |    1 | WER    |    11.7 |       - |       - |           - |                   0 |     0 |  17.50 |                  34 |
| lecture_0819    | distract |    1 | WER    |    13.3 |       - |       - |           - |                   0 |     0 |  17.26 |                  35 |
| lectures_plaud  | none     |    3 | WER    |    64.1 |       - |       - |           - |                   0 |     0 |  59.38 |                  42 |
| lectures_plaud  | distract |    3 | WER    |    61.4 |       - |       - |           - |                   1 |     0 |  59.95 |                  43 |
