# Clean ActPRM Mixed-Task Splits Summary (`10k` stored, `5k` quick nested subset)

| Dataset / Split | Tasks | Traces | Pass (%) | Fail | Mixed Tasks (%) | Sibling Pairs | All-Pass / All-Fail | Disagreement | Early Fails (%) | Steps Mean/Med/p90 | Step Chars Mean/Med | Mean Error Rel Pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10k` `train_mc` (stored) | **10,000** | **20,000** | 10,000 (50.0%) | 10,000 | 10,000 (100.0%) | 10,000 | 0 / 0 | 0 | 9,264 (92.6%) | 9.1 / 8 / 15 | 212 / 152 | 0.547 |
| `5k` `train_mc` (quick, nested) | **5,000** | **10,000** | 5,000 (50.0%) | 5,000 | 5,000 (100.0%) | 5,000 | 0 / 0 | 0 | 4,622 (92.4%) | 9.0 / 8 / 15 | 212 / 152 | 0.551 |
| `val` (natural clean, shared) | **1,192** | **2,384** | 1,095 (45.9%) | 1,289 | 155 (13.0%) | 155 | 470 / 567 | 0 | 1,204 (93.4%) | 8.7 / 8 / 15 | 217 / 160 | 0.503 |
| `test` (natural clean, shared) | **829** | **1,658** | 812 (49.0%) | 846 | 108 (13.0%) | 108 | 352 / 369 | 0 | 800 (94.6%) | 8.8 / 8 / 15 | 215 / 155 | 0.506 |
