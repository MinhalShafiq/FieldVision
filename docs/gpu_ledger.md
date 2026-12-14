# GPU ledger

Billing: 200 GPU BU per GPU-hour. Budget: 10,000 BU (50.0 GPU-hours).

**Used: 34.54 GPU-hours = 6,909 BU (69.1% of budget). Remaining: 3,091 BU = 15.5 GPU-hours.**

## By stage

| Stage | Jobs | GPU-hours | BU |
| --- | ---: | ---: | ---: |
| stage0 | 2 | 0.07 | 14 |
| test | 2 | 0.08 | 17 |
| timing | 3 | 1.22 | 245 |
| train | 9 | 33.16 | 6,633 |

## Jobs

| Job | Name | Partition | GPUs | GPU-hours | BU | State | Start |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 3730121 | fv-stage0 | gputest | 4 | 0.001 | 0.2 | FAILED | 2026-12-06T15:33:44 |
| 3730130 | fv-stage0 | gputest | 4 | 0.068 | 13.6 | COMPLETED | 2026-12-06T15:35:27 |
| 3962441 | fv-timing | gpumedium | 4 | 0.320 | 64.0 | COMPLETED | 2026-12-14T01:01:51 |
| 3962583 | fv-timing | gpumedium | 4 | 0.312 | 62.4 | COMPLETED | 2026-12-14T01:07:30 |
| 3962629 | fv-timing | gpumedium | 4 | 0.592 | 118.4 | COMPLETED | 2026-12-14T01:14:25 |
| 3962694 | fv-test | gputest | 1 | 0.038 | 7.6 | CANCELLED | 2026-12-14T01:20:32 |
| 3962699 | fv-test | gputest | 1 | 0.047 | 9.4 | COMPLETED | 2026-12-14T01:23:05 |
| 3962748 | fv-train | gpumedium | 4 | 9.052 | 1,810.4 | COMPLETED | 2026-12-14T01:27:04 |
| 3962749 | fv-train | gpumedium | 4 | 12.686 | 2,537.1 | COMPLETED | 2026-12-14T01:27:04 |
| 3962750 | fv-train | gpumedium | 3 | 0.106 | 21.2 | CANCELLED | 2026-12-14T01:27:04 |
| 3962770 | fv-train | gpumedium | 1 | 1.930 | 385.9 | COMPLETED | 2026-12-14T01:29:22 |
| 3962771 | fv-train | gpumedium | 1 | 0.002 | 0.4 | FAILED | 2026-12-14T01:29:22 |
| 3962772 | fv-train | gpumedium | 1 | 0.002 | 0.4 | FAILED | 2026-12-14T01:29:22 |
| 3962775 | fv-train | gpumedium | 1 | 2.922 | 584.3 | COMPLETED | 2026-12-14T01:30:10 |
| 3962776 | fv-train | gpumedium | 1 | 6.463 | 1,292.7 | COMPLETED | 2026-12-14T01:30:10 |
| 3962783 | fv-train | gpumedium | 1 | 0.002 | 0.3 | COMPLETED | 2026-12-14T14:12:32 |
