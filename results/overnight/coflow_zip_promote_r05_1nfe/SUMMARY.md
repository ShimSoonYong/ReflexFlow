# Overnight Campaign Summary: `coflow_zip_promote_r05_1nfe`

- **Description:** Fast 1-NFE real-time SLA promotion and HIL visual-noise stress evaluation of the overnight Stage-AB Joint CoFlow-Zip checkpoint (auto_r05_f1e701, 684B int8 wire).
- **Completed Trials:** 2 | **Failures:** 1

| Trial ID | Origin | Benchmark | SR (%) | MaxR | p95 (ms) | VRAM (MB) | Promoted | Reason |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `joint_int8_684B_1nfe_clean` | declarative | `pusht_cpu_zip` | 26.7 | 0.877 | 15.60 | 54.9 | YES | Initial champion established (all SLA gates passed). |
| `joint_int8_684B_1nfe_vis_noise` | declarative | `pusht_cpu_zip_hil_vis_noise` | 16.7 | 0.870 | 15.28 | 54.9 | YES | Initial champion established (all SLA gates passed). |

## Failures (Dead-Letter Ledger)

- `joint_int8_684B_1nfe_vis_noise`: `TypeError: list indices must be integers or slices, not str`
