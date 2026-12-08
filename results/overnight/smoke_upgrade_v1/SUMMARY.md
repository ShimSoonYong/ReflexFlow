# Overnight Campaign Summary: `smoke_upgrade_v1`

- **Description:** Fast deterministic smoke campaign verifying CPU-compressor + GPU/CPU LatentCoFlow, fault isolation, statistical gating, and adaptive proposer.
- **Completed Trials:** 4 | **Failures:** 1

| Trial ID | Origin | Benchmark | SR (%) | MaxR | p95 (ms) | VRAM (MB) | Promoted | Reason |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `smoke_base_fp16_sync` | declarative | `pusht_cpu_zip_smoke` | 40.0 | 0.860 | 3901.61 | 10.9 | NO | SLA gate failed: deadline_50hz_ok, p95_within_budget |
| `smoke_int8_async_1nfe` | declarative | `pusht_cpu_zip_smoke` | 60.0 | 0.903 | 19.36 | 11.1 | YES | Initial champion established (all SLA gates passed). |
| `auto_r01_38f8d2` | adaptive_proposer | `pusht_cpu_zip_smoke` | 60.0 | 0.903 | 32.83 | 11.1 | NO | SLA gate failed: deadline_50hz_ok |
| `auto_r02_9ceba0` | adaptive_proposer | `pusht_cpu_zip_smoke` | 60.0 | 0.903 | 16.08 | 11.1 | NO | Rejected: SR delta +0.00pp < +2.00pp and not Pareto-dominant. |

## Failures (Dead-Letter Ledger)

- `smoke_fault_injection`: `RuntimeError: Injected fault-isolation test failure`
