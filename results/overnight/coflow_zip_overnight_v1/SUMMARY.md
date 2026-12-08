# Overnight Campaign Summary: `coflow_zip_overnight_v1`

- **Description:** Overnight Champion-Challenger campaign for CPU-based visual compression + GPU LatentCoFlow (normalized DA-CoFlow, packed H2D, Stage-AB joint alignment, Study 4 ALOHA 480p, and adaptive proposer).
- **Completed Trials:** 9 | **Failures:** 1

| Trial ID | Origin | Benchmark | SR (%) | MaxR | p95 (ms) | VRAM (MB) | Promoted | Reason |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `phase0_normda_coflow_zip_kd` | declarative | `pusht_cpu_zip` | 29.3 | 0.793 | 79.99 | 54.9 | NO | SLA gate failed: deadline_50hz_ok |
| `phase0_normda_reinvest_32m_2r` | declarative | `pusht_cpu_zip` | 18.0 | 0.751 | 21.25 | 144.6 | NO | SLA gate failed: deadline_50hz_ok |
| `phase1_joint_pusht_fp16_async` | declarative | `pusht_cpu_zip` | 44.0 | 0.901 | 86.15 | 151.1 | NO | SLA gate failed: deadline_50hz_ok, p95_within_budget |
| `auto_r01_54171b` | adaptive_proposer | `pusht_cpu_zip` | 45.3 | 0.902 | 39.05 | 150.8 | NO | SLA gate failed: deadline_50hz_ok |
| `auto_r02_4f9ed5` | adaptive_proposer | `pusht_cpu_zip` | 52.7 | 0.921 | 38.96 | 150.8 | NO | SLA gate failed: deadline_50hz_ok |
| `auto_r03_eb5794` | adaptive_proposer | `pusht_cpu_zip` | 43.3 | 0.877 | 38.86 | 150.8 | NO | SLA gate failed: deadline_50hz_ok |
| `auto_r04_fbe97a` | adaptive_proposer | `pusht_cpu_zip` | 45.3 | 0.894 | 38.17 | 150.8 | NO | SLA gate failed: deadline_50hz_ok |
| `auto_r05_f1e701` | adaptive_proposer | `pusht_cpu_zip` | 53.3 | 0.925 | 39.20 | 150.8 | NO | SLA gate failed: deadline_50hz_ok |
| `auto_r06_a5b06c` | adaptive_proposer | `pusht_cpu_zip` | 44.7 | 0.893 | 40.11 | 150.8 | NO | SLA gate failed: deadline_50hz_ok |

## Failures (Dead-Letter Ledger)

- `phase2_study4_aloha_480p`: `TimeoutExpired: Command '['C:\\Users\\ttaaa\\workspace\\robot_intel\\.venv\\Scripts\\python.exe', 'C:\\Users\\ttaaa\\workspace\\robot_intel\\scripts\\run_cpu_compressor_ablation.py', '--study', '4']' timed out after 12600 seconds`
