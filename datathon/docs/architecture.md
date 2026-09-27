# Architecture

## Pipeline and models

![Architecture diagram 1](architecture_1.png)

<details><summary>Mermaid source</summary>

```mermaid
flowchart LR
  subgraph RAW["Raw data (DATA_DIR, never copied)"]
    TR[deliveries_train + route_legs_train]
    TE[task1_test_inputs + route_legs_test]
    GD[General Data: outlets, vehicles, calendar,<br/>traffic_speed, road_conditions,<br/>district_travel, service_allowance]
    S2[task2b scenario + fleet]
  end

  subgraph PREP["Preprocessing - src/data.py, src/features_*.py"]
    J["Join order to leg 1:1<br/>(route_id, seq)"]
    L["Labels<br/>service = leave - max(arrival, open)<br/>late = arrival > close"]
    FA["A features: route structure,<br/>slack, load, traffic"]
    FB["B features: mechanism terms,<br/>cumulative waits/excess travel,<br/>festival-specific ramps"]
  end

  subgraph T1["Task 1 - service time and P(late)"]
    SIMB["B route simulator (Monte-Carlo)<br/>start delay, travel = plan x speed x disruption x dow x noise,<br/>wait for window, parametric outlet service model"]
    GB["B LightGBM: service L1 + L2 (sim features)<br/>late: direct + hybrid"]
    S1A["A stage-1 LightGBM log-service<br/>(late = 0/1)"]
    SIMA[A route simulator]
    GA["A ensembles: LGBM + XGB + CatBoost<br/>(service; late with sim features)"]
    BL["Blend: late 0.4A + 0.6B<br/>service 0.3A + 0.7B"]
    FBK["Fallback: B pipeline<br/>without road_conditions"]
  end

  subgraph T2A["Task 2A - weekly demand"]
    DP["Daily panel: every order once,<br/>ISO week of order_date"]
    AF["A-fest: schedule count x<br/>volume-per-order WLS<br/>(festival-specific ramps)"]
    GLM["B Tweedie GLMs: total and chilled<br/>(depot x dow, ramps, payday, trend)"]
    CH["chilled = A-fest total x B chilled/total share"]
  end

  subgraph T2B["Task 2B - peak-day allocation"]
    CP["Lexicographic CP-SAT, decomposed reefer / ambient:<br/>at-risk + van-only first, then max orders, max m3,<br/>min trips, min vehicles; 5 Fresh stops max"]
    RP[Indicative-timeline repair loop]
    CK["check_allocation.py<br/>(all 7 rules)"]
  end

  TR --> J --> L
  TE --> J
  GD --> FA & FB & DP & CP
  L --> FA & FB
  FB --> SIMB --> GB --> BL
  FA --> S1A --> SIMA --> GA --> BL
  FB --> FBK
  BL --> O1[submission_task1.csv]
  TR & TE --> DP --> AF & GLM
  AF --> CH
  GLM --> CH
  CH --> O2[submission_task2a.csv]
  S2 --> CP --> RP --> CK --> O3[submission_task2b.csv]
```

</details>

**Saved artifacts** (`models/`)
- `task1_A.joblib`, `task1_B.joblib`: all fitted Task 1 models.
- `task1_B_no_road_conditions.joblib`: the fallback.
- `task1_blend.json`: blend weights.
- `task2a.joblib`: A-fest parameters and schedule counts, plus the B GLMs.
- `task2b_solution_info.json`, `task2b_trips.csv`: 2B solve record and trip table.
- `validation_*.csv`: validation outputs.

## Proposed deployment

![Architecture diagram 2](architecture_2.png)

<details><summary>Mermaid source</summary>

```mermaid
flowchart TB
  subgraph Nightly["Nightly batch (after dispatch planning, ~03:00)"]
    P[Planned routes for tomorrow] --> F1[Feature build]
    RC[Road-condition feed / roadworks notices] -.-> F1
    F1 --> M1{Disruption known?}
    M1 -- yes --> T1M[Task 1 blend model]
    M1 -- no --> FB1[Fallback model without road_conditions]
    T1M & FB1 --> OUT1["Per-stop P(late) and service minutes<br/>to planner UI: flag stops with P(late) > 0.5,<br/>suggest re-sequencing or earlier departure"]
  end
  subgraph Weekly["Weekly (Mon)"]
    H[Order history] --> T2[Task 2A forecast, 10 weeks] --> CAP[Vehicle, driver and reefer capacity plan]
  end
  subgraph Peak["Peak / short-fleet day"]
    O[Closed orders + fleet status] --> OPT[CP-SAT allocation<br/>+ check_allocation] --> DISP[Dispatcher review, deferral list and reasons]
  end
  MON["Monitoring: weekly log-loss, MAE and WAPE vs actuals;<br/>retrain monthly or on drift"] -.-> T1M & T2
```

</details>

**Runtime and deployment notes**
- Models are served as a Python batch job; containerise with `requirements.txt`.
- A full retrain takes about 10 minutes on 4 CPUs.
- Inference for one day of routes takes seconds for B and about 1 minute for A (1,000 simulation draws).
- No external APIs, no pre-trained models, no AutoML.
