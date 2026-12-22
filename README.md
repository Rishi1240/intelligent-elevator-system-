> **Review build:** Read [REVIEW_AND_SETUP.md](REVIEW_AND_SETUP.md) first. It supersedes the older architecture, training and evaluation instructions below.

# Intelligent Multi-Car Elevator Dispatch & Traffic Optimization System

An enterprise-grade, reinforcement learning and deep learning elevator control platform featuring **Tabular Q-Learning dispatching**, **Multi-Output Deep LSTM passenger & congestion forecasting**, **Continuous Demand-Aware Predictive Pre-Positioning**, and an **Authoritative Simulation Clock**.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow 2.18](https://img.shields.io/badge/TensorFlow-2.18-orange.svg)](https://tensorflow.org/)
[![React 18](https://img.shields.io/badge/React-18-61dafb.svg)](https://reactjs.org/)
[![Vite](https://img.shields.io/badge/Vite-5.4-purple.svg)](https://vitejs.dev/)
[![Tests](https://img.shields.io/badge/Tests-136%20Passing-brightgreen.svg)]()

---

## 📑 Table of Contents

- [System Architecture Overview](#-system-architecture-overview)
- [Core Subsystems](#-core-subsystems)
  - [1. Multi-Output Deep LSTM Forecaster](#1-multi-output-deep-lstm-forecaster)
  - [2. Tabular Q-Learning Dispatch Agent](#2-tabular-q-learning-dispatch-agent)
  - [3. Continuous Demand-Aware Predictive Positioner](#3-continuous-demand-aware-predictive-positioner)
  - [4. Dynamic 2-Second Request Batching & Route Sharing](#4-dynamic-2-second-request-batching--route-sharing)
  - [5. Authoritative Simulation Clock & Dwell Engine](#5-authoritative-simulation-clock--dwell-engine)
  - [6. Priority Emergency Dispatching](#6-priority-emergency-dispatching)
  - [7. Physical Elevator Simulator Environment](#7-physical-elevator-simulator-environment)
- [Interactive Frontend Dashboard](#-interactive-frontend-dashboard)
- [REST API Specifications](#-rest-api-specifications)
- [Data Pipeline & Model Training](#-data-pipeline--model-training)
- [Installation & Quickstart](#-installation--quickstart)
- [Automated Test Suite](#-automated-test-suite)
- [Configuration Reference](#-configuration-reference)

---

## 🏛️ System Architecture Overview

```
                               ┌────────────────────────────────────────────────────────┐
                               │             React + Vite Web Dashboard                 │
                               │  (Shafts, Congestion Meter, Sim Clock, Telemetry Log)  │
                               └───────────────────────────┬────────────────────────────┘
                                                           │ HTTP REST / Polling
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │                  Flask API Gateway                     │
                               │                  (`backend/app.py`)                    │
                               └──────┬────────────────────┬────────────────────┬───────┘
                                      │                    │                    │
              ┌───────────────────────┴──────┐             │                    └───────────────────────┐
              ▼                              ▼             ▼                                            ▼
   ┌──────────────────────┐      ┌───────────────────────────────┐                             ┌──────────────────────┐
   │ Authoritative Clock  │      │     Request Batch Dispatcher   │                             │  Priority Emergency  │
   │ (`sim_clock.py`)     │      │   - 2-second batching window  │                             │  Dispatcher          │
   │ - 1x/2x/5x speed     │      │   - Compatible route sharing  │                             │  - Car-lock / isol.  │
   │ - Calendar datetime  │      │   - Direction-reversal guard  │                             │  - Clean resolution  │
   │ - Dwell timing engine│      └───────────────┬───────────────┘                             └──────────┬───────────┘
   └──────────┬───────────┘                      │                                                        │
              │                                  ▼                                                        │
              │                  ┌───────────────────────────────┐                                        │
              │                  │   Tabular Q-Learning Agent    │                                        │
              │                  │   - Discrete state compression│                                        │
              │                  │   - Multi-objective rewards   │                                        │
              │                  └───────────────┬───────────────┘                                        │
              │                                  │                                                        │
              ▼                                  ▼                                                        ▼
┌───────────────────────────┐    ┌───────────────────────────────┐                             ┌──────────────────────┐
│  Multi-Output LSTM Model  │    │     Elevator Environment      │◄────────────────────────────┤ Continuous Predictive│
│  - 5-min future horizon   ├────┤     Simulator (`env.py`)      │                             │ Positioner           │
│  - Overall congestion     │    │  - Physical travel kinetics   │                             │ - >= 55% activation  │
│  - Per-floor demand vector│    │  - Dwell window (3.0s)        │                             │ - <= 45% release     │
└───────────────────────────┘    │  - Multi-car tracking (F1-F10)│                             │ - 7 event triggers   │
                                 └───────────────────────────────┘                             └──────────────────────┘
```

---

## ⚙️ Core Subsystems

### 1. Multi-Output Deep LSTM Forecaster
*File: `backend/lstm_model.py`*

The forecasting engine uses a multi-task recurrent neural network to predict traffic patterns **5 minutes into the future** ($t+5$):

- **Architecture**:
  - Input: Sliding sequence of 10 time steps with 20 features per step.
  - Core: Stacked LSTM layers with recurrent dropout: `Input(10, 20) -> LSTM(64, return_sequences=True) -> Dropout(0.2) -> LSTM(32) -> Dense(32, relu)`.
  - **Head 1 (Overall Congestion)**: `Dense(16) -> Dense(1, sigmoid)` predicting building congestion $\in [0.0, 1.0]$.
  - **Head 2 (Per-Floor Demand Vector)**: `Dense(32) -> Dense(10, relu)` predicting expected passenger requests for each of Floors 1 to 10.
- **Feature Vector Formulation (20 features)**:
  `[hour, minute, day_of_week, floor_req_1..10, total_pending_reqs, elev1_floor, elev2_floor, elev3_floor, elev1_occ, elev2_occ, elev3_occ]`
- **Inference Caching**: Cached dynamically against simulation clock time (`PREDICTION_CADENCE_SIM_SECS = 5.0`) to avoid redundant neural network forward passes during high-frequency telemetry polling.

### 2. Tabular Q-Learning Dispatch Agent
*File: `backend/q_learning_agent.py`*

Handles real passenger summon assignments using an interpretable, verifiable reinforcement learning approach:

- **State Discretization**:
  $$S = (\text{elev}_1\text{\_floor}, \text{elev}_2\text{\_floor}, \text{elev}_3\text{\_floor}, \text{bucket}(\text{pending}), \text{bucket}(\text{congestion}))$$
- **Action Space**: $\mathcal{A} = \text{elevator\_id} \in \{0, 1, 2\}$ assigning the incoming passenger request to an available car.
- **Multi-Objective Reward Formulation**:
  $$R = -(\alpha \cdot \text{wait\_time} + \beta \cdot \text{car\_movement\_floors} + \gamma \cdot \text{empty\_movement\_penalty}) + \delta \cdot \text{delivery\_bonus}$$
- **Fallback Heuristics**: If state is unvisited or $\epsilon$-exploration is active, selects the elevator minimizing arrival time with compatible heading.

### 3. Continuous Demand-Aware Predictive Positioner
*File: `backend/predictive_positioner.py`*

Directs idle elevators to high-demand floors ahead of passenger arrivals without causing resource starvation or trajectory oscillation:

- **Activation Threshold**: Overall forecasted congestion $\ge 55\%$. Requires **2 consecutive valid prediction cycles** before triggering.
- **Hysteresis Release Threshold**: Drops out of predictive mode when congestion falls $\le 45\%$, preventing flapping between 54% and 56%.
- **Target-Change Confirmation**: Shifting peak target floor requires **2 consecutive prediction cycles** to suppress transient noise.
- **Dynamic Unmet Demand Allocation**:
  $$\text{UnmetDemand}(f) = \max\left(0, \text{ForecastDemand}(f) - (\text{InboundCars}(f) + \text{StationedCars}(f)) \times \text{Capacity}\right)$$
- **Reserve Availability Guard**: Preserves at least 1 suitable elevator unassigned and idle for unexpected real passenger calls.
- **Stationed Car Management**: Elevators that arrive at target floors remain stationed without issuing redundant movements; their presence counts toward floor capacity coverage.
- **7-Event Continuous Re-Evaluation Lifecycle**:
  Unlike single-shot dispatchers, the positioner re-evaluates allocations on:
  1. `forecast_update`: New LSTM inference available.
  2. `passenger_request`: Passenger summon submitted.
  3. `batch_dispatched`: 2-second batching window flushes.
  4. `elevator_idle_or_arrival`: Passenger drop-off completed or route finished.
  5. `emergency_resolved`: Emergency condition cleared.
  6. `clock_set`: Simulation calendar or time altered.
  7. `dispatch_step`: Periodic simulation cycle.

### 4. Dynamic 2-Second Request Batching & Route Sharing
*File: `backend/batch_dispatcher.py`*

- Collects passenger summons within a **2.0-second sliding batch window**.
- Evaluates candidate cars using:
  - **Compatible Route Sharing**: Summons moving in the same direction along an active elevator's route are batched into a single trip.
  - **Direction-Reversal Penalty**: Imposes heavy penalties on elevators traveling in the opposite direction, favoring idle cars.
  - **Capacity Enforcement**: Rejects batching into cars at maximum occupancy (8 passengers).
  - **Stationary Idle Guard**: Elevators with no committed passengers or targets remain stationary (0 energy expenditure).

### 5. Authoritative Simulation Clock & Dwell Engine
*File: `backend/sim_clock.py`*

- **Dual Mode**:
  - *Live Mode*: Wall-clock elapsed time scaled by speed factor ($1\times, 2\times, 5\times$).
  - *Deterministic Mode*: Discrete simulation steps for repeatable regression testing.
- **Timezone & Calendar Awareness**: Tracks full calendar datetime (`Asia/Kolkata` default), weekday transitions, and midnight rollovers.
- **Dwell Window Engine**: Realistically pauses elevators for **3.0 seconds** during passenger boarding and alighting, simulating door cycles.

### 6. Priority Emergency Dispatching
*File: `backend/emergency_dispatcher.py`*

- **Instant Car Isolation**: Emergency halts immediately clear pending passenger assignments and locks out both RL and predictive dispatchers.
- **Non-Overridable Priority**: Emergency evacuation routes cannot be intercepted by predictive positioning or regular summon requests.
- **Clean Resumption**: Releasing an emergency safely resets car commitments and returns the car to the active dispatch pool.

### 7. Physical Elevator Simulator Environment
*File: `backend/elevator_env.py`*

- Configurable building specifications (Default: 10 floors, 3 elevators, 8-passenger capacity).
- Real kinematics tracking per floor: distance, current floor, destination queues, cabin occupancy, dwell time remaining, and historical energy expenditure.

---

## 🖥️ Interactive Frontend Dashboard

Built with React 18 and Vite:

1. **Shaft & Car Visualizer (`ElevatorShaft.jsx`)**:
   - 10-floor vertical cross-section with smooth elevator transitions.
   - Per-car status badges (`IDLE`, `MOVING UP`, `MOVING DOWN`, `DWELLING`, `EMERGENCY`, `PRE-POSITIONING`).
   - Occupancy indicators showing passenger count and destination pills.
2. **Congestion Meter (`CongestionMeter.jsx`)**:
   - Live gauge displaying $t+5$ building traffic congestion.
   - Dual threshold markers: **55% Activation Threshold** and **45% Release Threshold**.
   - Floor demand distribution bar chart highlighting the peak demand floor.
3. **Simulation Clock Controller (`SimulationTimeControl.jsx`)**:
   - Interactive date & time picker with calendar jump capabilities.
   - Quick presets: *Morning Peak (08:30)*, *Lunch Rush (12:30)*, *Evening Peak (17:30)*, *Night Low (23:00)*.
   - Speed multipliers: $1\times, 2\times, 5\times$, Pause, and Resume.
4. **Passenger Request Panel (`RequestPanel.jsx`)**:
   - Interactive source $\to$ destination summon controls.
   - High-congestion burst traffic generators for stress testing.
   - Emergency halt / resolve switches per elevator.
5. **Live Telemetry & Diagnostics Feed**:
   - Real-time display of decision sources (`q_learning`, `predictive`, `heuristic`).
   - Diagnostic ring-buffer entries detailing trigger events, eligible cars, and unmet demand allocations.

---

## 🔌 REST API Specifications

### System State & Control
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/state` | Full system state, elevator telemetry, predictions, and queues |
| `POST` | `/api/start` | Starts simulator clock and periodic dispatch |
| `POST` | `/api/stop` | Pauses simulator execution |
| `POST` | `/api/reset` | Resets elevator positions, queues, and clock |
| `POST` | `/api/configure` | Reconfigures floors (2–20), elevators (1–5), capacity, and thresholds |

### Passenger Summons & Emergency
| Method | Endpoint | Body Payload | Description |
|---|---|---|---|
| `POST` | `/api/request` | `{"src": int, "dst": int}` | Enqueues a passenger summon request |
| `POST` | `/api/emergency/trigger` | `{"elevator_id": int}` | Locks elevator into emergency state |
| `POST` | `/api/emergency/resolve` | `{"elevator_id": int}` | Clears emergency and restores car |

### Simulation Clock
| Method | Endpoint | Body Payload | Description |
|---|---|---|---|
| `GET` | `/api/clock/status` | — | Retrieves simulation time, speed, and diagnostics |
| `POST` | `/api/clock/set` | `{"time_str": "09:00:00", "date_str": "2026-10-14"}` | Sets calendar date & time |
| `POST` | `/api/clock/speed` | `{"speed": 2.0}` | Updates clock multiplier ($1\times, 2\times, 5\times$) |
| `POST` | `/api/clock/pause` | — | Pauses clock advancement |
| `POST` | `/api/clock/resume`| — | Resumes clock advancement |

---

## 📊 Data Pipeline & Model Training

### 1. Synthetic Dataset Generation
Generates realistic building traffic matching urban office diurnal patterns:
```bash
python generate_training_data_future.py
```
Outputs `backend/training_data_future_5min.csv` containing:
- Chronological time features: `hour`, `minute`, `day_of_week`.
- Per-floor request rates: `floor_req_1` through `floor_req_10`.
- Building state: elevator positions and occupancies.
- Ground truth future targets: `congestion_t5` and `future_demand_f1` to `future_demand_f10`.

### 2. Multi-Output LSTM Training
```bash
cd backend
python train_lstm.py
```
- Fits and exports `backend/saved_model/scaler.pkl`.
- Trains multi-output neural network and saves `backend/saved_model/lstm_weights.keras`.

### 3. Tabular Q-Learning Agent Training
```bash
cd backend
python train_q_agent.py
```
- Runs 2,000 simulated traffic episodes with $\epsilon$-greedy exploration decay.
- Saves optimized state-action table to `backend/saved_model/q_table.pkl`.

---

## 🚀 Installation & Quickstart

### Prerequisites
- Python 3.10+ (Tested on Python 3.12)
- Node.js 18+ and npm

### 1. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/Rishi1240/intelligent-elevator-system-.git
cd intelligent-elevator-system-

# Setup Python virtual environment
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r backend/requirements.txt
```

### 2. Install Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

### 3. Launch Application
You can run both servers via the included batch script:
```bash
start_system.bat
```

Or run them individually in separate terminals:
```bash
# Terminal 1: Backend API
python backend/app.py

# Terminal 2: React Frontend
cd frontend
npm run dev
```

- **Frontend Dashboard**: `http://localhost:3000` (or `http://localhost:5173`)
- **Backend API**: `http://localhost:5000`

---

## 🧪 Automated Test Suite

The project includes **136 automated regression tests** covering all operational constraints, physical edge cases, and continuous re-evaluation scenarios.

Run the entire test suite:
```bash
pytest -v
```

### Test Suite Structure
| Test Suite | Tests | Scope |
|---|---|---|
| `test_predictive_continuous_reevaluation.py` | 10 | Continuous re-evaluation on all 7 triggers, arrival preservation, priority overrides |
| `test_predictive_positioning_high_congestion.py` | 14 | 55% activation threshold, 45% release hysteresis, target switching |
| `test_demand_aware_positioning.py` | 18 | Unmet demand accounting, per-floor distribution, reserve lift availability |
| `test_simulation_clock_control.py` | 13 | Speed scaling, calendar transitions, time-aware feature vectors |
| `test_route_batching.py` | 5 | 2-second batching, capacity overflow, direction reversal protection |
| `test_emergency_priority_full.py` | 10 | Emergency override, isolation, clean restoration |
| `test_idle_stationary.py` | 3 | Strict 0-energy stationary idle guard |
| `test_sim_clock_and_dwell.py` | 8 | Physical dwell windows (3.0s), travel timing |
| `test_dispatch_logic.py` | 4 | Real passenger dispatch and Flask endpoints |
| `test_new_features.py` | 21 | Scaler consistency, model fallback safety, Q-table persistence |

---

## 🛠️ Configuration Reference

Key constants can be configured in `backend/app.py` or updated dynamically via `/api/configure`:

| Parameter | Default | Purpose |
|---|---|---|
| `NUM_FLOORS` | `10` | Total floors in the building (Supported: 2–20) |
| `NUM_ELEVATORS` | `3` | Number of elevator cars (Supported: 1–5) |
| `ELEVATOR_CAPACITY` | `8` | Maximum passenger occupancy per elevator |
| `high_congestion_threshold` | `0.55` | Threshold (55%) to activate predictive pre-positioning |
| `release_threshold` | `0.45` | Hysteresis threshold (45%) to deactivate positioning |
| `confirmation_cycles_required` | `2` | Required consecutive cycles to confirm activation |
| `target_change_confirmation_cycles`| `2` | Required cycles before shifting peak target floor |
| `BATCH_WINDOW_SECONDS` | `2.0` | Grouping window for compatible route batching |
| `DWELL_WINDOW_SECS` | `3.0` | Passenger boarding and alighting door open window |
| `service_capacity_per_elevator` | `4.0` | Expected passenger service capacity per positioning trip |

---

## 📄 License

This project is licensed under the MIT License. See `LICENSE` for details.
