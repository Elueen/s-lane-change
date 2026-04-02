# SGTDM

**SGTDM** is a structured game-theoretic decision model for interactive lane-change decision-making in mixed traffic.

This repository contains a cleaned research codebase for:
- lane-change episode construction from **highD** and **NGSIM**
- offline evaluation of **SGTDM** and baseline methods
- closed-loop **SUMO** simulation for safety, efficiency, comfort, and lane-change behaviour analysis

## Highlights

- Structured payoff design with interpretable components
- Context-adaptive utility modulation
- Differentiable game-theoretic reasoning
- Offline evaluation on highway trajectory datasets
- Closed-loop simulation in SUMO

## Repository Structure

```text
src/data/          data preprocessing, episode extraction, validation
src/models/        SGTDM and baseline scripts
src/eval/          prediction export, calibration, and metric computation
simulation/sumo/   SUMO network and route configuration files
simulation/controllers/  simulation controllers and collection scripts
simulation/analysis/     simulation analysis scripts
assets/            figures and qualitative case-study plots
archive/           historical and exploratory code not in the cleaned main pipeline