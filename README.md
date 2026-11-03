# LABEEB | لبيب

### Adaptive Tiny Deep Learning for Smart Water Desalination

**Intelligence That Adapts. Efficiency That Matters.**

## Overview

LABEEB is an adaptive AI system for water desalination. It uses a small TinyDL model for routine predictions and a larger Deep Learning model when needed.

It also selects where computation should run based on available resources and renewable-energy conditions.

## Research Question

Can an adaptive TinyDL system maintain accurate desalination performance prediction while reducing unnecessary AI 
computation by choosing between a small and a larger model and scheduling the computation according to available 
resources and renewable-energy conditions? 

## Methodology

- **Prediction Task:** Predict permeate flow rate (fresh-water production).
- **Dataset:** NREL Experimental Wave Desalination Dataset.
- **TinyDL Method:** Knowledge distillation using a teacher and student model.
- **Adaptive Model Selection:** Choose between TinyDL and the larger model based on prediction reliability.
- **Resource-Aware Scheduling:** Select computing nodes based on energy availability, battery level, workload, and computing capacity.

## Evaluation

- Prediction accuracy (MAE, RMSE)
- Model size and parameter count
- Inference latency and computational cost
- TinyDL vs. teacher model performance
- Fixed baseline vs. LABEEB

## Project Status

Proposal stage.

## Course Information

**Course:** CS4085 — Deep Learning  
**University:** Effat University  
**Instructor:** Dr. Naila Marir  
**Semester:** Fall 2026
