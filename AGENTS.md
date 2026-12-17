# Gait-Based Continuous Authentication — Master's Thesis Project

## Context (read this first)

This is the codebase for a Master's thesis at Peter the Great St. Petersburg
Polytechnic University (Institute of Computer Sciences and Cybersecurity,
School of Cyber-Physical Systems, programme 09.04.01_17 "Intelligent
Systems"). Supervisor: Rasskazova Albina Nikolaevna. Programme director:
E. S. Gebel.

Thesis topic: Intelligent System for Continuous Smartphone User
Authentication Based on Gait Biometrics (Gait Analysis).

Goal: a neural network model that identifies the device owner in the
background from accelerometer/gyroscope data, to improve smartphone data
security. Target: >85% accuracy distinguishing owner vs. stranger from a
10-second gait fragment, deployed as an Android stub service via
TensorFlow Lite.

## Approved R&D plan (by semester, from the individual plan)

| Semester | Tasks | Deliverable | Deadline |
|---|---|---|---|
| 1 — done | Literature review & patent search; analysis of continuous authentication methods and NN architectures for gait analysis | R&D Report | 2025-12-30 |
| 2 — in progress, see status below | Data preparation/synthesis (WISDM/UCI HAR); signal preprocessing & segmentation algorithms; CNN-LSTM architecture design | Interim report | 2026-04-30 (passed — this is a late/makeup submission, "допса") |
| 3 — not started, not current focus | Model training & software implementation; XAI integration (Grad-CAM/SHAP) | Published paper | 2026-10-15 |
| 4 — not started | Model optimization (TFLite); Android app; field testing on volunteers; dissertation layout | Android-application | 2026-12-20 |

(Final thesis editing due 2027-03-10, pre-defense due 2027-04-01 — far out, not relevant yet.)

## Current status

- Semester 1: Literature Review is complete (not part of this repo).
- Semester 2: `src/data_loader.py`, `src/preprocessing.py`,
  `src/augmentation.py`, `src/model.py` implement all three Semester 2
  tasks and pass unit tests (`tests/test_pipeline.py`) against the
  built-in **synthetic** data generator. They have NOT yet been run
  against real WISDM/UCI HAR data, and the CNN-LSTM model has not been
  trained — this code was written in a sandbox with no internet access
  and no TensorFlow installed, so `model.py` was only syntax-checked,
  never executed.
- `Interim_Report_Semester2.docx` documents this work but still has
  `[Your Full Name]` and `[GitHub link]` placeholders to fill in.

## What "closing Semester 2" still requires

1. Download WISDM and/or UCI HAR (see `data/README.md`) and verify
   `load_wisdm` / `load_uci_har` actually parse the real files correctly.
2. `pip install -r requirements.txt` (this is where TensorFlow actually
   gets installed and can finally be tested).
3. Re-run `pytest tests/ -v` — should still pass, now with TensorFlow
   available too.
4. Push this repo to GitHub, fill the link into the Interim Report.
5. Fill in the student's name in the report and in the individual plan
   (report and individual plan itself is not in this repo).

## Explicitly out of scope for now

Semester 3 (model training, XAI integration, 2026-10-15 deadline) is
deliberately NOT the current focus — the student asked to finish closing
Semester 2 first before thinking about Semester 3. Don't pull Semester 3
work into scope unless explicitly asked.

## Working style

- This is an academic deliverable that may need to be explained/defended
  to a supervisor — keep code readable and comment *why* a choice was
  made (tie back to the literature review's reasoning where relevant),
  not just what the code does.

## Thesis's theme
I. Тема: Интеллектуальная система непрерывной аутентификации пользователя смартфона на основе биометрии походки (Gait Analysis)
1. Цель исследования: Разработать нейросетевую модель, способную идентифицировать владельца устройства в фоновом режиме по данным акселерометра и гироскопа для повышения безопасности данных.
2. Задачи исследования:
Изучить методы обработки сигналов инерциальных датчиков (IMU).
Спроектировать архитектуру глубокой нейросети (CNN-LSTM) для классификации временных рядов.
Разработать методику аугментации данных (добавление шума, изменение темпа ходьбы) для повышения устойчивости модели.
Оценить влияние частоты дискретизации датчиков на энергопотребление и точность классификации.
3. Ссылка на использование синтетических данных: Можно использовать классический открытый датасет WISDM или UCI HAR Dataset. Для синтеза новых данных можно использовать скрипты, имитирующие различные типы движений: WISDM Dataset (Activity Recognition)
4. Методология исследования: Сбор/выгрузка первичных сигналов → Сегментация данных (скользящее окно) → Обучение классификатора → Тестирование на «чужих» паттернах (Anomaly Detection) → Оптимизация под Android (TensorFlow Lite).
5. Ожидаемые результаты исследования: Модель, способная с точностью >85% отличить владельца от постороннего человека по 10-секундному фрагменту ходьбы, интегрированная в сервис-заглушку на Android.
