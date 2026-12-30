# Anemia Classification System (Fuzzy Mamdani)

An interactive educational web application built with **Streamlit** that classifies anemia types and severity levels using **Fuzzy Mamdani** logic based on hematology lab parameters.

**Live demo:** https://klasifikasi-anemia-app.streamlit.app/

## Screenshots

![Anemia Classification App](docs/screenshots/home.png)

## Features

- **Hematology Input Analysis**: Accepts Hemoglobin (Hb), Mean Corpuscular Volume (MCV), and Mean Corpuscular Hemoglobin Concentration (MCHC).
- **Anemia Type Classification**: Identifies Microcytic Hypochromic, Microcytic Normochromic, Normocytic Normochromic, and Macrocytic patterns.
- **Severity Assessment**: Evaluates severity across Normal, Mild, Moderate, and Severe levels using Fuzzy Mamdani inference.
- **Interactive Visualizations**: Displays fuzzy membership functions, radar charts, and simulated distribution plots with Plotly.
- **Medical Reference Section**: Includes WHO thresholds, anemia classifications, and hematology literature references.

### App Navigation

| Page | Purpose |
|---|---|
| Input & Classification | Enter patient Hb, MCV, and MCHC values to view classification results |
| Fuzzy Visualization | Inspect fuzzy membership functions |
| Distribution Analysis | View patient position within simulated distribution charts |
| Medical Information | Reference normal values, classifications, and WHO guidelines |

## Tech Stack

- **Language**: Python 3.10 / 3.11
- **Web Framework**: Streamlit
- **Fuzzy Logic**: `scikit-fuzzy`
- **Data & Visualization**: NumPy, Pandas, Plotly

## Getting Started

### Prerequisites
- Python 3.10 or 3.11 (recommended for pinned `numpy==1.26.4` compatibility)

### 1. Clone and create a virtual environment
```bash
git clone https://github.com/Feyr9z/klasifikasi-anemia-streamlit.git
cd klasifikasi-anemia-streamlit
python -m venv venv
```

### 2. Activate the environment and install dependencies
- **Linux / macOS**:
  ```bash
  source venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows**:
  ```bash
  venv\Scripts\activate
  pip install -r requirements.txt
  ```

### 3. Run the application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

## Disclaimer

This application is intended for **educational and simulation purposes only** and is not a substitute for professional medical diagnosis. Always consult a qualified healthcare professional.

---

Built by Muhammad Arief Prasmari — https://prasmari.my.id
