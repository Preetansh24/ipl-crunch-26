<!-- Title Animation -->
<div align="center">
  <a href="https://git.io/typing-svg">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=40&pause=1000&color=1D9E75&center=true&vCenter=true&width=800&lines=IPL+CRUNCH+'26+Data+Analytics;Uncovering+The+Silent+Match-Killer;Winning+Through+Data+Science" alt="Typing SVG" />
  </a>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626.svg?&style=for-the-badge&logo=Jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-2C2D72?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black" />
  <img src="https://img.shields.io/badge/SciPy-%230C55A5.svg?style=for-the-badge&logo=scipy&logoColor=%white" />
</p>

---

## 🚀 The Ultimate IPL Analytics Engine

Welcome to the **IPL CRUNCH '26** Data Analytics repository. This project represents a competition-grade, end-to-end data pipeline built to uncover hidden truths within 280,000+ deliveries of IPL history. 

Through robust statistical testing (Point-Biserial correlation, Mann-Whitney U, Chi-Square), this notebook cuts through commentator clichés and proves what *actually* wins T20 matches.

<div align="center">
  <img src="ipl_dashboard.png" alt="IPL Dashboard" width="800" style="border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);"/>
</div>

---

## 🔮 The Surprise Finding: Busting the "Silent Match-Killer"

<img align="right" width="450" src="surprise_finding.png" alt="Surprise Finding Chart">

**The Hypothesis:** *Extras (wides and no-balls) conceded in the death overs (overs 16–20) are the silent killers of IPL matches.*

**The Truth:** We correlated death-over economy and death-over extras with match outcomes. The data completely **busted the myth**. 

- **Death Economy Correlation:** `r = -0.350` (Extremely significant, `p < 0.01`)
- **Death Extras Correlation:** `r = -0.003` (Statistically irrelevant)

We proved that T20 economy rate treats a wide the same as a boundary for a reason—because fundamentally, a run is a run. The narrative of "unforced errors" losing games is vastly overstated compared to simply getting hit for boundaries. The most expensive thing in IPL cricket is not a wide in over 19; it's still a six.

<br clear="all">

---

## 🧠 System Architecture & Workflow

Here is how the data flows from raw CSV to a visually stunning interactive dashboard:

```mermaid
graph TD;
    A[🏏 Raw ipl_data.csv] -->|Pandas Parsing| B(Data Cleaning & Preprocessing)
    B -->|Null Imputation| C{Data Engineering}
    
    C -->|Phase Mapping 1-20| D[Innings Split]
    C -->|Season Standardization| E[Match Summaries]
    
    D --> F((Statistical Engine))
    E --> F
    
    F -->|Chi-Square| G[Toss Impact Analysis]
    F -->|Mann-Whitney U| H[Phase Run Differentials]
    F -->|Point-Biserial r| I[Death-Over 'Myth' Test]
    
    G --> J[(Visual Dashboards)]
    H --> J
    I --> J
    
    J -->|Matplotlib Render| K[PNG / PDF Exports]
    J -->|Jupyter NBFormat| L[Competition Notebook]
    
    classDef primary fill:#1D9E75,stroke:#fff,stroke-width:2px,color:#fff;
    classDef secondary fill:#378ADD,stroke:#fff,stroke-width:2px,color:#fff;
    classDef accent fill:#D85A30,stroke:#fff,stroke-width:2px,color:#fff;
    
    class A,J,K,L primary;
    class F,G,H,I accent;
    class B,C,D,E secondary;
```

---

## 🛠️ Step-by-Step Setup Guide

Ready to dive into the data yourself? Here is how to replicate this environment in under 2 minutes.

### 1. Prerequisites
Ensure you have Python 3.9+ installed on your machine.

### 2. Clone the Repository
```bash
git clone https://github.com/yourusername/ipl-crunch-26.git
cd ipl-crunch-26
```

### 3. Install Dependencies
Ensure you install the core data science stack required for the analysis:
```bash
pip install pandas numpy matplotlib seaborn scipy nbformat jupyter
```

### 4. Run the Analytics Engine
To automatically generate the Jupyter Notebook and output all High-Res PNGs/PDFs, run the master script:
```bash
python generate_new_surprise.py
python run_analysis.py
```

### 5. Launch the Notebook
To view the interactive, competition-ready notebook:
```bash
jupyter notebook ipl_crunch_analysis.ipynb
```

---

## 🏆 What's Included?

When you pull this repository, you get a fully functional, automated pipeline:

| Asset | Description | Status |
|---|---|---|
| 📓 `ipl_crunch_analysis.ipynb` | The final formatted, exhaustive Jupyter notebook. | ✅ Ready |
| 📊 `ipl_dashboard.pdf/png` | The 2x3 Master Presentation Dashboard. | ✅ Ready |
| 📉 `surprise_finding.png` | Scatter & Bar visual busting the Extras myth. | ✅ Ready |
| 🏏 `players_chart.png` | Strike Rate / Economy gradients for Top 5 Players. | ✅ Ready |
| ⚙️ `generate_new_surprise.py` | The raw Python engine driving the visual generation. | ✅ Ready |

---

<div align="center">
  <i>Crafted with precision for IPL CRUNCH '26. Data sourced from Cricsheet.org.</i><br>
  <img src="https://capsule-render.vercel.app/api?type=waving&color=1D9E75&height=100&section=footer"/>
</div>
