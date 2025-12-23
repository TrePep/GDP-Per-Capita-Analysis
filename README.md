# Determinants of GDP Per Capita: Data Mining Analysis

## Overview
This project employs advanced data mining methodologies to evaluate potential influences on GDP per capita using global datasets spanning from 1960 to 2024. By integrating statistical, econometric, and machine learning techniques (Random Forest, LASSO, Panel Data Regression), the study aims to distinguish between economic and social drivers of national wealth.

## Key Findings
- **Structural Determinants:** Energy consumption, Life Expectancy, and Education are the strongest predictors of GDP per capita levels.
- **Growth Drivers:** Improvements in Life Expectancy and poverty reduction are the most significant predictors of economic *growth* (changes in GDP).
- **Methodology:** The project uses a hybrid approach combining Random Forest Regression (for non-linear prediction) and Fixed-Effects Panel Regression (for causal inference).

## File Structure
```
SemesterProject/
│
├── gdp_analysis.py                                     # Main analysis script
├── requirements.txt                                    # Python dependencies
├── README.md                                           # Project documentation
│
├── Data/                                               # Cleaned and standardized datasets
│   ├── GDP.csv
│   ├── Population.csv
│   ├── life-expectancy.csv
│   └── plots/                                          # Generated figures and graphs
│
├── preprocessing/                                      # Scripts used to clean and format raw data
│   ├── ConvertAllCSVs.py
│   └── ...
│
├── MisformattedData/                                   # Original raw data files
│
├── Determinants_of_GDP_Per_Capita_Data_Mining_Analysis.pdf  # Final Research Paper
└── Determinants_of_GDP_Per_Capita_Presentation.pptx         # Project Presentation
```

## Setup and Usage

1.  **Install Dependencies:**
    Ensure you have Python installed. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Analysis:**
    Execute the main script to perform the analysis and generate plots:
    ```bash
    python gdp_analysis.py
    ```
    The script will:
    - Load and prepare data from the `Data/` folder.
    - Perform descriptive and correlation analysis.
    - Train a Random Forest model.
    - Run Panel Data Regressions (Fixed Effects, First Difference).
    - Save visualizations to `Data/plots/`.

## Data Sources
The analysis utilizes publicly available datasets covering 218 countries (1960-2024). Key variables include:
- GDP per Capita (Target)
- Energy Consumption
- Education (Average Years of Schooling)
- Life Expectancy
- Government Expenditure
- Exports/Imports
- Poverty Rates
- Population

## Author
Tre Pepper
