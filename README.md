# Extending PatternBoost with Diversity-Aware Selection and Adaptive Sampling

This project focused on predicting loan default risk using statistical, machine learning, and deep learning models. The objective was to solve a binary classification problem by applying appropriate data preprocessing, feature engineering, regularization techniques, and model evaluation metrics. In addition to comparing predictive models, I developed a credit scorecard based on a logistic regression model to translate the most influential factors into an interpretable risk scoring system.

## Project Report & Additional Documents
 - [View full report]([STAT468_final_paper.pdf](https://github.com/Julioccs95/ELEG605/blob/main/ELEG605_final_report_v2.pdf))


## Skills Demonstrated
- Transformers
- Diversity-centric data selection
- Adaptive Temperature
- Controlled A/B Testing design
- Spectral Graph Theory


## User guide to use it

- Step 1: Download the zip file from the git repository https://github.com/Julioccs95/ELEG605/tree/main
or just clone the directory.

- Step 2: In the loop.py file, you can set the following settings to whatever settings you like. For more information about the parameters, you can read more about it in the report.\

ROUNDS  = 7
SEEDS   = 1000     
KEEP    = 250      
STEPS   = 750      

N_EIG      = 10
K_CLUSTERS = 10    

SEED_SOURCE  = "empty"
SEARCH_MODE  = "two_flip"
SELECT_MODE  = "diverse"
RANDOM_SEED  = 42

PAIR_SAMPLES = 1000   

- Step 3: In the terminal, run `python loop.py`

