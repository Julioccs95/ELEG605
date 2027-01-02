# Extending PatternBoost with Diversity-Aware Selection and Adaptive Sampling

For this project, I decided to revisit a previous research project on applying PatternBoost in spectral graph theory. PatternBoost is a framework used to find counterexamples to mathematical conjectures by, in our case, passing graphs into a local search algorithm and selecting the best-scoring graphs based on a reward function. Then, we pass the best-scoring graphs to a transformer (LLM) for training so that we can generate graphs with similar characteristics, which are subsequently passed into the local search algorithm. We repeat this process of local search and transformer-based graph generation until the specified number of rounds is completed.

I wanted to extend this project to address an existing bottleneck in which the framework may plateau at a local maximum, repeatedly selecting the same set of high-scoring graphs across iterations. To address this issue, I introduced diversity into both the selection and generation phases of the framework.

## Project Report & Additional Documents
 - [View full report](https://github.com/Julioccs95/ELEG605/blob/main/ELEG605_final_report_v2.pdf)


## Skills Demonstrated
- Transformers
- Diversity-centric data selection
- Adaptive Temperature
- Controlled A/B Testing design
- Spectral Graph Theory


## User guide to use it

- Step 1: Download the zip file from the git repository https://github.com/Julioccs95/ELEG605/tree/main
or just clone the directory.

- Step 2: In the loop.py file, you can set the following settings to whatever settings you like. For more information about the parameters, you can read more about it in the report.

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

