# Simulation code for *A decorrelation method for general regression adjustment in randomized experiments*

## Repo structure

The main file is `regadj_util.py`, which contains python code for abstract (decorrelated) regression adjustment methods.
- `deco_estimator`: decorrelated regression adjustment method in the paper.
- `direct_ra`: direct regression adjustment method without decorrelation.
- `debiased_ra`: debiased regression adjustment method by Lei and Ding (2018), specialized to linear regression.
- `diff_in_mean`: the naive difference-in-mean estimator.


The rest of this repo is used for testing.
- `regression_util.py`: auxiliary file for concrete instantiation of regression estimators.
- `run_simu_nonpar.py`, `run_simu_linear.py`: test codes that run simulation for nonparametric smooth classes and linear regression settings.
- `generate-plots-nonpar.py`, `generate-plots-linear.py`: generating the corresponding plots.

## Usage

`tauhat, vhat = deco_estimator(X, Y, T, e_treat, e_fit, regres_method, params)`

**Parameters:**
- `X`: d-by-n numpy matrix, covariates
- `Y`: n-dimensional numpy array, outcomes
- `T`: n-dimensional numpy array with binary values, 1 for treated and 0 for control
- `e_treat`: scalar in (0, 1), the probability of assigning treatment.
- `e_fit`: scalar in (0, 1), probability of including a unit in the sub-sampled data to fit the regression function; must be smaller than both `e_treat` and `1 - e_treat`.
- `regres_method`: a python class, the regression method being used. The class must contain an initialization function `__init__(self, X, Y, params)` that fits the model using data `(X, Y)` and tuning parameters `params`. Additionally, the class must contain a function `predict(X)` that outputs the predicted value at input `X`.
- `params`: tuning parameters in `regres_method`; this can be method-specific.

**Output:**
- `tauhat`: estimated average treatment effect.
- `vhat`: estimated variance for the estimator.

## To test the code

- Run `run_simu_nonpar.py` or `run_simu_linear.py` to generate the simulation result data.
- Run `generate-plots-nonpar.py` or `generate-plots-linear.py` to generate plots from the data files.
