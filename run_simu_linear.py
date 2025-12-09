import numpy as np
import pickle as pkl
import regadj_util as util
import regression_util
import math
from tqdm import trange

seq_len = 9
numobs_seq = np.array( [100 * (2 ** i) for i in range(seq_len)])
dimension_seq = np.ceil( (numobs_seq ** 0.6) ).astype('int')
mc_repeat = 100
true_ate_seq = np.zeros([seq_len, mc_repeat])
dc_seq = np.zeros([seq_len, mc_repeat])
direct_seq = np.zeros([seq_len, mc_repeat])
dim_seq = np.zeros([seq_len, mc_repeat])
debiased_seq = np.zeros([seq_len, mc_repeat])


dc_var_seq = np.zeros([seq_len, mc_repeat])
direct_var_seq = np.zeros([seq_len, mc_repeat])
dim_var_seq = np.zeros([seq_len, mc_repeat])
debiased_var_seq = np.zeros([seq_len, mc_repeat])

e_treat = 0.5

for idx in range(seq_len):
	numobs = numobs_seq[idx]
	dimension = dimension_seq[idx]
	e_fit = np.sqrt(dimension / numobs)
	if(e_fit > 0.25):
		e_fit = 0.25
	print(numobs, dimension, e_fit)
	for i in trange(mc_repeat):
		X, Y1, Y0, hvec = regression_util.generate_linear_data(numobs, dimension)
		T = np.random.binomial(1, e_treat, [numobs,])
		true_ate_seq[idx, i] = np.average(Y1) - np.average(Y0)
		Y_obs = Y1 * T + Y0 * (1 - T)
		params = [{"hvec" : hvec[T == 0]}, {"hvec": hvec[T > 0]} ]
		dc_seq[idx, i], dc_var_seq[idx, i] = util.deco_estimator(X, Y_obs, T, e_treat, e_fit, regression_util.linear_regres, params)
		direct_seq[idx, i], direct_var_seq[idx, i] = util.direct_ra(X, Y_obs, T, e_treat, e_fit, regression_util.linear_regres, params)
		debiased_seq[idx, i], debiased_var_seq[idx, i] = util.debiased_ra(X, Y_obs, T, e_treat, e_fit, regression_util.linear_regres, params)
		dim_seq[idx, i], dim_var_seq[idx, i] = util.diff_in_mean(X, Y_obs, T, e_treat)
	print( sum( (dc_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat, sum( (direct_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat, sum( (debiased_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat, sum( (dim_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat )

pkl.dump([true_ate_seq, dc_seq, direct_seq, dim_seq, debiased_seq, dc_var_seq, direct_var_seq, dim_var_seq, debiased_var_seq], open('./linear-0.6-new.pkl', 'wb'))
