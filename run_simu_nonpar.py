import numpy as np
import pickle as pkl
import regadj_util as util
import regression_util
import math
from tqdm import trange

seq_len = 13
sigma = 1/3
holder = 0.4
numobs_seq = [100 * (2 ** i) for i in range(seq_len)]
mc_repeat = 100
true_ate_seq = np.zeros([seq_len, mc_repeat])
dc_seq = np.zeros([seq_len, mc_repeat])
direct_seq = np.zeros([seq_len, mc_repeat])
dim_seq = np.zeros([seq_len, mc_repeat])

dc_var_seq = np.zeros([seq_len, mc_repeat])
direct_var_seq = np.zeros([seq_len, mc_repeat])
dim_var_seq = np.zeros([seq_len, mc_repeat])

e_treat = 0.5

for idx in range(seq_len):
	numobs = numobs_seq[idx]
	e_fit = math.pow(numobs, - 1 / (2 + 1 / holder))
	if(e_fit > 0.25):
		e_fit = 0.25
	print(numobs, e_fit)
	for i in trange(mc_repeat):
		X, Y = regression_util.generate_data(numobs, holder, sigma)
		T = np.random.binomial(1, e_treat, [numobs,])
		true_ate_seq[idx, i] = np.average(Y)
		Y_obs = Y * T
		params = [{"holder" : holder}, {"holder" : holder}]
		dc_seq[idx, i], dc_var_seq[idx, i] = util.deco_estimator(X, Y_obs, T, e_treat, e_fit, regression_util.regressogram, params)
		direct_seq[idx, i], direct_var_seq[idx, i] = util.direct_ra(X, Y_obs, T, e_treat, e_fit, regression_util.regressogram, params)
		dim_seq[idx, i], dim_var_seq[idx, i] = util.diff_in_mean(X, Y_obs, T, e_treat)
	print( sum( (dc_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat, sum( (direct_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat, sum( (dim_seq[idx, :] - true_ate_seq[idx, :]) ** 2) / mc_repeat )

pkl.dump([true_ate_seq, dc_seq, direct_seq, dim_seq, dc_var_seq, direct_var_seq, dim_var_seq], open('./holder-0.4.pkl', 'wb'))
