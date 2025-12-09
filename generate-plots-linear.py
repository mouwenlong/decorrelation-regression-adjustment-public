import numpy as np
import numpy.linalg as la
import pickle
import matplotlib.pyplot as plt


gamma_seq = [0.6, 0.667, 0.733, 0.8]
gamma_name_seq = ["0.6", "0.667", "0.733", "0.8"]

seq_len = 9
numobs_seq = np.array( [100 * (2 ** i) for i in range(seq_len)])
mc_repeat = 100
z = 1.96
e_treat = 0.5

for i in range(4):
	gamma = gamma_seq[i]
	dimension_seq = np.ceil(numobs_seq ** gamma).astype('int')
	filename = "linear-" + gamma_name_seq[i] + "-new.pkl"
	[true_ate_seq, dc_seq, direct_seq, dim_seq, debias_seq, dc_var_seq, direct_var_seq, dim_var_seq, debias_var_seq] = pickle.load(open(filename, 'rb'))


	e_fit_seq = np.sqrt(dimension_seq / numobs_seq)
	e_fit_seq = np.minimum(e_fit_seq, 0.25)
	e_smean_seq = (e_treat - e_fit_seq) / (1 - e_fit_seq)
	e_smean_seq = np.outer(e_smean_seq, np.ones([mc_repeat,]))
	

	dc_mse = np.sum( (dc_seq - true_ate_seq) ** 2, axis = 1) / mc_repeat
	direct_mse = np.sum( (direct_seq - true_ate_seq) ** 2, axis = 1) / mc_repeat
	dim_mse = np.sum( (dim_seq - true_ate_seq) ** 2, axis = 1) / mc_repeat
	debias_mse = np.sum( (debias_seq - true_ate_seq) ** 2, axis = 1) / mc_repeat

	plt.loglog(numobs_seq, dc_mse, "ro-", label=r'Risk for the estimator $\widehat\tau_{\mathrm{dc}}$')
	plt.loglog(numobs_seq, direct_mse, "g^--", label=r'Risk for the estimator $\widehat\tau_{\mathrm{adj}}$')
	plt.loglog(numobs_seq, dim_mse, "b*-.", label=r'Risk for the estimator $\widehat\tau_{\mathrm{DIM}}$')
	plt.loglog(numobs_seq, debias_mse, "kv-.", label=r'Risk for the estimator $\widehat\tau_{\mathrm{debias}}$')

	plt.xlabel(r'Sample size $n$')
	plt.ylabel(r'Mean squared error')
	plt.legend(loc = 'best')
	plt.title(r'MSE for linear regression adjustments with $\frac{\log d}{\log n} = $' + gamma_name_seq[i])
	
	plt.tight_layout()
	plt.grid(True, which='both', color='#CBCBCB',linewidth=0.5)
	plt.savefig('plot-linear-' + gamma_name_seq[i] + '.pdf')
	plt.clf()


	dc_lower_seq = dc_seq - np.sqrt(dc_var_seq / e_smean_seq) * z
	direct_lower_seq = direct_seq - np.sqrt(direct_var_seq / e_treat) * z
	dim_lower_seq = dim_seq - np.sqrt(dim_var_seq / e_treat) * z
	debias_lower_seq = debias_seq - np.sqrt(debias_var_seq / e_treat) * z

	dc_upper_seq = dc_seq + np.sqrt(dc_var_seq / e_smean_seq) * z
	direct_upper_seq = direct_seq + np.sqrt(direct_var_seq / e_treat) * z
	dim_upper_seq = dim_seq + np.sqrt(dim_var_seq / e_treat) * z
	debias_upper_seq = debias_seq + np.sqrt(debias_var_seq / e_treat) * z

	dc_coverage = np.sum( (dc_lower_seq <= true_ate_seq) * 1 * (dc_upper_seq >= true_ate_seq) * 1, axis = 1) / mc_repeat
	direct_coverage = np.sum( (direct_lower_seq <= true_ate_seq) * 1 * (direct_upper_seq >= true_ate_seq) * 1, axis = 1) / mc_repeat
	dim_coverage = np.sum( (dim_lower_seq <= true_ate_seq) * 1 * (dim_upper_seq >= true_ate_seq) * 1, axis = 1) / mc_repeat
	debias_coverage = np.sum( (debias_lower_seq <= true_ate_seq) * 1 * (debias_upper_seq >= true_ate_seq) * 1, axis = 1) / mc_repeat

	plt.semilogx(numobs_seq, dc_coverage, "ro-", label=r'Coverage for the estimator $\widehat\tau_{\mathrm{dc}}$')
	plt.semilogx(numobs_seq, direct_coverage, "g^--", label=r'Coverage for the estimator $\widehat\tau_{\mathrm{adj}}$')
	plt.semilogx(numobs_seq, dim_coverage, "b*-.", label=r'Coverage for the estimator $\widehat\tau_{\mathrm{DIM}}$')
	plt.semilogx(numobs_seq, debias_coverage, "kv-.", label=r'Coverage for the estimator $\widehat\tau_{\mathrm{debias}}$')
	
	plt.xlabel(r'Sample size $n$')
	plt.ylabel(r'Coverage rate')
	plt.legend(loc = 'best')
	plt.title(r'Coverage rates for linear regression adjustments with $\frac{\log d}{\log n} = $' + gamma_name_seq[i])
	
	plt.tight_layout()
	plt.grid(True, which='both', color='#CBCBCB',linewidth=0.5)
	plt.savefig('plot-linear-coverage-' + gamma_name_seq[i] + '.pdf')
	plt.clf()

	dc_length = np.sum( dc_upper_seq - dc_lower_seq, axis = 1) / mc_repeat
	direct_length = np.sum( direct_upper_seq - direct_lower_seq, axis = 1) / mc_repeat
	dim_length = np.sum( dim_upper_seq - dim_lower_seq, axis = 1) / mc_repeat
	debias_length = np.sum( debias_upper_seq - debias_lower_seq, axis = 1) / mc_repeat

	plt.semilogx(numobs_seq, dc_length, "ro-", label=r'Length of CI for $\widehat\tau_{\mathrm{dc}}$')
	plt.semilogx(numobs_seq, direct_length, "g^--", label=r'Length of CI for $\widehat\tau_{\mathrm{adj}}$')
	plt.semilogx(numobs_seq, dim_length, "b*-.", label=r'Length of CI for $\widehat\tau_{\mathrm{DIM}}$')
	plt.semilogx(numobs_seq, debias_length, "kv-.", label=r'Length of CI for $\widehat\tau_{\mathrm{debias}}$')
	
	plt.xlabel(r'Sample size $n$')
	plt.ylabel(r'Length of CI')
	plt.legend(loc = 'best')
	plt.title(r'Lengths of CI for linear regression adjustments with $\frac{\log d}{\log n} = $' + gamma_name_seq[i])

	plt.tight_layout()
	plt.grid(True, which='both', color='#CBCBCB',linewidth=0.5)
	plt.savefig('plot-linear-length-' + gamma_name_seq[i] + '.pdf')
	plt.clf()


	dc_bias = np.sum( (dc_seq - true_ate_seq), axis = 1) / mc_repeat
	direct_bias = np.sum( (direct_seq - true_ate_seq), axis = 1) / mc_repeat
	dim_bias = np.sum( (dim_seq - true_ate_seq), axis = 1) / mc_repeat
	debias_bias = np.sum( (debias_seq - true_ate_seq), axis = 1) / mc_repeat
	
	plt.semilogx(numobs_seq, dc_bias, "ro-", label=r'Bias of the estimator $\widehat\tau_{\mathrm{dc}}$')
	plt.semilogx(numobs_seq, direct_bias, "g^--", label=r'Bias of the estimator $\widehat\tau_{\mathrm{adj}}$')
	plt.semilogx(numobs_seq, dim_bias, "b*-.", label=r'Bias of the estimator $\widehat\tau_{\mathrm{DIM}}$')
	plt.semilogx(numobs_seq, debias_bias, "kv-.", label=r'Bias of the estimator $\widehat\tau_{\mathrm{debias}}$')
	
	plt.xlabel(r'Sample size $n$')
	plt.ylabel(r'Bias')
	plt.legend(loc = 'best')
	plt.title(r'Bias linear regression adjustments with $\frac{\log d}{\log n} = $' + gamma_name_seq[i])

	plt.tight_layout()
	plt.grid(True, which='both', color='#CBCBCB',linewidth=0.5)
	plt.savefig('plot-linear-bias-' + gamma_name_seq[i] + '.pdf')
	plt.clf()
