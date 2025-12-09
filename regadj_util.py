import numpy as np

def split_data(X, Y, e_fit, e_smean, e_group):
	[dim, numobs] = X.shape
	randtemp = np.random.uniform(0, 1, [numobs,])
	fit_seq = (randtemp < e_fit / e_group)
	smean_seq = (randtemp > 1 - e_smean / e_group)
	X_fit = X[:, fit_seq > 0]
	Y_fit = Y[fit_seq > 0]
	X_smean = X[:, smean_seq > 0]
	Y_smean = Y[smean_seq > 0]
	return X_fit, Y_fit, X_smean, Y_smean

def deco_estimator(X, Y, T, e_treat, e_fit, regres_method, params):
	e_control = 1 - e_treat
	numobs = X.shape[1]
	e_smean = (e_treat - e_fit) / (1 - e_fit)
	e_smeanbar = (e_control - e_fit) / (1 - e_fit)
	X_treated = X[:, (T > 0)]
	Y_treated = Y[(T > 0)]
	X_controlled = X[:, (T == 0)]
	Y_controlled = Y[(T == 0)]
	X_fit_treated, Y_fit_treated, X_smean_treated, Y_smean_treated = split_data(X_treated, Y_treated, e_fit, e_smean, e_treat)
	model_treated = regres_method(X_fit_treated, Y_fit_treated, params[1])
	Y_predict_treated = model_treated.predict(X)
	X_fit_control, Y_fit_control, X_smean_control, Y_smean_control = split_data(X_controlled, Y_controlled, e_fit, e_smeanbar, 1 - e_treat)
	model_control = regres_method(X_fit_control, Y_fit_control, params[0])
	Y_predict_control = model_control.predict(X)
	tauhat = 1 / (numobs * e_smean) * np.sum(Y_smean_treated - model_treated.predict(X_smean_treated)) - 1 / (numobs * e_smeanbar) * np.sum(Y_smean_control - model_control.predict(X_smean_control)) + np.average(Y_predict_treated - Y_predict_control)
	vhatsq = 1 / (numobs * e_smean) * np.sum( (Y_smean_treated - model_treated.predict(X_smean_treated)) ** 2 ) + 1 / (numobs * e_smeanbar) * np.sum( (Y_smean_control - model_control.predict(X_smean_control)) ** 2 )
	return tauhat, vhatsq / numobs

def direct_ra(X, Y, T, e_treat, e_fit, regres_method, params):
	e_control = 1 - e_treat
	numobs = X.shape[1]
	X_treated = X[:, (T > 0)]
	Y_treated = Y[(T > 0)]
	X_controlled = X[:, (T == 0)]
	Y_controlled = Y[(T == 0)]
	model_treated = regres_method(X_treated, Y_treated, params[1])
	Y_predict_treated = model_treated.predict(X)
	model_control = regres_method(X_controlled, Y_controlled, params[0])
	Y_predict_control = model_control.predict(X)
	tauhat = 1 / (numobs * e_treat) * np.inner(Y - Y_predict_treated, T) - 1 / (numobs * e_control) * np.inner(Y - Y_predict_control, 1 - T) + np.average(Y_predict_treated - Y_predict_control)
	err_treated = Y_treated - Y_predict_treated[T > 0]
	err_control = Y_controlled - Y_predict_control[T == 0]
	if('hvec' in params[0]):
		err_treated = err_treated / (1 - params[1]['hvec'])
		err_control = err_control / (1 - params[0]['hvec'])
	vhatsq = np.sum(err_treated ** 2) / (numobs * e_treat) + np.sum(err_control ** 2) / (numobs * e_control)
	return tauhat, vhatsq / numobs

def debiased_ra(X, Y, T, e_treat, e_fit, regres_method, params):
	e_control = 1 - e_treat
	numobs = X.shape[1]
	X_treated = X[:, (T > 0)]
	Y_treated = Y[(T > 0)]
	X_controlled = X[:, (T == 0)]
	Y_controlled = Y[(T == 0)]
	model_treated = regres_method(X_treated, Y_treated, params[1])
	Y_predict_treated = model_treated.predict(X)
	model_control = regres_method(X_controlled, Y_controlled, params[0])
	Y_predict_control = model_control.predict(X)
	delta = (1 - e_treat) / e_treat * model_treated.compute_debias_delta() - e_treat / (1 - e_treat) * model_control.compute_debias_delta()
	tauhat = 1 / (numobs * e_treat) * np.inner(Y - Y_predict_treated, T) - 1 / (numobs * e_control) * np.inner(Y - Y_predict_control, 1 - T) + np.average(Y_predict_treated - Y_predict_control) + delta
	err_treated = Y_treated - Y_predict_treated[T > 0]
	err_control = Y_controlled - Y_predict_control[T == 0]
	if('hvec' in params[0]):
		err_treated = err_treated / (1 - params[1]['hvec'])
		err_control = err_control / (1 - params[0]['hvec'])
	vhatsq = np.sum(err_treated ** 2) / (numobs * e_treat) + np.sum(err_control ** 2) / (numobs * e_control)
	return tauhat, vhatsq / numobs

def diff_in_mean(X, Y, T, e_treat):
	numobs = X.shape[1]
	e_control = 1 - e_treat
	tauhat = np.inner(Y, T) / (numobs * e_treat)  - np.inner(Y, 1 - T) / (numobs * e_control)
	vhatsq = np.inner(Y ** 2, T) / (numobs * e_treat) + np.inner(Y ** 2, 1 - T) / (numobs * e_control)
	return tauhat, vhatsq / numobs
