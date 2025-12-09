import math
import numpy as np
from scipy.stats import t
from sklearn.linear_model import LinearRegression

def generate_linear_data(numobs, dim):

	X = t.rvs(df = 2, size = (dim, numobs))
	#X = np.random.normal(0, 1, [dim, numobs]) #
	beta = np.array([1 / np.sqrt(dim)] * dim)
	X = X - np.atleast_2d(np.average(X, axis=1)).T
	precmat = np.linalg.inv(X @ X.T)
	temp_mat = precmat @ X
	temp_mat = X * temp_mat
	hvec = np.squeeze(np.sum(temp_mat, axis = 0))
	rege = LinearRegression(fit_intercept = True).fit(X.T, hvec)
	epsilon = hvec - rege.predict(X.T)
	epsilon = epsilon / np.sqrt(np.sum(epsilon ** 2)) * np.sqrt(numobs)
	Y1 = 4 * X.T @ beta + epsilon
	Y0 = 0
	return X, Y1, Y0, hvec

def generate_data(numobs, holder, sigma):
	X = np.linspace(0, 1, numobs + 1)
	Y = np.absolute(2 * X - 1) + sigma * np.random.normal(0, 1, [numobs + 1,])
	X = np.delete(X, -1)
	Y = np.delete(Y, -1)
	X = np.reshape(X, (1, numobs))
	return X, Y




class linear_regres:
	def __init__(self, X, Y, params):
		self.Xdata = X
		self.Ydata = Y
		self.model = LinearRegression(fit_intercept = True).fit(X.T, Y)
		self.hvec = params['hvec']

	def compute_debias_delta(self):
		residuals = self.Ydata - self.predict(self.Xdata)
		delta = np.dot(self.hvec, residuals) / self.Ydata.shape[0]
		return delta

	def predict(self, X):
		return self.model.predict(X.T)

class regressogram:

	def __init__(self, X, Y, params):
		X = np.squeeze(X)
		sorted_order = X.argsort()
		X = X[sorted_order]
		Y = Y[sorted_order]
		self.holder = params['holder']
		self.numobs = X.shape[0]
		self.numbins = np.ceil( math.pow(self.numobs, 1 / (1 + 2 * self.holder)) ).astype('int')
		self.fitfunc = np.zeros([self.numbins,])
		self.Xdata = X
		self.Ydata = Y
		X_idx = np.floor(self.numbins * X).astype('int')
		for idx in range(self.numbins):
			lower_idx = np.searchsorted(X_idx, idx, side='left')
			upper_idx = np.searchsorted(X_idx, idx, side='right')
			if(lower_idx == upper_idx):
				self.fitfunc[idx] = 0
			else:
				self.fitfunc[idx] = np.average(Y[lower_idx: upper_idx])
		self.fitfunc = self.fitfunc * (1 - math.pow(self.numobs, - self.holder / (1 + 2 * self.holder)) )

	def predict(self, X):
		output = np.zeros([X.shape[1],])
		X = np.squeeze(X)
		findsample_idx = np.searchsorted(self.Xdata, X, side='left')
		findsample_idx = np.minimum(findsample_idx, self.numobs - 1)
		insample = (self.Xdata[findsample_idx] == X)
		output = self.Ydata[findsample_idx]
		X_idx = np.floor(self.numbins * X).astype('int')
		fitted_output = self.fitfunc[X_idx]
		output[insample == 0] = fitted_output[insample == 0]
		return output
