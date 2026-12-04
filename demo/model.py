import numpy as np
from scipy.linalg import expm


def kernel_matrix(Z_u, sigma):
    diff = Z_u[:, :, np.newaxis] - Z_u[:, np.newaxis, :]
    K = np.exp(-np.sum(diff**2, axis=0) / (2 * sigma**2))
    return K


def kkt_system(m, M, Z_x, K, gamma):
    size = 1 + m + M
    KKT = np.zeros((size, size))
    ones_M = np.ones(M)

    KKT[0, 1+m:] = ones_M
    KKT[1:1+m, 1+m:] = Z_x.T
    KKT[1+m:, 0] = ones_M
    KKT[1+m:, 1:1+m] = Z_x
    KKT[1+m:, 1+m:] = K + np.eye(M) / gamma
    return KKT


def nonlinear(z_target, Z_u_train, alpha, sigma):
    z_target = np.asarray(z_target).flatten()
    diff = z_target[:, np.newaxis] - Z_u_train
    k_vals = np.exp(-np.sum(diff**2, axis=0) / (2 * sigma**2))
    return alpha @ k_vals


def time_response(A, B, x1_init, F_steps, H):
    m = A.shape[0]
    x1_pred = np.zeros((m, H))
    invA = np.linalg.pinv(A)
    eye_m = np.eye(m)

    # 相同的时间间隔在求和中会反复出现；每个间隔只计算一次矩阵指数。
    # 这里不改变原时间响应公式，也不改变各项的累加顺序。
    full_exps = [expm(A * (k + 1)) for k in range(H)]
    half_exps = [expm(A * (k + 0.5)) for k in range(H)]

    for k in range(H):
        step = k + 1
        eA_step = full_exps[k]
        term1 = eA_step @ x1_init
        term2 = invA @ (eA_step - eye_m) @ B
        term3 = np.zeros(m)
        for tau in range(1, step + 1):
            exp_mid = half_exps[step - tau]
            term3 += exp_mid @ F_steps[:, tau - 1]
        x1_pred[:, k] = term1 + term2 + term3
    return x1_pred


class KGHSM:
    def __init__(self, gamma=1.0, sigma=1.0):
        self.gamma = gamma
        self.sigma = sigma
        self.A = None
        self.B = None
        self.alpha = None
        self.Z_u = None
        self.m = None
        self.T = None
        self.x1_train_last = None
        self.u1_train_last = None

    def fit(self, x_train_data, u_train_data):
        x0, u0 = x_train_data, u_train_data
        self.m, self.T = x0.shape
        M = self.T - 1

        x1 = np.cumsum(x0, axis=1)
        u1 = np.cumsum(u0, axis=1)
        self.x1_train_last = x1[:, -1]
        self.u1_train_last = u1[:, -1]

        Z_x = np.array([(x1[:, t] + x1[:, t-1]) / 2 for t in range(1, self.T)])
        self.Z_u = np.array([(u1[:, t] + u1[:, t-1]) / 2 for t in range(1, self.T)]).T

        K = kernel_matrix(self.Z_u, self.sigma)
        KKT = kkt_system(self.m, M, Z_x, K, self.gamma)

        self.alpha = np.zeros((self.m, M))
        self.A = np.zeros((self.m, self.m))
        self.B = np.zeros(self.m)

        for s in range(self.m):
            rhs = np.zeros(KKT.shape[0])
            rhs[1+self.m:] = x0[s, 1:]
            sol = np.linalg.solve(KKT, rhs)
            self.B[s] = sol[0]
            self.A[s, :] = sol[1:1+self.m]
            self.alpha[s, :] = sol[1+self.m:]
        return self

    def predict(self, x1_init, u1_init, u0_forecast):
        H = u0_forecast.shape[1]

        u1_forecast_inc = np.cumsum(u0_forecast, axis=1)
        u1_full = u1_init[:, np.newaxis] + u1_forecast_inc

        Zu_pred = np.zeros((u1_init.shape[0], H))
        Zu_pred[:, 0] = (u1_full[:, 0] + u1_init) / 2
        for k in range(1, H):
            Zu_pred[:, k] = (u1_full[:, k] + u1_full[:, k-1]) / 2

        F_steps = np.array([nonlinear(Zu_pred[:, k], self.Z_u, self.alpha, self.sigma) for k in range(H)]).T
        x1_pred = time_response(self.A, self.B, x1_init, F_steps, H)
        x0_pred = np.zeros((self.m, H))
        x0_pred[:, 0] = x1_pred[:, 0] - x1_init
        if H > 1:
            x0_pred[:, 1:] = x1_pred[:, 1:] - x1_pred[:, :-1]
        return x0_pred
