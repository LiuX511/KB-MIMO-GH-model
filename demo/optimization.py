import numpy as np
from model import KGHSM


def validation_mape(params, x_total, u_total, num_train, num_valid, x_min, x_range):
    gamma, sigma = map(float, params)
    model = KGHSM(gamma=gamma, sigma=sigma).fit(x_total[:, :num_train], u_total[:, :num_train])
    validation_u = u_total[:, num_train:num_train + num_valid]
    prediction = model.predict(model.x1_train_last, model.u1_train_last, validation_u)
    prediction = prediction * x_range + x_min
    actual = x_total[:, num_train:num_train + num_valid] * x_range + x_min
    return float(np.mean(np.abs(prediction - actual) / np.abs(actual)) * 100.0)


def mypso(obj_func, ndim, lb, ub, population=100, max_iter=200, omega=0.5, c1=0.5, c2=0.5, seed=20260001, **kwargs):
    rng = np.random.default_rng(int(seed))
    positions = rng.uniform(lb, ub, (population, ndim))
    V = rng.random((population, ndim))
    pbest = positions.copy()
    f_pbest = np.array([obj_func(position, **kwargs) for position in positions])
    f_gbest = f_pbest.min()
    gbest = positions[np.argmin(f_pbest)]
    converge_curve = []
    best_pos = []
    converge_curve.append(f_gbest)
    best_pos.append(gbest)

    for i in range(max_iter):
        r1 = rng.random((population, ndim))
        r2 = rng.random((population, ndim))
        V = omega * V + c1 * r1 * (pbest - positions) + c2 * r2 * (gbest - positions)
        positions = positions + V
        positions = np.clip(positions, lb, ub)
        fitness = np.array([obj_func(position, **kwargs) for position in positions])
        update_indexes = fitness < f_pbest
        f_pbest[update_indexes] = fitness[update_indexes]
        pbest[update_indexes] = positions[update_indexes]
        temp_f_gbest = f_pbest.min()
        if temp_f_gbest < f_gbest:
            f_gbest = temp_f_gbest
            gbest = pbest[np.argmin(f_pbest)]
        converge_curve.append(f_gbest)
        best_pos.append(gbest)
    return f_gbest, gbest, converge_curve, best_pos
