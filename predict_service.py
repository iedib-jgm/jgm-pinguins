import numpy as np

def predict_single(customer, dv, scaler, model):
    # Transformar el cliente con DictVectorizer
    x_cat = dv.transform([customer])

    # Separar columnas numericas
    n_cat = x_cat.shape[1] - 4
    x_num = scaler.transform(x_cat[:, n_cat:])

    # Concatenar
    x = np.hstack([x_cat[:, :n_cat], x_num])

    # Predecir probabilidades
    y_pred = model.predict_proba(x)[0]

    # Clase con mayor probabilidad
    species_idx = int(np.argmax(y_pred))
    prob = float(y_pred[species_idx])

    return species_idx, prob