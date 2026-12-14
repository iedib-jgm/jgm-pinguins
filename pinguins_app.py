import pickle
from flask import Flask, jsonify, request
from predict_service import predict_single

app = Flask('pinguins-predict')

# Cargar los 4 modelos
with open('models/model_lr.pck', 'rb') as f:
    dv_lr, scaler_lr, model_lr = pickle.load(f)

with open('models/model_svm.pck', 'rb') as f:
    dv_svm, scaler_svm, model_svm = pickle.load(f)

with open('models/model_tree.pck', 'rb') as f:
    dv_tree, scaler_tree, model_tree = pickle.load(f)

with open('models/model_knn.pck', 'rb') as f:
    dv_knn, scaler_knn, model_knn = pickle.load(f)


def make_response(species_idx, prob):
    return jsonify({
        'species': species_idx,
        'probability': prob,
    })


@app.route('/predict/lr', methods=['POST'])
def predict_lr():
    customer = request.get_json()
    species, prob = predict_single(customer, dv_lr, scaler_lr, model_lr)
    return make_response(species, prob)


@app.route('/predict/svm', methods=['POST'])
def predict_svm():
    customer = request.get_json()
    species, prob = predict_single(customer, dv_svm, scaler_svm, model_svm)
    return make_response(species, prob)


@app.route('/predict/tree', methods=['POST'])
def predict_tree():
    customer = request.get_json()
    species, prob = predict_single(customer, dv_tree, scaler_tree, model_tree)
    return make_response(species, prob)


@app.route('/predict/knn', methods=['POST'])
def predict_knn():
    customer = request.get_json()
    species, prob = predict_single(customer, dv_knn, scaler_knn, model_knn)
    return make_response(species, prob)


if __name__ == '__main__':
    app.run(debug=True, port=8000)