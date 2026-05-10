# def load_model():
#     return joblib.load('model.pkl')

# try:
#     model = load_model()
# except:
#     print("Файл model.pkl не найден! Пожалуйста, добавьте его в репозиторий")

from pickle import dump, load

def load_model_and_predict(path="model.pkl"):
    with open(path, "rb") as file:
        model = load(file)
    return model

n = load_model_and_predict()
print(n)