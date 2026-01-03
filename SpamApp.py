import streamlit as st
import pickle

def main():
    st.title("Simple Spam Classification App")

    user_input = st.text_area("Enter sentences (one  per line) : ")
    with open('Requirements//vectorizer_filename.pkl', 'rb') as f:
        vect_model = pickle.load(f)
    with open('Requirements//model_filename.pkl', 'rb') as f:
        loaded_model = pickle.load(f)

    if st.button("Predict"):
        sentences = user_input.split('\n')
        predictions = []
        for sentence in sentences:
            X = vect_model.transform([sentence])
            X_dense = X.toarray()

            prediction = loaded_model.predict(X_dense)
            predictions.append(prediction)

        st.write("Predicted classes")
        for sentence,prediction in zip(sentences, predictions):
            st.write(f"Input : {sentence} | Predicted class : {prediction[0]}")
    else:
        st.write("Please Enter Sentences")
if __name__ == "__main__":
    main()