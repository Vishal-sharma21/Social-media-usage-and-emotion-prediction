import streamlit as st
import pickle
import numpy as np

st.set_page_config(
    page_title="Social Media Emotion Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

/* Background */
.stApp{
    background-color:#f4f7fc;
}

/* Black Text */
html, body, [class*="css"], p, h1, h2, h3, h4, h5, h6,
label, span, div{
    color:#000000 !important;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#1E3A8A,#2563EB);
}

section[data-testid="stSidebar"] *{
    color:white !important;
}

/* Header */
.header{
    background:linear-gradient(90deg,#2563EB,#38BDF8);
    padding:25px;
    border-radius:18px;
    text-align:center;
    margin-bottom:25px;
    box-shadow:0px 5px 15px rgba(0,0,0,0.15);
}

.header h1{
    color:white !important;
    font-size:40px;
    margin-bottom:10px;
}

.header p{
    color:white !important;
    font-size:18px;
}

/* Cards */
.card{
    background:white;
    border-radius:18px;
    padding:25px;
    box-shadow:0px 3px 12px rgba(0,0,0,0.12);
    margin-bottom:20px;
}

/* Input Boxes */
div[data-baseweb="input"]{
    border-radius:10px;
}

div[data-baseweb="select"]{
    border-radius:10px;
}

/* Predict Button */
.stButton>button{
    width:100%;
    height:55px;
    border:none;
    border-radius:12px;
    background:#2563EB;
    color:white !important;
    font-size:20px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#1D4ED8;
}

/* Result Card */
.result{
    background:#DCFCE7;
    border-left:8px solid #16A34A;
    padding:25px;
    border-radius:15px;
    text-align:center;
    font-size:28px;
    font-weight:bold;
    color:#14532D !important;
}

/* Footer */
.footer{
    text-align:center;
    margin-top:40px;
    color:#555555 !important;
    font-size:15px;
}

</style>
""", unsafe_allow_html=True)



#load files

model = pickle.load(open("best_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
gender_encoder = pickle.load(open("gender_encoder.pkl", "rb"))
platform_encoder = pickle.load(open("platform_encoder.pkl", "rb"))
emotion_encoder = pickle.load(open("emotion_encoder.pkl", "rb"))
imputer = pickle.load(open("imputer.pkl", "rb"))

#header
st.markdown("""
<div class="header">

<h1>📊 Social Media Emotion Prediction</h1>

<p>
Predict the Dominant Emotion of a User based on Social Media Usage Behaviour
</p>

</div>
""", unsafe_allow_html=True)

#sidebar

st.sidebar.title("Project Information")

st.sidebar.markdown("""
### About

This application predicts a user's Dominant Emotion using Machine Learning.

---

### Input Features

 Age

 Gender

 Platform

 Daily Usage Time

 Posts Per Day

 Likes Received Per Day

 Comments Received Per Day

 Messages Sent Per Day

---

### Model Used

KNN ML MODEL IS USED FOR PREDICTION

---

### Developed Using

- Python
- Streamlit
- Scikit-Learn
- Machine Learning
""")

#user input

st.markdown("<div class='card'>", unsafe_allow_html=True)

st.subheader("Enter User Details")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=25
    )

    gender = st.selectbox(
        "Gender",
        gender_encoder.classes_
    )

    platform = st.selectbox(
        "Platform",
        platform_encoder.classes_
    )

    daily_usage = st.number_input(
        "Daily Usage Time (minutes)",
        min_value=0,
        max_value=1440,
        value=120
    )

with col2:

    posts = st.number_input(
        "Posts Per Day",
        min_value=0,
        value=5
    )

    likes = st.number_input(
        "Likes Received Per Day",
        min_value=0,
        value=50
    )

    comments = st.number_input(
        "Comments Received Per Day",
        min_value=0,
        value=10
    )

    messages = st.number_input(
        "Messages Sent Per Day",
        min_value=0,
        value=20
    )

st.markdown("</div>", unsafe_allow_html=True)

#prediction button

if st.button("Predict Dominant Emotion"):

    gender_value = gender_encoder.transform([gender])[0]
    platform_value = platform_encoder.transform([platform])[0]

    input_data = np.array([[
        age,
        gender_value,
        platform_value,
        daily_usage,
        posts,
        likes,
        comments,
        messages
    ]])

    input_data = imputer.transform(input_data)
    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)[0]

    emotion = emotion_encoder.inverse_transform([prediction])[0]

    st.markdown(
        f"""
        <div class="result">

        Predicted Dominant Emotion

        <br><br>

        {emotion}

        </div>
        """,
        unsafe_allow_html=True
    )

    st.balloons()

#footer

st.markdown("""
<div class="footer">

<hr>

<b>Social Media Usage & Emotion Prediction System</b>
  <b>               By Vishal Sharma     <b>  


</div>
""", unsafe_allow_html=True)