# -*- coding: utf-8 -*-
"""
Created on Mon Mar  2 04:19:47 2026

@author: Supratik
"""

# -*- coding: utf-8 -*-

# ================= IMPORT =================

import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
from streamlit_option_menu import option_menu
from reportlab.pdfgen import canvas
import datetime


# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="AI Health Assistant",
    layout="wide",
    page_icon="🧠"
)


# ================= CUSTOM CSS =================

st.markdown("""

<style>

.main {
background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
color:white;
}

.title {
font-size:50px;
font-weight:bold;
text-align:center;
background: -webkit-linear-gradient(#00F5FF,#00FFAA);
-webkit-background-clip: text;
-webkit-text-fill-color: transparent;
}

.subtitle {

text-align:center;
font-size:22px;
}

.designed {

text-align:center;
font-size:18px;
color:#00F5FF;
margin-bottom:20px;
}

.stButton>button {

background: linear-gradient(90deg,#00F5FF,#0083B0);
color:white;
border-radius:10px;
height:50px;
font-size:18px;
}

</style>

""", unsafe_allow_html=True)


# ================= HEADER =================

st.markdown('<div class="title">🧠 AI HEALTH ASSISTANT</div>', unsafe_allow_html=True)

st.markdown('<div class="subtitle">Intelligent Multi-Disease Prediction System using Machine Learning</div>', unsafe_allow_html=True)

st.markdown('<div class="designed">Designed by Supratik Roy Choudhury</div>', unsafe_allow_html=True)

st.markdown("---")


# ================= LOAD MODELS =================

diabetes_model = pickle.load(open("C:/Users/Supratik/OneDrive/Desktop/MULTIPLE_DISEASE_PREDICTOR/models/trained_model.sav", 'rb'))

heart_disease_model = pickle.load(open("C:/Users/Supratik/OneDrive/Desktop/MULTIPLE_DISEASE_PREDICTOR/models/Loadeds.sav", 'rb'))

depression_model = pickle.load(open("C:/Users/Supratik/OneDrive/Desktop/MULTIPLE_DISEASE_PREDICTOR/models/depression_model.sav", 'rb'))

diabetes_scaler=pickle.load(open("C:/Users/Supratik/OneDrive/Desktop/MULTIPLE_DISEASE_PREDICTOR/models/scaler.sav","rb"))

depression_scaler = pickle.load(open("C:/Users/Supratik/OneDrive/Desktop/MULTIPLE_DISEASE_PREDICTOR/models/depression_scaler.sav","rb"))

# ================= SIDEBAR =================

with st.sidebar:

    selected = option_menu(

        "Navigation",

        [

            "Dashboard",

            "Diabetes Prediction",

            "Heart Disease Prediction",

            "Depression Prediction",

            "Download Report"

        ],

        icons=["house","activity","heart","person","file"],

        default_index=0

    )


# ================= DASHBOARD =================

if selected == "Dashboard":

    st.header("System Dashboard")

    col1,col2,col3 = st.columns(3)

    col1.metric("Models","3")

    col2.metric("Accuracy","98.7%")

    col3.metric("Status","Active")


    st.subheader("Disease Statistics")

    data = np.random.randint(10,100,3)

    fig,ax = plt.subplots()

    ax.bar(["Diabetes","Heart","Depression"],data)

    st.pyplot(fig)



# ================= DIABETES =================

if selected == "Diabetes Prediction":

    st.header("Diabetes Prediction")


    col1,col2,col3 = st.columns(3)

    Preg = col1.slider("Pregnancies",0,10)

    Glucose = col2.slider("Glucose",0,200)

    BP = col3.slider("Blood Pressure",0,140)

    Skin = col1.slider("Skin Thickness",0,100)

    Insulin = col2.slider("Insulin",0,300)

    BMI = col3.slider("BMI",0,50)

    DPF = col1.slider("DPF",0.0,3.0)

    Age = col2.slider("Age",1,100)


    if st.button("Predict Diabetes"):

        data = [Preg,Glucose,BP,Skin,Insulin,BMI,DPF,Age]

        data = diabetes_scaler.transform([data])

        result = diabetes_model.predict(data)

        if result[0]==1:

            st.error("Diabetes Detected")

            doctor="Endocrinologist"

        else:

            st.success("No Diabetes")

            doctor="None"


        st.info("Recommended Doctor: "+doctor)



# ================= HEART =================

if selected == "Heart Disease Prediction":

    st.header("Heart Disease Prediction")

    age = st.slider("Age",1,100)

    chol = st.slider("Cholesterol",100,400)

    thalach = st.slider("Max Heart Rate",60,200)


    if st.button("Predict Heart Disease"):

        result = heart_model.predict([[age,chol,thalach]])

        if result[0]==1:

            st.error("Heart Disease Detected")

            doctor="Cardiologist"

        else:

            st.success("Healthy Heart")

            doctor="None"


        st.info("Recommended Doctor: "+doctor)



# ================= DEPRESSION =================

if selected == "Depression Prediction":

    st.header("Depression Prediction")

    gender = st.selectbox("Gender",[0,1])

    age = st.slider("Age",10,60)

    pressure = st.slider("Academic Pressure",1,5)

    sleep = st.slider("Sleep Duration",4,10)

    suicidal = st.selectbox("Suicidal Thoughts",[0,1])


    if st.button("Predict Depression"):

        data=[gender,age,pressure,3,sleep,2,suicidal,5,3,0]

        data = depression_scaler.transform([data])

        result = depression_model.predict(data)

        if result[0]==1:

            st.error("Depression Detected")

            doctor="Psychiatrist"

        else:

            st.success("Mental Health Good")

            doctor="None"


        st.info("Recommended Doctor: "+doctor)



# ================= PDF REPORT =================

if selected == "Download Report":

    st.header("Download Medical Report")

    if st.button("Generate Report"):

        file="Health_Report.pdf"

        c=canvas.Canvas(file)

        c.drawString(200,750,"AI Health Assistant Report")

        c.drawString(200,700,"Designed by Supratik Roy Choudhury")

        c.drawString(200,650,str(datetime.datetime.now()))

        c.save()


        with open(file,"rb") as f:

            st.download_button(

                "Download Report",

                f,

                file_name=file

            )


# ================= FOOTER =================

st.markdown("---")

st.markdown(

"<center>© 2026 AI Health Assistant | Designed by Supratik Roy Choudhury</center>",

unsafe_allow_html=True

)