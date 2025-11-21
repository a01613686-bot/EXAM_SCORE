import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Calculadora de calificación  ''')
st.image("imagencalis.jpeg", caption="Calcular calificación.")

st.header('Datos')

def user_input_features():
  # Entrada
  hours_studied = st.number_input('Horas que etudiaste?', min_value=0, max_value=100, value = 0, step = 1)
  sleep_hours = st.number_input('Horas que dormiste?',  min_value=0, max_value=1, value = 0, step = 1)
  attendance_percent = st.number_input('Porcentaje de asitencia:', min_value=0, max_value=230, value = 0, step = 1)
  previous_scores = st.number_input('Calificacion pasada:', min_value=0, max_value=140, value = 0, step = 1)



  user_input_data = {'hours_studied': hours_studied,
                     'sleep_hours': sleep_hours,
                     'attendance_percent': attendance_percent,
                     'previous_scores': previous_scores,
                     }

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()
prediccion=0
datos =  pd.read_csv('BodyData_df.csv', encoding='latin-1')
X = datos.drop(columns='exam_score')
y = datos['exam_score']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1612686)
LR = LinearRegression()
LR.fit(X_train,y_train)

b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0]*df['hours_studied'] + b1[1]*df['sleep_hours'] + b1[2]*df['attendance_percent'] + b1[3]*df['previous_scores'] 

st.subheader('Cálculo de la calificacion')
st.write('La calificacion de la persona es:  ', prediccion)
