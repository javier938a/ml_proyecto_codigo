from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import numpy as np
from shapely.geometry import Point
import folium
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

class RegresionLosgisticaPropiedades():
    def __init__(self):
        self.datos=None
        self.datos_codificado=None
        self.logistico_model=None
        self.linear_model=None

    def load_datos(self, path):
        self.datos=pd.read_csv(path)
        #self.datos.info()

    def limpiar_datos(self):
        #Eliminando COLUMNAS QUE NO TIENEN NINGUN VALOR RELEVANTE
        self.datos=self.datos.drop(columns=['COSTE', 'CUENCA', 'SUBCUENCA', 'EJERCICIO_', 'EJERCICI_1', 'OBSERVACIO'])

    def codificar_datos_one_hot(self):
        #convirtiendo las variables categoricas a codificación one-hot usando el metodo dummies()
        self.datos_codificado=pd.get_dummies(self.datos, columns=['TIPO', 'GESTION','CLASE', 'USO2'], dtype=int)

    def generar_mapa(self):
        ref_x=self.datos['LAT'].mean()
        ref_y=self.datos['LON'].mean()
        mapa=folium.Map(location=[ref_x, ref_y], zoom_start=15)
        for _, row in self.datos.iterrows():
            folium.Marker(
                location=[row['LAT'], row['LON']],
                popup=row['NOMBRE'],
                icon=folium.Icon(color='blue', icon='plus-sign')
            ).add_to(mapa)
        #print(gdf['lat'])
        
        return mapa

    def get_varX(self):
        scaler=StandardScaler()
        X=self.datos_codificado[[
            'TIPO_CA',
            'TIPO_GA', 
            'TIPO_MT',
            'TIPO_OT',
            'TIPO_PO',  
            'GESTION_CO', 
            'GESTION_MU', 
            'CLASE_MIXTO', 
            'CLASE_RUSTICO', 
            'CLASE_URBANO', 
            'USO2_AGRARIO', 
            'USO2_ALMACEN',  
            'USO2_CULTURAL',  
            'USO2_INDUSTRIAL'
        ]]
        x_normalizado=scaler.fit_transform(X)
        return x_normalizado

    def get_varY(self):
        #estandarizamos la variable titular
        le=LabelEncoder()
        Y=le.fit_transform(self.datos_codificado['TITULAR'])
        return Y

    def division_de_datos(self, X, Y):
        X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.7, random_state=47)
        return (X_train, Y_train, X_test, Y_test)

    def crear_modelo_logistico(self):
        #debido a que tengo un conjunto de datos que esta desvalanceado es decir hay mas clases de una que de otra 
        #es necesario balancear las clases usando class_weight = 'balanced'
        self.logistico_model=LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=1000)
        return self.logistico_model

    def entrenar_modelo(self, x_train, y_train):
        self.logistico_model.fit(x_train, y_train)
        return self.logistico_model

    def crear_modelo_lineal(self):
        self.linear_model=LinearRegression()
        return self.linear_model
        
    def entrenar_modelo_lineal(self, x_train, y_train):
        self.linear_model.fit(x_train, y_train)
        return self.linear_model


        



    
        