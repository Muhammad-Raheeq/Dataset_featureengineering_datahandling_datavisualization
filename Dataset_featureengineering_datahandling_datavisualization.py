import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# open csv of dataset 
df = pd.read_csv('KaggleV2-May-2016.csv')
df.columns = df.columns.str.strip().str.lower().str.replace('-', '_').str.replace(' ', '_')
print("Shape:", df.shape)
print(df.head())
print("\tBefore")
print(df.dtypes)

# date and time technique(Feature construction)
df['scheduledday'] = pd.to_datetime(df['scheduledday'])
df['appointmentday'] = pd.to_datetime(df['appointmentday'])
df['waiting_days'] = (df['appointmentday'] - df['scheduledday']).dt.days
df['scheduled_month'] = df['scheduledday'].dt.month
df['appointment_weekday'] = df['appointmentday'].dt.dayofweek

# encoding technique(Feature transformation)
df = df[df['age'] >= 0]  
df['no_show'] = df['no_show'].map({'No': 0, 'Yes': 1})
df['handcap'] = df['handcap'].astype(int)
df['gender'] = df['gender'].map({'M': 0, 'F': 1})
df['patientid'] = df['patientid'].astype('int64')  
print("\tAfter")
print(df.dtypes)

# scaling technique(Feature transformation)
scaler = StandardScaler()
df[['age_scaled', 'waiting_days_scaled']] = scaler.fit_transform(df[['age', 'waiting_days']])
scale=df[['age_scaled', 'waiting_days_scaled']]
print(np.round(scale.describe(),1))
imputer = SimpleImputer(strategy='mean')
scaled = imputer.fit_transform(df[['age_scaled', 'waiting_days_scaled']])

# pca technique(Feature extraction)
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled)
df['pca1'] = pca_result[:, 0]
df['pca2'] = pca_result[:, 1]

# polynomial technique(Feature construction)
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(df[['age', 'waiting_days']])
poly_feature_names = poly.get_feature_names_out(['age', 'waiting_days'])
print(poly_feature_names)
poly_df = pd.DataFrame(poly_features, columns=[f'poly_{name}' for name in poly_feature_names])
df = pd.concat([df, poly_df], axis=1)
print(poly_df)

# representation of data by same age 
plt.figure(figsize=(10, 10))
plt.hist(df['age'],bins=1000)
plt.title('Age distribution')
plt.xlabel('age')
plt.ylabel('Count')
plt.show()

# scaled data representation in heatmap foam
numeric_df = df.select_dtypes(include=['number'])
corr_matrix = numeric_df.corr()
plt.figure(figsize=(10,10))
sns.heatmap(corr_matrix,annot=True,fmt=".2",cmap='coolwarm',square=True,linewidths=0.5,annot_kws={"size": 5})  
plt.xticks(rotation=45)  
plt.yticks(rotation=0)               
plt.title('Scaled heatmap', fontsize=15)
plt.tight_layout()  
plt.show()

#random data representation in graphical foam
px.histogram(df, x='age', color='no_show', title='Age histogram by no show').show()
px.pie(df, names='gender', title='Gender Distribution').show()
px.box(df, x='no_show', y='waiting_days', color='no_show', title='Waiting days by no show').show()
px.scatter(df, x='age', y='waiting_days', color='no_show', title='Age vs Waiting Days').show()
px.scatter(df,x='age_scaled',y='waiting_days_scaled',title='Scaled graph').show()

df['patientid'] = df['patientid'].astype(str) 
print("\n\tTransformed dataframe:")
print("Shape:", df.shape)
print(df.head())

# convert transform data into the csv file to store all the data 
df.to_csv('Transform.csv', index=False)
print("Data exported to transformed.csv successfully")
