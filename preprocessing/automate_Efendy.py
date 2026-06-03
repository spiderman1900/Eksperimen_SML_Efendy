import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def run_preprocessing(input_path, output_dir):
    print("--- Memulai Otomatisasi Data Preprocessing ---")
    
    # 1. Memuat Data
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File mentah tidak ditemukan di: {input_path}")
    df = pd.read_csv(input_path)
    
    # Poin 1: Menangani Missing Values
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    imputer = SimpleImputer(strategy='median')
    df['TotalCharges'] = imputer.fit_transform(df[['TotalCharges']])
    
    # Poin 2: Menghapus Data Duplikat
    df = df.drop_duplicates()
    
    # Poin 4: Penanganan Outlier (IQR)
    Q1 = df['MonthlyCharges'].quantile(0.25)
    Q3 = df['MonthlyCharges'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df['MonthlyCharges'] >= lower_bound) & (df['MonthlyCharges'] <= upper_bound)]
    
    # Poin 6: Binning Data
    bin_labels = ['New', 'Medium', 'Long-term']
    df['Tenure_Group'] = pd.qcut(df['tenure'], q=3, labels=bin_labels)
    
    # Poin 5: Encoding Data Kategorikal
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Poin 3: Standarisasi Fitur
    X = df_encoded.drop(columns=['Churn'])
    y = df_encoded['Churn']
    
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    # Menggabungkan kembali data bersih
    df_clean = X.copy()
    df_clean['Churn'] = y.values
    
    # Menyimpan output
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "data_clean.csv")
    df_clean.to_csv(output_path, index=False)
    
    print(f"====== OTOMATISASI SELESAI ======")
    print(f"Data hasil otomatisasi berhasil disimpan di: {output_path}\n")

if __name__ == "__main__":
    # Jalur file disesuaikan dengan rekomendasi struktur folder kriteria 1 di Colab
    INPUT_DATA = "Telco_Customer_Churn_raw/Telco_Customer_Churn.csv"
    OUTPUT_DIRECTORY = "namadataset_preprocessing"
    
    run_preprocessing(INPUT_DATA, OUTPUT_DIRECTORY)
