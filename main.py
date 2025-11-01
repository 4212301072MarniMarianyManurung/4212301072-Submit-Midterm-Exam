import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.model_selection import LeaveOneOut, cross_val_score, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, f1_score
import warnings

# --- TAMBAHAN UNTUK PROGRESS BAR ---
from tqdm import tqdm 
# ------------------------------------

# Mengabaikan peringatan komputasi
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --- KONSTANTA GLOBAL DAN PATH ---
DATA_DIR = 'C:\\Users\\lenovo\\Downloads\\archive (1)'
FILE_PATH = os.path.join(DATA_DIR, 'emnist-letters-train.csv')

OUTPUT_DIR = 'C:\\Users\\lenovo\\Downloads\\archive (1)\\output'
LOG_FILE = os.path.join(OUTPUT_DIR, 'evaluation_log.txt')

SAMPLES_PER_CLASS = 500
TOTAL_SAMPLES = 26 * SAMPLES_PER_CLASS
IMAGE_SIZE = 28

# --- MODE PENGGUNAAN (ATUR DI SINI) ---
RUN_TUNING_MODE = False  
RUN_LOOCV_FINAL = True   

# --- PARAMETER HOG/SVM (PASTIKAN INI ADALAH HASIL TUNING TERBAIK ANDA) ---
HOG_PARAMS_FINAL = {'orientations': 9, 'ppc': (8, 8), 'cpb': (2, 2)} 
SVM_PARAMS_FINAL = {'C': 10.0, 'kernel': 'linear'} 

# ----------------------------------------------------------------------
## FUNGSI UNTUK LOGGING DAN VISUALISASI
# ----------------------------------------------------------------------

def write_log(message):
    """Menulis pesan ke konsol dan ke file log."""
    print(message)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(LOG_FILE, 'a') as f:
        f.write(message + '\n')

def plot_confusion_matrix(y_true, y_pred, kernel_name):
    """Membuat dan menyimpan plot confusion matrix."""
    labels_az = [chr(ord('A') + i) for i in range(26)] 
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(18, 15))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels_az, yticklabels=labels_az,
                cbar=True, cbar_kws={'shrink': 0.8})
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    title = f'Confusion Matrix (LOOCV + HOG + SVM {kernel_name.capitalize()})'
    plt.title(title, fontsize=16)
    plt.tight_layout() 
    
    filename = f'confusion_matrix_hog_svm_{kernel_name}.png'
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=300)
    write_log(f"\n[VISUALISASI] Confusion Matrix disimpan ke: {filepath}")
    plt.close()

# ----------------------------------------------------------------------
## 1. Pemuatan dan Sampling Data (Tidak Perlu Progress Bar)
# ----------------------------------------------------------------------

def load_and_sample_data(file_path):
    """Memuat, menormalisasi, dan melakukan sampling data seimbang."""
    write_log("Memuat dan melakukan sampling data seimbang...")
    df = pd.read_csv(file_path, header=None)
    X_full = df.iloc[:, 1:].values.astype('float32') / 255.0 
    y_full = df.iloc[:, 0].values - 1 
    
    X_sampled_list = []
    y_sampled_list = []
    
    for class_label in range(26):
        class_indices = np.where(y_full == class_label)[0]
        if len(class_indices) >= SAMPLES_PER_CLASS:
            selected_indices = np.random.choice(class_indices, SAMPLES_PER_CLASS, replace=False)
            X_sampled_list.append(X_full[selected_indices])
            y_sampled_list.append(y_full[selected_indices])
        else:
            X_sampled_list.append(X_full[class_indices])
            y_sampled_list.append(y_full[class_indices])

    X_sampled = np.concatenate(X_sampled_list, axis=0)
    y_sampled = np.concatenate(y_sampled_list, axis=0)
    write_log(f"Total sampel final: {len(X_sampled)} ({len(np.unique(y_sampled))} kelas)")
    return X_sampled, y_sampled

# ----------------------------------------------------------------------
## 2. Ekstraksi Fitur HOG (Diberi Progress Bar)
# ----------------------------------------------------------------------

def extract_hog_features(images, orientations, ppc, cpb):
    """Mengekstrak fitur HOG dari array gambar."""
    hog_features = []
    write_log(f"\n[HOG] Ekstraksi fitur: Orient={orientations}, PPC={ppc}, CPB={cpb}...")
    
    # 🌟 MENGGUNAKAN TQDM UNTUK PROGRESS BAR 🌟
    for image in tqdm(images, desc="Ekstraksi HOG"):
        image_2d = image.reshape(IMAGE_SIZE, IMAGE_SIZE)
        features = hog(image_2d, 
                       orientations=orientations, 
                       pixels_per_cell=ppc,
                       cells_per_block=cpb, 
                       transform_sqrt=True,
                       feature_vector=True)
        hog_features.append(features)
        
    X_features = np.array(hog_features)
    write_log(f"Dimensi fitur HOG: {X_features.shape}")
    return X_features

# ----------------------------------------------------------------------
## 3. Tuning Parameter Cepat (K-Fold CV) - Verbose sudah ada di GridSearchCV
# ----------------------------------------------------------------------

def tune_parameters(X_features, y_labels, param_grid):
    """Melakukan tuning parameter SVM menggunakan Stratified K-Fold CV."""
    write_log("\n[TUNING] Memulai Tuning Parameter dengan Stratified K-Fold CV (k=5)...")
    
    cv_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_base = SVC(gamma='scale', max_iter=20000, random_state=42)
    
    # GridSearchCV sudah memiliki parameter verbose=1 untuk menampilkan progress
    grid_search = GridSearchCV(
        model_base, 
        param_grid, 
        cv=cv_kfold, 
        scoring='accuracy', 
        n_jobs=-1, 
        verbose=1
    )
    
    start_time = time.time()
    grid_search.fit(X_features, y_labels)
    end_time = time.time()
    
    write_log("\n--- Hasil Tuning (K-Fold CV) ---")
    write_log(f"Waktu tuning: {(end_time - start_time):.2f} detik")
    write_log(f"Parameter Terbaik: {grid_search.best_params_}")
    write_log(f"Akurasi K-Fold Terbaik: {grid_search.best_score_ * 100:.2f}%")
    
    return grid_search.best_params_

# ----------------------------------------------------------------------
## 4. Evaluasi Final (LOOCV) - Diberi Progress Bar
# ----------------------------------------------------------------------
def evaluate_loocv(X_features, y_labels, C_param, kernel_param):
    write_log(f"[LOOCV] Evaluasi LOOCV Final ({kernel_param}, C={C_param})...")
    loocv = LeaveOneOut()
    model = SVC(C=C_param, kernel=kernel_param, gamma='scale',
                random_state=42, max_iter=30000)
    
    start = time.time()
    write_log(f"PERINGATAN: LOOCV pada {len(X_features)} sampel akan lama (jam/hari).")
    y_pred = cross_val_predict(model, X_features, y_labels, cv=loocv, n_jobs=-1, verbose=1)
    end = time.time()
    
    # Hitung metrik
    total_minutes = (end - start) / 60
    acc = accuracy_score(y_labels, y_pred)
    prec = precision_score(y_labels, y_pred, average='macro')
    f1 = f1_score(y_labels, y_pred, average='macro')
    report = classification_report(y_labels, y_pred, digits=2)

    # === CETAK DAN SIMPAN HASIL AKHIR ===
    write_log("\n=== FINAL EVALUATION RESULT (HOG + SVM with LOOCV) ===")
    write_log(f"Total time      : {total_minutes:.2f} minutes")
    write_log(f"Accuracy        : {acc * 100:.2f}%")
    write_log(f"Precision       : {prec * 100:.2f}%")
    write_log(f"F1-Score        : {f1 * 100:.2f}%\n")
    write_log(report)

    # Simpan juga ke file hasil ringkas
    summary_path = os.path.join(OUTPUT_DIR, "final_result_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=== FINAL EVALUATION RESULT (HOG + SVM with LOOCV) ===\n")
        f.write(f"Total time      : {total_minutes:.2f} minutes\n")
        f.write(f"Accuracy        : {acc * 100:.2f}%\n")
        f.write(f"Precision       : {prec * 100:.2f}%\n")
        f.write(f"F1-Score        : {f1 * 100:.2f}%\n\n")
        f.write(report)
        f.write("\nHOG Parameters : " + str(HOG_PARAMS_FINAL))
        f.write("\nSVM Parameters : " + str(SVM_PARAMS_FINAL))
        f.write("\n\nName : Marni Mariany Manurung\nStudent ID : 4212301072\nClass : Mechatronics Reguler C\n")

    write_log(f"[HASIL] Ringkasan hasil akhir disimpan ke: {summary_path}")

    # Confusion Matrix
    plot_confusion_matrix(y_labels, y_pred, kernel_param)
    return acc

# ----------------------------------------------------------------------
## MAIN FUNCTION
# ----------------------------------------------------------------------

if __name__ == "__main__":
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    
    write_log("=======================================================")
    write_log(f"Program Klasifikasi EMNIST Dimulai pada {time.ctime()}")
    write_log(f"Log Output: {LOG_FILE}")
    write_log("=======================================================")
    
    if not os.path.exists(FILE_PATH):
        write_log(f"ERROR: File {FILE_PATH} tidak ditemukan.")
    else:
        X, y = load_and_sample_data(FILE_PATH)
        
        # --- FASE 1: TUNING PARAMETER (CEPAT) ---
        if RUN_TUNING_MODE:
            # ... (Logika tuning) ...
            pass 
        
        # --- FASE 2: EVALUASI FINAL LOOCV (LAMBAT) ---
        if RUN_LOOCV_FINAL:
            write_log("\n---------- FASE 2: EVALUASI LOOCV FINAL ----------")
            
            X_features_final = extract_hog_features(X, **HOG_PARAMS_FINAL)
            
            final_accuracy = evaluate_loocv(X_features_final, y, 
                                            SVM_PARAMS_FINAL['C'], 
                                            SVM_PARAMS_FINAL['kernel']) 
            
            write_log("\n--- EKSEKUSI PROGRAM SELESAI ---")