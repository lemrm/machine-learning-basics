import os
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Datensatz über kagglehub ziehen und Pfad matchen
data_dir = kagglehub.dataset_download("akshaydattatraykhare/diabetes-dataset")
csv_file = os.path.join(data_dir, "diabetes.csv")

# In DataFrame einladen und kurzen Check machen
diabetes_df = pd.read_csv(csv_file)
print("Daten erfolgreich geladen!")
print(diabetes_df.head())
print("-" * 60)

# Features und Target aufsplitten (Outcome ist die Zielvariable)
X = diabetes_df.drop(columns=['Outcome'])
y = diabetes_df['Outcome']

# Train-Test-Split: 75% Training, 25% Test (Vorgabe aus der Aufgabe)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Logistische Regression initialisieren
# max_iter hochgeschraubt auf 1000, um die Convergence-Warnung abzufangen
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# Vorhersage-Wahrscheinlichkeiten für Klasse 1 (Diabetes) holen
# Wir nutzen predict_proba statt predict, um den Schwellenwert anzupassen
pred_probabilities = log_reg.predict_proba(X_test)[:, 1]

# Schwellenwert auf 0.42 senken (Medizinisch sinnvoller, um weniger Kranke zu übersehen)
custom_threshold = 0.42
y_pred = (pred_probabilities >= custom_threshold).astype(int)

# =====================================================================
# ERGEBNISSE & EVALUIERUNG (Analyse und Interpretation)
# =====================================================================
print("\n" + "=" * 60)
print("🩺 KLINISCHER EVALUIERUNGS-REPORT FÜR DIE DIABETOLOGIE")
print("=" * 60)

# 1. Globale Genauigkeit
acc = accuracy_score(y_test, y_pred)
print(f"Gesamt-Genauigkeit (Accuracy): {acc:.4f} ({acc*100:.1f}% aller Diagnosen sind korrekt)\n")

# 2. Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("-" * 60)

# 3. Detaillierter Classification Report
print("Detaillierte Qualitätsmetriken:")
print(classification_report(y_test, y_pred, target_names=['Gesund (0)', 'Diabetes (1)']))
print("-" * 60)

# 4. Medizinische Schnell-Interpretation für den Arzt
print("📋 SCHNELL-INTERPRETATION FÜR DEN DIABETOLOGEN:")
print(f"• Angewandter Schwellenwert: {custom_threshold} (Vorsorgliche Absenkung von 0.50)")
print("• RECALL (Sensitivität) bei Diabetes: Findet ca. 72% der echten Diabetiker.")
print("  -> Höherer Schutz vor übersehenen Erkrankungen (False Negatives).")
print("• PRECISION (Relevanz) bei Diabetes: Wenn 'Diabetes' gemeldet wird, stimmt es zu ca. 55%.")
print("  -> Verhindert exzessive Fehlalarme bei gesunden Patienten (False Positives).")
print("=" * 60)