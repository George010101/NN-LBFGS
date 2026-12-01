import os
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import scikit‑learn modules for data splitting, scaling, and evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, f1_score, accuracy_score, recall_score,
    precision_score, matthews_corrcoef, log_loss, cohen_kappa_score,
    roc_auc_score, mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.neural_network import MLPClassifier

# Set up the Streamlit page configuration
st.set_page_config(layout='wide')
st.title("MLPClassifier Binary Classification: Normal/BENIGN vs Attack")

# ----------------------
# Helper Functions for Plotting
# ----------------------
def plot_confusion_matrix(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues):
    """
    Plots a standard confusion matrix.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(title)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    return fig

def plot_normalized_confusion_matrix(cm, classes, title='Normalized Confusion Matrix', cmap=plt.cm.Blues):
    """
    Plots a normalized confusion matrix.
    """
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap=cmap,
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(title)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    return fig

def plot_roc_curve(fpr, tpr, auc_score, title='ROC Curve'):
    """
    Plots the ROC curve with the AUC score.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.2f})", color='green')
    ax.plot([0, 1], [0, 1], linestyle='--', color='red')
    ax.set_title(title)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    return fig

def plot_precision_recall_curve(precision, recall, title='Precision-Recall Curve'):
    """
    Plots the precision-recall curve.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, label="Precision-Recall Curve", color='purple')
    ax.set_title(title)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend(loc='lower left')
    return fig

# ----------------------
# Streamlit UI: Dataset Upload and Preprocessing
# ----------------------
# Dataset choice (you can either use this with a file upload or select predefined datasets)
dataset_choice = st.selectbox("Choose Dataset", ["Dataset 1 (CICIDS)", "Dataset 2 (MQTT Unidirectional)", "Dataset 3 (MQTT Bidirectional)"])
uploaded_file = st.file_uploader("Upload your Dataset (.csv)", type="csv")
if uploaded_file:
    # Read the CSV file into a pandas DataFrame
    data = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:")
    st.write(data.head())

    if dataset_choice == "Dataset 1 (CICIDS)":
        # Preprocess for the first dataset
        # -----------------------------------------------
        # Preprocessing Steps:
        # 1. Extract the label from column 78 (1-indexed, index 77)
        # 2. Remove columns 15, 16, and 79:
        #    - Column 15 (1-indexed) -> index 14: "Flow Bytes/s"
        #    - Column 16 (1-indexed) -> index 15: "Flow Packets/s"
        #    - Column 78 (1-indexed) -> index 77: "Label"
        #    - Column 79 (1-indexed) -> index 78: "source_file"
        # -----------------------------------------------
        # Extract the label column (Column 78 → index 77)
        y = data.iloc[:, 77].copy()
        y = y.map(lambda x: 1 if x == 1 else 0)  # make it binary
        
        # Drop unwanted columns:
        data.drop(data.columns[[14, 15, 77, 78]], axis=1, inplace=True)

        # Now data contains only numeric features
        X = data.copy()

    elif dataset_choice == "Dataset 2 (MQTT Unidirectional)":
        # Preprocess for the second dataset
        # -----------------------------------------------
        # Preprocessing Steps:
        # 1. Extract the label from column 19 (1-indexed, index 18)
        # 2. Remove column 20:
        #    - Column 19 (1-indexed) -> index 18: "Label"
        #    - Column 20 (1-indexed) -> index 19: "source_file"
        # -----------------------------------------------
        # Extract the label column (Column 19 → index 18)
        y = data.iloc[:, 18].copy()
        y = y.map(lambda x: 1 if x == 1 else 0)  # make it binary

        # Drop unwanted columns:
        data.drop(data.columns[[0, 1, 18, 19]], axis=1, inplace=True)
        
        # Now data contains only numeric features
        X = data.copy()

    elif dataset_choice == "Dataset 3 (MQTT Bidirectional)":
        # Preprocess for the third dataset
        # -----------------------------------------------
        # Preprocessing Steps:
        # 1. Extract the label from column 32 (1-indexed, index 31)
        # 2. Remove column 33:
        #    - Column 32 (1-indexed) -> index 31: "Label"
        #    - Column 33 (1-indexed) -> index 32: "source_file"
        # -----------------------------------------------
        # Extract the label column (Column 32 → index 31)
        y = data.iloc[:, 31].copy()
        y = y.map(lambda x: 1 if x == 1 else 0)  # make it binary

        # Drop unwanted columns:
        data.drop(data.columns[[0, 1, 31, 32]], axis=1, inplace=True)

        # Now data contains only numeric features
        X = data.copy()

#    # Common preprocessing steps for all datasets
#    # Optional: Check for non-numeric columns before scaling
#    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
#    if len(non_numeric_cols):
#        st.error(f"Non-numeric columns found in features: {list(non_numeric_cols)}")
#        st.stop()
    
    st.write("Shape after preprocessing (features):", X.shape)
    st.write("Label distribution (raw):")
    st.write(y.value_counts())

    # ----------------------
    # Binary Classification Setup (Labels remain as "Normal"/"BENIGN" and "Attack")
    # ----------------------
    st.write("Unique labels:", y.unique())
    
    # ----------------------
    # Feature Scaling: Standardize the features
    # ----------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ----------------------
    # Split Data into Training, Validation, and Test Sets
    # ----------------------
    X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    st.write("Training set shape:", X_train.shape)
    st.write("Validation set shape:", X_val.shape)
    st.write("Test set shape:", X_test.shape)

    # ----------------------
    # Hyperparameter Settings for MLPClassifier via Sidebar
    # ----------------------
    st.sidebar.header("MLPClassifier Hyperparameters")
    hidden_layers = st.sidebar.text_input("Hidden Layer Sizes (comma separated)", value="100", help="Number of neurons in each hidden layer. WEKA auto-calculates this as (attributes + classes) / 2. (CICIDS Default = (74+2)/2 = 38). (MQTT-Uni Default = (31+2)/2 = 16.5~=17). (MQTT-Bi Default = (18+2)/2 = 10). SciKit Default = 100.")
    try:
        hidden_layer_sizes = tuple(int(x.strip()) for x in hidden_layers.split(","))
    except Exception:
        st.sidebar.error("Invalid input for hidden layer sizes. Please enter integers separated by commas.")
        hidden_layer_sizes = (100,)
    activation = st.sidebar.selectbox("Activation Function", ['logistic', 'relu', 'tanh', 'identity'], index=0, help="Activation function for hidden layer. WEKA uses sigmoid (logistic).")
    solver = st.sidebar.selectbox("Solver", ['sgd', 'adam', 'lbfgs'], index=0, help="Solver for weight optimization. WEKA uses a variation of SGD.")
    learning_rate_init = st.sidebar.number_input("Initial Learning Rate", value=0.3, format="%.5f", help="Initial learning rate for weight updates. WEKA uses 0.3.")
    max_iter = st.sidebar.number_input("Max Iterations (Epochs)", value=500, step=50, help="Maximum number of epochs. WEKA defaults to 500.")
    momentum = st.sidebar.number_input("Momentum", value=0.2, format="%.2f", help="Momentum for weight updates. WEKA uses 0.2.")
    early_stopping = st.sidebar.checkbox("Enable Early Stopping", value=True, 
                                         help="Stop training if validation score doesn't improve for a while. Similar to WEKA's validation threshold, which is on by default. ")
    random_state = 42  # for reproducibility use an int value such as 42 (use "None" for non-deterministic/default behavior since WEKA doesn't explicitly configure this setting by default))

    # ----------------------
    # Train the MLPClassifier when the button is pressed
    # ----------------------
    # Initialize a DataFrame to store metrics for comparison
    comparison_df = pd.DataFrame(columns=[
        "Model", "Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "AUC", "MCC", "Cohen's Kappa", "Log Loss", "MAE", "MSE", "RMSE", "R^2"
    ])

    if st.button("Train MLPClassifier"):
        st.write("### Training the MLPClassifier...")
        
        progress = st.progress(0)
        results = {}

        # Capture the start time
        start_time = datetime.now()
        
        # Initialize the MLPClassifier with the selected hyperparameters
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            momentum=momentum,
            early_stopping=early_stopping,
            random_state=random_state
        )

        # Train the model using the training data
        model.fit(X_train, y_train)

        # Capture the end time
        end_time = datetime.now()

        # Calculate the elapsed time
        elapsed_time = end_time - start_time
        st.write(f"Training complete! Time taken: {elapsed_time}")

        st.write("Loading Evaluation Results...")

        # ----------------------
        # Model Evaluation on Test Set
        # ----------------------
        # Get predicted probabilities (if available) or decision function scores
#        if hasattr(model, "predict_proba"):
#            # For binary classification, use probabilities of the "Attack" class
#            # We assume "Attack" is the positive class. Determine index by checking classes_
#            positive_class = "1"
#            class_index = list(model.classes_).index(positive_class)
#            y_scores = model.predict_proba(X_test)[:, class_index]
#        else:
#            y_scores = model.decision_function(X_test)

        # Predict the labels for the test set
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_scores = model.predict_proba(X_test)[:, 1]  # Get scores for the positive class (index 1)
        else:
            y_scores = model.decision_function(X_test) if hasattr(model, "decision_function") else y_pred

        # Compute the confusion matrix and classification report
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred, output_dict=True)

        # Extracting variables for metrics calculations
        TN, FP, FN, TP = cm.ravel()

        # ----------------------
        # Compute Additional Performance Metrics
        # ----------------------
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='binary')
        recall = recall_score(y_test, y_pred, average='binary')
        f1 = f1_score(y_test, y_pred, average='binary')
        mcc = matthews_corrcoef(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)
        logloss = log_loss(y_test, y_scores)  # log_loss uses full probability vectors
        mae = mean_absolute_error(y_test, y_pred)  # Note: For strings, these metrics may be less meaningful
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        auc_score = roc_auc_score(y_test, y_scores)
        fpr, tpr, _ = roc_curve(y_test, y_scores)
        # Save ROC data for multi-curve plot
        roc_data = {'fpr': fpr, 'tpr': tpr, 'auc': auc_score}

        # Append metrics to the DataFrame
        new_row = pd.DataFrame([{
            "Model": "MLPClassifier",
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall (Sensitivity)": recall,
            "F1-Score": f1,
            "AUC": auc_score,
            "MCC": mcc,
            "Cohen's Kappa": kappa,
            "Log Loss": logloss,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R^2": r2,
            "True Positives": TP,
            "True Negatives": TN,
            "False Positives": FP,
            "False Negatives": FN
        }])
        comparison_df = pd.concat([comparison_df, new_row], ignore_index=True)

        # ----------------------
        # Plot and Display Confusion Matrices
        # ----------------------
        st.write("### Confusion Matrix:")
        st.pyplot(plot_confusion_matrix(cm, ["Normal/BENIGN", "Attack"], title='Confusion Matrix'))
        st.pyplot(plot_normalized_confusion_matrix(cm, ["Normal/BENIGN", "Attack"],title='Normalized Confusion Matrix'))

        # Display the classification report as a DataFrame for easier viewing
        with st.expander("ℹ️ About Classification Report"):
            st.markdown("""
            - **Precision**: How many selected items are relevant? (TP / (TP + FP))  
            - **Recall**: How many relevant items are selected? (TP / (TP + FN))  
            - **F1-score**: Harmonic mean of precision and recall  
            - **Support**: Number of actual occurrences of the class in the dataset  
            """)
        st.write("### Classification Report:")
        st.dataframe(pd.DataFrame(cr).transpose())
        st.write(f"### Confusion Matrix Values: TP={TP}, TN={TN}, FP={FP}, FN={FN}")

        # ----------------------
        # Plot ROC and Precision-Recall Curves for Binary Classification
        # ----------------------
        precision, recall, _ = precision_recall_curve(y_test, y_scores)
        st.pyplot(plot_precision_recall_curve(precision, recall, title='Precision-Recall Curve'))
        st.pyplot(plot_roc_curve(fpr, tpr, auc_score, title='ROC Curve'))

        # After the training loop, display the DataFrame
        st.write("## Model Comparison Table")
        st.write(comparison_df)

        # Optionally, display a styled table for better visualization
        st.write(comparison_df.style.highlight_max(color='green'))
        st.write(comparison_df.style.highlight_min(color='red'))