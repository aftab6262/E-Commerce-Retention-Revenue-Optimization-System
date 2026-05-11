Nexus AI: Enterprise E-Commerce Retention & Revenue Optimization System

PROJECT OVERVIEW
----------------
Nexus AI is an advanced predictive analytics system designed for e-commerce businesses. Its primary goal is to identify at-risk customers, forecast their expected lifetime value (LTV), and minimize revenue loss before it happens. By integrating classification and regression models, the system provides actionable business intelligence to marketing and customer success teams.

KEY FEATURES
------------
* Predictive Churn Engine: Forecasts the probability of a customer leaving the platform using a Random Forest Classifier.
* Revenue at Risk Calculation: Dynamically calculates potential financial loss by integrating Churn Risk with LTV.
* Deep EDA Dashboard: Visualizes complex patterns using 3D Scatter Plots, Correlation Heatmaps, and Sunburst Charts (powered by Plotly).
* Automated Segmentation: Groups customers into VIP, At-Risk, and Deal Hunters using K-Means Clustering.
* History Tracking: Logs real-time predictions for session analysis and allows exporting to CSV.
* Modern UI/UX: Features a premium, glassmorphism-inspired interface with interactive gauge charts.

FOLDER STRUCTURE
----------------
* app.py                      : Main Streamlit application file (UI and Dashboard).
* requirements.txt            : List of required Python libraries for deployment.
* README.txt                  : Project documentation and setup instructions.
* Nexus_AI_Project_Report_Editable.docx : Final project report detailing methodology.
* data/                       : Directory for datasets.
  - ecommerce_data.csv        : The generated 15,000 record ecommerce dataset.
* model/                      : Directory for trained models.
  - churn_model.pkl           : Trained model for churn prediction.
  - spend_model.pkl           : Trained model for LTV prediction.
  - segment_model.pkl         : Trained K-Means model for segmentation.
  - scaler.pkl                : StandardScaler object for data normalization.
* notebook/                   : Directory for backend scripts.
  - train_models.py           : Script for data generation, pre-processing, and model training.

INSTALLATION & USAGE
--------------------
1. Setup Environment:
   Ensure you have Python 3.8+ installed. It is recommended to use a virtual environment.

2. Install Dependencies:
   Open your terminal/command prompt, navigate to the project directory, and run:
   pip install -r requirements.txt

3. Train Models (First Time Only):
   Before running the app, you must generate the dataset and train the models. Run:
   python notebook/train_models.py
   (This will create the ecommerce_data.csv in the data folder and the .pkl files in the model folder).

4. Run the Application:
   Once the models are trained, start the dashboard by running:
   streamlit run app.py

5. Access the Dashboard:
   The application will open in your default web browser (usually at http://localhost:8501).

TECHNOLOGY STACK
----------------
* Language : Python
* Core ML  : Scikit-Learn, Imbalanced-learn (SMOTE)
* Data     : Pandas, Numpy
* Visuals  : Plotly, Streamlit
* UI       : Custom CSS within Streamlit