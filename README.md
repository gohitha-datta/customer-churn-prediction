# Customer Churn Prediction Using Machine Learning

## About the Project

Have you ever wondered why customers stop using a service even after being with a company for a long time?

Customer churn is a common challenge for businesses, especially in the telecommunications industry. Losing customers can affect revenue, and understanding why customers leave can help companies take steps to improve their services.

That's what inspired this project.

I built a **Customer Churn Prediction System using Machine Learning** to identify customers who may be likely to leave a telecommunications company. The project uses customer information such as contract type, tenure, monthly charges, internet services and payment methods to predict the likelihood of churn.

I also developed an interactive web application using Streamlit, where users can enter customer details, get predictions and understand why the model made those predictions.

## What I Wanted to Achieve

The main goals of this project were:

- Understand customer data and identify patterns related to churn.
- Build Machine Learning models that can predict whether a customer will leave.
- Compare different algorithms and select a suitable model.
- Improve model performance through cross-validation and hyperparameter tuning.
- Find a suitable prediction threshold for identifying potential churners.
- Use SHAP to understand how different customer characteristics influence predictions.
- Build a simple, interactive application that anyone can use without writing Python code.

## Dataset

For this project, I used the **IBM Telco Customer Churn dataset**.

The dataset contains information about telecommunications customers, including their personal details, subscribed services, contract information and billing details.

A few details about the dataset:

- Number of customer records: 7,043
- Number of original columns: 21
- Target column: `Churn`
- Input features used for prediction: 19

The target column tells us whether a customer stayed with the company or left.

Before training the models, I explored the dataset, handled missing values, checked for duplicates and prepared the data for Machine Learning.

The dataset is not included in this repository. To run the complete notebook workflow, place the CSV file at:

`data/raw/Telco-Customer-Churn.csv`

## How the Project Works

I followed these steps while developing the project:

1. **Data Collection:** Loaded the Telco Customer Churn dataset.
2. **Exploratory Data Analysis:** Studied customer information and looked for patterns related to churn.
3. **Data Cleaning:** Handled missing values and checked the dataset for duplicates and inconsistencies.
4. **Data Preprocessing:** Prepared numerical and categorical features for Machine Learning.
5. **Train-Test Split:** Divided the data into training and testing sets.
6. **Model Building:** Trained Logistic Regression, Random Forest and XGBoost models.
7. **Model Comparison:** Evaluated the models using multiple performance metrics and cross-validation.
8. **Hyperparameter Tuning:** Experimented with different model settings to improve performance.
9. **Threshold Selection:** Tested different classification thresholds to improve churn detection.
10. **Model Explainability:** Used SHAP to understand which features influenced predictions.
11. **Web Application:** Built a Streamlit application to make predictions using customer information.

## Machine Learning Models

I experimented with three classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

After comparing their performance and tuning the promising models, I selected **XGBoost** as the final model.

### Final XGBoost Settings

These are the hyperparameters that produced the best Average Precision score during my randomized search:

| Hyperparameter | Selected Value |
|---|---:|
| n_estimators | 200 |
| learning_rate | 0.03 |
| max_depth | 4 |
| subsample | 0.8 |
| colsample_bytree | 1.0 |
| min_child_weight | 1 |

### Model Performance

I evaluated the models using a held-out test dataset.

One important part of this project was experimenting with the classification threshold. By default, a model classifies a customer as a churner when the predicted probability reaches 50%. However, I also tested a lower threshold of 30% to identify more potential churners.

Here are the results for XGBoost:

| Evaluation Metric | Threshold 0.50 | Threshold 0.30 |
|---|---:|---:|
| Accuracy | 80.84% | 75.94% |
| Precision | 67.33% | 53.25% |
| Recall | 54.01% | 76.74% |
| F1-score | 59.94% | 62.87% |
| ROC-AUC | 84.73% | 84.73% |
| Average Precision | 66.08% | 66.08% |

The final classification threshold was set to **0.30**.

I chose this threshold because identifying more customers who might leave was an important goal of the project. It improved recall from 54.01% to 76.74%, although it also increased the number of false-positive predictions.

During hyperparameter tuning, XGBoost achieved a cross-validation Average Precision score of **67.01%**.

*Evaluation note: The held-out test set was examined during earlier model comparisons and threshold experiments. Therefore, these figures should be treated as project evaluation results rather than an independent final performance estimate.*

## Understanding Predictions with SHAP

I didn't want the application to simply say whether a customer might leave. I also wanted to understand **why the model made that prediction**.

For this, I used SHAP (SHapley Additive exPlanations).

SHAP helped me understand how individual customer characteristics influence the model's predicted churn probability.

Some of the important features identified during the analysis were:

- Contract type
- Customer tenure
- Monthly charges
- Internet service
- Online security
- Payment method
- Technical support

I created three types of SHAP visualizations:

- **Feature Importance Plot:** Shows which features have the greatest overall influence on the model's predictions.
- **Beeswarm Plot:** Shows how different feature values influence predictions across multiple customers.
- **Waterfall Plot:** Explains how individual features contribute to a particular customer's prediction.

I also saved an individual customer's SHAP contributions as a CSV file.

These explanations show patterns learned by the model. They do not establish that a particular customer characteristic causes churn.

## Streamlit Web Application

After completing the Machine Learning workflow, I wanted to make the model easier to use.

I built a web application using Streamlit so that users can enter customer information and get a prediction without needing to interact with the notebook.

The application currently includes:

- A form to enter all 19 customer features.
- Churn probability calculated by the trained XGBoost model.
- A final prediction of Churn or Stayed.
- Customer risk status and classification threshold.
- Individual SHAP waterfall explanations.
- A summary of features increasing and decreasing the churn prediction.
- Suggested customer retention actions.
- Downloadable customer prediction reports in CSV format.
- Persistent prediction history stored in Supabase PostgreSQL or local SQLite, depending on configuration.
- An option to download prediction history.

The application uses the saved model pipeline, so the same preprocessing steps used during training are applied to new customer information.

## Project Structure

```text
customer-churn-prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── final_churn_model.joblib
│   └── shap_background_data.joblib
│
├── notebooks/
│   └── 01_initial_setup.ipynb
│
├── reports/
│   ├── customer_1_shap_explanation.csv
│   ├── shap_beeswarm_plot.png
│   ├── shap_feature_importance.png
│   └── shap_waterfall_customer.png
│
├── src/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project on Your Computer

Want to try the application yourself? Follow these steps.

### Step 1: Clone the repository

```bash
git clone https://github.com/gohitha-datta/customer-churn-prediction.git
```

### Step 2: Open the project folder

```bash
cd customer-churn-prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 6: Start the Streamlit application

```bash
streamlit run app/app.py
```

Once the application starts, open the local URL displayed in your terminal. It will usually be:

`http://localhost:8501`

The saved XGBoost model and SHAP background data are included in the repository, so the Streamlit application can load them without retraining the model.

To run the complete notebook workflow from the beginning, download the IBM Telco Customer Churn dataset and place it at the path mentioned in the Dataset section.

## Running the Application with Docker

You can also run this project using Docker, without installing all the Python libraries directly on your computer.

### 1. Install Docker Desktop

Download and install Docker Desktop:

https://www.docker.com/products/docker-desktop/

Make sure Docker Desktop is running.

### 2. Clone the project

```bash
git clone https://github.com/gohitha-datta/customer-churn-prediction.git
```

### 3. Open the project folder

```bash
cd customer-churn-prediction
```

### 4. Build the Docker image

```bash
docker build -t customer-churn-prediction .
```

This creates a Docker image containing the Python environment, required libraries, Streamlit application and saved model files.

### 5. Start the Docker container

```bash
docker run -d --name churn-app -p 8503:8501 customer-churn-prediction
```

### 6. Open the application

Visit:

http://localhost:8503

The Customer Churn Prediction application should now be available in your browser.

### 7. Stop the container

When you finish using the application, run:

```bash
docker stop churn-app
```

To start it again:

```bash
docker start churn-app
```

To remove the stopped container:

```bash
docker rm churn-app
```

The Docker image remains available until you remove it separately.

### Running with Docker Compose

Docker Compose makes it easier to build, start and manage the application. It also keeps prediction history persistent using a local SQLite database.

**1. Build and start the application**

```bash
docker compose up --build -d
```

**2. Check the container status**

```bash
docker compose ps
```

**3. Open the application**

Visit:

http://localhost:8504

**4. Stop the application**

```bash
docker compose down
```

The prediction history is stored in `database/prediction_history.db` on your computer. The Docker Compose volume maps this folder to the container, so prediction records remain available even after the container is removed and recreated.

### Running the Published Image from Docker Hub

The project is also available as a public Docker image. You can run it without building the image yourself.

**Docker Hub Repository:**

https://hub.docker.com/r/datta2601/customer-churn-prediction

**Published image:** `datta2601/customer-churn-prediction:v1.3`

**1. Download the image**

```bash
docker pull datta2601/customer-churn-prediction:v1.3
```

**2. Run the application**

For Windows PowerShell:

```powershell
docker run -d --name churn-app -p 8501:8501 -v "${PWD}\database:/app/database" datta2601/customer-churn-prediction:v1.3
```

For macOS or Linux:

```bash
docker run -d --name churn-app -p 8501:8501 -v "$(pwd)/database:/app/database" datta2601/customer-churn-prediction:v1.3
```

**3. Open the application**

Visit:

http://localhost:8501

**4. Stop the container**

```bash
docker stop churn-app
```

To start it again:

```bash
docker start churn-app
```

To remove the container:

```bash
docker rm churn-app
```


### Database Architecture and Prediction History

This project supports two database systems depending on the deployment environment.

**1. Supabase PostgreSQL (Cloud Application)**

The deployed Streamlit Cloud application uses Supabase PostgreSQL to store customer prediction history.

- Stores churn probability, predicted class, classification threshold and timestamp.
- Maintains prediction history across application restarts and browser refreshes.
- Uses secure database credentials stored in Streamlit Cloud Secrets.
- Supports migration of historical prediction records from SQLite.

**2. SQLite (Local and Docker Applications)**

Local Docker deployments use SQLite when Supabase credentials are not configured.

The database is stored at:

`database/prediction_history.db`

Docker Compose mounts the local database folder into the container:

```yaml
volumes:
  - ./database:/app/database
```

This preserves prediction history even when the Docker container is removed and recreated, provided the same database folder is mounted.

**3. Database Selection**

The application automatically selects its database:

| Environment | Database |
|---|---|
| Streamlit Cloud | Supabase PostgreSQL |
| Local VS Code with Supabase secrets | Supabase PostgreSQL |
| Docker without Supabase secrets | SQLite |

**4. Security**

- Supabase credentials are stored in Streamlit Secrets or the local `.streamlit/secrets.toml` file.
- Secret files are excluded from Git using `.gitignore`.
- SQLite database files are excluded from Git to protect prediction records.
- Supabase Row Level Security (RLS) is enabled on the predictions table.

The database manager in `src/database_manager.py` handles database connections, prediction storage and history retrieval.

The Streamlit interface does not expose a control for clearing prediction history.

The Supabase application role was tested to allow INSERT and SELECT operations while blocking UPDATE and DELETE operations.

The local Docker deployment uses SQLite and a mounted database folder for persistent storage. PostgreSQL role permissions do not apply to SQLite.


## What I'd Like to Improve Next

With the core machine learning pipeline, web application, cloud database and Docker deployment completed, the next improvements I would like to explore are:

- Add user authentication and role-based access.
- Build an advanced dashboard to explore customer churn statistics.
- Implement customer segmentation to identify groups with similar churn patterns.
- Monitor model performance and develop an automated retraining workflow.
- Improve model evaluation using a completely untouched test dataset.
- Add automated testing and continuous integration.

These improvements could make the application more reliable, scalable and useful for real-world business decision-making.

## Final Note

This project gave me an opportunity to work through the complete Machine Learning process, starting with raw customer data and ending with an interactive application.

I got to explore data, experiment with different algorithms, evaluate model performance, understand predictions using SHAP and connect everything through Streamlit.

It was a good learning experience because it helped me understand not just how to train a Machine Learning model, but also how to turn it into something that people can actually use.

**Project:** Customer Churn Prediction Using Machine Learning

**Author:** Gohitha Datta

**GitHub:** [gohitha-datta] (https://github.com/gohitha-datta)