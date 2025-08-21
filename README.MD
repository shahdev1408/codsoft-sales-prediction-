# Sales Prediction Dashboard

This project is a **Sales Prediction Web App** built using **Streamlit** and a trained Machine Learning model (stored in a `.pkl` file).  
The app allows users to input advertisement budgets for **TV, Radio, and Newspaper**, and predicts the corresponding **sales revenue**.  
It also provides an **interactive dashboard** with charts and user-friendly sliders/dropdowns.

---

## 📂 Project Structure

sales-prediction/
│
├── app.py # Main Streamlit app
├── model.pkl # Trained ML model (already generated)
├── README.md # Project documentation
└── requirements.txt # Required Python libraries

yaml
Copy
Edit

---

## 🚀 Features

- Interactive **dashboard with modern UI**
- Dropdown/slider options for **TV, Radio, Newspaper** advertisement budgets
- Real-time **sales prediction**
- Dynamic visualizations of prediction trends
- Model automatically loads from `model.pkl`

---

## 🛠 Installation & Setup

Follow these steps to run the app locally:

### 1. Clone the Repository
```bash
git clone <your-repo-link>
cd sales-prediction
2. Create Virtual Environment (Optional but Recommended)
bash
Copy
Edit
python -m venv venv
venv\Scripts\activate   # On Windows
source venv/bin/activate   # On Mac/Linux
3. Install Dependencies
bash
Copy
Edit
pip install -r requirements.txt
4. Run the Streamlit App
bash
Copy
Edit
streamlit run app.py
Then open the local URL (usually http://localhost:8501) in your browser.

📊 Example Inputs
TV Budget: 100

Radio Budget: 30

Newspaper Budget: 20

➡️ Predicted Sales: e.g., 15.2 units

🧾 Requirements
All required Python packages are listed in requirements.txt.
Typical libraries:

streamlit

scikit-learn

pandas

numpy

matplotlib

📌 Notes
Ensure your model.pkl file is present in the project root.

If you want to retrain the model, you can create a separate Jupyter Notebook or Python script to generate a new model.pkl.

🎯 Usage
This app is useful for:

Businesses wanting to understand sales impact based on ad budgets

Data science project showcase

Learning Streamlit dashboards + Machine Learning integration