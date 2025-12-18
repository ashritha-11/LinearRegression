import streamlit as st
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ---------------- Page Configuration ----------------
st.set_page_config(page_title="Linear Regression", layout="centered")

# ---------------- Load CSS ----------------
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# ---------------- Title ----------------
st.markdown("""
<div class="card">
    <h1>Linear Regression</h1>
    <p>Predict <b>Tip Amount</b> from <b>Total Bill</b> using Linear Regression</p>
</div>
""", unsafe_allow_html=True)

# ---------------- Load Data ----------------
@st.cache_data
def load_data():
    return sns.load_dataset("tips")

df = load_data()

# ---------------- Dataset Preview ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- Prepare Data ----------------
X = df[["total_bill"]]
y = df["tip"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- Train Model ----------------
model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# ---------------- Metrics ----------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# ---------------- Visualization ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Total Bill vs Tip Amount")

fig, ax = plt.subplots()
ax.scatter(df["total_bill"], df["tip"], alpha=0.6, label="Actual Data")

# Regression line
bill_range = np.linspace(df["total_bill"].min(), df["total_bill"].max(), 100)
bill_scaled = scaler.transform(bill_range.reshape(-1, 1))
tip_pred_line = model.predict(bill_scaled)

ax.plot(bill_range, tip_pred_line, color="red", label="Regression Line")
ax.set_xlabel("Total Bill ($)")
ax.set_ylabel("Tip Amount ($)")
ax.legend()

st.pyplot(fig)  # ✅ CORRECT FUNCTION
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- Model Performance ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2, c3, c4 = st.columns(4)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("MSE", f"{mse:.2f}")
c3.metric("RMSE", f"{rmse:.2f}")
c4.metric("R² Score", f"{r2:.2f}")

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- Model Coefficients ----------------
st.markdown(f"""
<div class="card">
    <h3>Model Coefficients</h3>
    <p><b>Slope (m):</b> {model.coef_[0]:.4f}</p>
    <p><b>Intercept (c):</b> {model.intercept_:.4f}</p>
</div>
""", unsafe_allow_html=True)

# ---------------- Prediction ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)

bill = st.slider(
    "Select Total Bill ($)",
    float(df.total_bill.min()),
    float(df.total_bill.max()),
    30.0
)

bill_scaled = scaler.transform([[bill]])
tip = model.predict(bill_scaled)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Tip: ${tip:.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)
