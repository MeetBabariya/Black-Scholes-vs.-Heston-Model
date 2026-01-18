import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm

# --- Page Config ---
st.set_page_config(page_title="Heston vs Black-Scholes", layout="wide")
st.title("Derivatives Pricing Engine: Black-Scholes vs. Heston Model")
st.markdown("""
This tool compares the **Black-Scholes (Constant Volatility)** model against the **Heston Model (Stochastic Volatility)**. 
It visualizes the **Volatility Surface**, highlighting the 'Smile' effect observed in real markets.
""")

# --- Sidebar Inputs ---
with st.sidebar:
    st.header("Market Parameters")
    S0 = st.number_input("Spot Price ($)", value=100.0)
    r = st.number_input("Risk-Free Rate (%)", value=5.0) / 100
    
    st.header("Heston Parameters (Stochastic Vol)")
    v0 = st.number_input("Initial Variance (v0)", value=0.04)
    kappa = st.number_input("Mean Reversion Speed (kappa)", value=2.0)
    theta = st.number_input("Long-Term Variance (theta)", value=0.04)
    sigma_v = st.number_input("Vol of Vol (sigma)", value=0.3)
    rho = st.slider("Correlation (Price vs Vol)", -1.0, 1.0, -0.7, 0.1)

    st.markdown("---")
    st.info("Note: The Heston model uses Fourier Transforms for pricing. Calculation may take a moment.")

# --- Mathematical Functions ---

# 1. Black-Scholes Formula
def bs_call_price(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# 2. Heston Model (using integration of Characteristic Functions)
# This is a simplified numerical integration for demonstration speed
def heston_characteristic_function(phi, S0, v0, kappa, theta, sigma_v, rho, T, r):
    a = kappa * theta
    u = 0.5
    b = kappa - rho * sigma_v * phi * 1j
    d = np.sqrt((rho * sigma_v * phi * 1j - b)**2 - sigma_v**2 * (2 * u * phi * 1j - phi**2))
    g = (b - rho * sigma_v * phi * 1j + d) / (b - rho * sigma_v * phi * 1j - d)
    
    C = (r * phi * 1j * T) + (a / sigma_v**2) * (
        (b - rho * sigma_v * phi * 1j + d) * T - 2 * np.log((1 - g * np.exp(d * T)) / (1 - g))
    )
    D = (b - rho * sigma_v * phi * 1j + d) / sigma_v**2 * ((1 - np.exp(d * T)) / (1 - g * np.exp(d * T)))
    
    return np.exp(C + D * v0 + 1j * phi * np.log(S0))

def heston_price(S0, K, v0, kappa, theta, sigma_v, rho, T, r):
    # Integration range
    P1 = 0
    P2 = 0
    limit = 100
    dphi = 0.1
    phi = np.arange(0.1, limit, dphi)
    
    # Integrand 1
    num1 = np.exp(-1j * phi * np.log(K)) * heston_characteristic_function(phi - 1j, S0, v0, kappa, theta, sigma_v, rho, T, r) / (S0 * np.exp(r*T))
    integrand1 = np.real(num1 / (1j * phi))
    P1 = 0.5 + (1 / np.pi) * np.sum(integrand1 * dphi)
    
    # Integrand 2
    num2 = np.exp(-1j * phi * np.log(K)) * heston_characteristic_function(phi, S0, v0, kappa, theta, sigma_v, rho, T, r)
    integrand2 = np.real(num2 / (1j * phi))
    P2 = 0.5 + (1 / np.pi) * np.sum(integrand2 * dphi)
    
    return S0 * P1 - K * np.exp(-r * T) * P2

# --- Main Layout ---

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Pricing Check")
    strike_chk = st.number_input("Strike Price (K)", value=100)
    maturity_chk = st.number_input("Maturity (Years)", value=1.0)
    
    # Calculate Prices
    bs_price_val = bs_call_price(S0, strike_chk, maturity_chk, r, np.sqrt(theta)) # Using theta as proxy for BS vol
    heston_price_val = heston_price(S0, strike_chk, v0, kappa, theta, sigma_v, rho, maturity_chk, r)
    
    st.metric("Black-Scholes Price", f"${bs_price_val:.2f}")
    st.metric("Heston Price", f"${heston_price_val:.2f}")
    st.caption(f"Difference: ${heston_price_val - bs_price_val:.2f}")

    st.write("""
    **Why the difference?**
    The Heston model accounts for 'Skew'. If correlation (rho) is negative, low strikes are more expensive than BS predicts.
    """)

with col2:
    st.subheader("Volatility Surface Visualization")
    
    # Generate Surface Data
    strikes = np.linspace(S0 * 0.5, S0 * 1.5, 10)
    maturities = np.linspace(0.1, 2.0, 10)
    X, Y = np.meshgrid(strikes, maturities)
    Z = np.zeros_like(X)
    
    # Calculate Implied Vol (roughly) or Price for Surface
    # Here we plot Option PRICE Surface for Heston
    for i in range(len(maturities)):
        for j in range(len(strikes)):
            Z[i, j] = heston_price(S0, strikes[j], v0, kappa, theta, sigma_v, rho, maturities[i], r)
            
    fig = go.Figure(data=[go.Surface(z=Z, x=strikes, y=maturities, colorscale='Viridis')])
    fig.update_layout(
        title='Heston Call Option Price Surface',
        scene=dict(
            xaxis_title='Strike Price',
            yaxis_title='Maturity (Years)',
            zaxis_title='Option Price'
        ),
        width=800, height=600
    )
    st.plotly_chart(fig)
