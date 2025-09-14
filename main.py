import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# --- 페이지 기본 설정 ---
st.set_page_config(layout="wide")
st.title("SDOF System: In-depth Response Analysis")

# --- 앱 전체 설명 (타이틀 아래로 이동) ---
with st.expander("이 앱에 대한 설명 보기 (Click to see explanation)"):
    st.markdown("""
    이 앱은 단자유도(Single-Degree-of-Freedom) 시스템의 응답을 두 가지 다른 형태의 하중 조건에 대해 비교 분석합니다.
    
    1.  **해석해 (Analytical Solution)**: 완벽한 단위 임펄스(Unit Impulse) 하중에 대한 이론적인 응답으로, 아래 수식으로 표현됩니다.
        $$ u(t) = \\frac{{1}}{{m \omega_d}} e^{{-\zeta \omega_n t}} \sin(\omega_d t) $$
    2.  **수치해 (Numerical Solution)**: 짧은 지속시간을 갖는 사각형 펄스(Pulse) 하중에 대한 응답으로, Newmark-Beta 수치 적분법을 사용하여 계산됩니다.
    
    왼쪽의 사이드바에서 시스템의 특성과 펄스의 속성을 변경하며, 수치해가 어떻게 이론적인 해석해를 근사해 가는지 단계별로 관찰할 수 있습니다.
    """)

# --- Newmark-Beta Method 함수 (수치해석) ---
def newmark_beta(m, c, k, p, dt):
    gamma = 0.5
    beta = 0.25
    n = len(p)
    u, v, a = np.zeros(n), np.zeros(n), np.zeros(n)
    a[0] = (p[0] - c * v[0] - k * u[0]) / m
    k_hat = k + (gamma / (beta * dt)) * c + (1 / (beta * dt**2)) * m
    for i in range(n - 1):
        dp_hat = (p[i+1] - p[i]) + \
                 ( (1 / (beta * dt)) * m + (gamma / beta) * c ) * v[i] + \
                 ( (1 / (2 * beta)) * m + dt * (gamma / (2 * beta) - 1) * c ) * a[i]
        du = dp_hat / k_hat
        dv = (gamma / (beta * dt)) * du - (gamma / beta) * v[i] + dt * (1 - gamma / (2 * beta)) * a[i]
        da = (1 / (beta * dt**2)) * du - (1 / (beta * dt)) * v[i] - (1 / (2 * beta)) * a[i]
        u[i+1], v[i+1], a[i+1] = u[i] + du, v[i] + dv, a[i] + da
    return u

# --- 사이드바: 사용자 입력 ---
st.sidebar.header("System Properties")
m = st.sidebar.number_input("Mass (m)", value=1.0, min_value=0.1, step=0.1)
k = st.sidebar.number_input("Stiffness (k)", value=100.0, min_value=0.1, step=10.0)
zt = st.sidebar.slider("Damping Ratio (ζ)", 0.0, 0.5, 0.05, 0.01)

# --- 시스템 고유 특성 계산 ---
wn = np.sqrt(k / m)
Tn = 2 * np.pi / wn
c = zt * 2 * np.sqrt(m * k)
wd = wn * np.sqrt(1 - zt**2)

st.sidebar.write("---")
st.sidebar.subheader("Calculated Properties")
st.sidebar.metric(label="Natural Period (Tn)", value=f"{Tn:.3f} s")

st.sidebar.write("---")
st.sidebar.header("Pulse Input")
tau_ratio = st.sidebar.slider("Pulse Duration / Natural Period (τ / Tn)", 0.01, 0.5, 0.25, 0.01)
tau = tau_ratio * Tn
st.sidebar.info(f"Actual Pulse Duration (τ) = {tau:.4f} s")

# --- 시간 벡터 및 동적 dt 계산 ---
t_max = 5 * Tn
dt = min(Tn / 100, tau / 20)
t = np.arange(0, t_max, dt)

# --- ================= SECTION 1: 입력 하중(Pulse) 시각화 ================= ---
st.header("1. Input Pulse Force")
p_uncorrected = np.zeros_like(t)
pulse_indices = np.where(t <= tau)
if tau > 0:
    p_uncorrected[pulse_indices] = 1.0 / tau

fig_pulse, (ax_p1, ax_p2) = plt.subplots(1, 2, figsize=(14, 5))
ax_p1.plot(t, p_uncorrected, 'b-')
ax_p1.set_title("Pulse Force (Full Time History)")
ax_p1.set_xlabel("Time (s)")
ax_p1.set_ylabel("Force")
ax_p1.grid(True)
ax_p2.plot(t, p_uncorrected, 'b-o', markersize=4)
ax_p2.set_title("Pulse Force (Zoomed-in)")
ax_p2.set_xlabel("Time (s)")
ax_p2.set_ylabel("Force")
ax_p2.grid(True)
ax_p2.set_xlim(0, 0.1 * Tn)
st.pyplot(fig_pulse)

# --- ================= SECTION 2: 응답 비교 (면적 보정 전) ================= ---
st.write("---")
st.header("2. Response Comparison (Original Pulse)")
st.markdown("""
**이산화(Discretization)로 인한 면적 오차**: 아래 수치해석에 사용된 펄스는 크기가 `1/τ`로 정의되었습니다. 하지만 데이터 포인트를 직선으로 연결하면 펄스의 끝이 사다리꼴이 되어, 실제 선형보간된 면적은 **1보다 약간 크게(≈1.025)** 됩니다. 이 미세한 차이가 응답의 진폭(amplitude)에 영향을 줍니다.
""")
u_analytical = (1 / (m * wd)) * np.exp(-zt * wn * t) * np.sin(wd * t)
u_numerical_uncorrected = newmark_beta(m, c, k, p_uncorrected, dt)

fig_resp1, (ax_r1a, ax_r1b) = plt.subplots(1, 2, figsize=(14, 5))
ax_r1a.plot(t, u_analytical, 'r--', label='Analytical (Impulse)')
ax_r1a.plot(t, u_numerical_uncorrected, 'b-', label='Numerical (Uncorrected)')
ax_r1a.set_title("Full Response (Uncorrected Pulse)")
ax_r1a.set_xlabel("Time (s)")
ax_r1a.set_ylabel("Displacement, u(t)")
ax_r1a.legend()
ax_r1a.grid(True)
ax_r1b.plot(t, u_analytical, 'r--o', label='Analytical (Impulse)', markersize=4)
ax_r1b.plot(t, u_numerical_uncorrected, 'b-o', label='Numerical (Uncorrected)', markersize=4)
ax_r1b.set_title("Zoomed-in Response (Uncorrected Pulse)")
ax_r1b.set_xlabel("Time (s)")
ax_r1b.set_ylabel("Displacement, u(t)")
ax_r1b.legend()
ax_r1b.grid(True)
ax_r1b.set_xlim(0, 0.1 * Tn)
st.pyplot(fig_resp1)

# --- ============ SECTION 3: 응답 비교 (면적 보정 및 시간 이동) ============ ---
st.write("---")
st.header("3. Response Comparison (Area-Corrected & Time-Shifted)")
st.markdown("""
**시간 지연(Time Delay) 보정**: 펄스 하중은 `τ` 시간 동안 작용하므로, 에너지의 중심은 `t=0`이 아닌 **`t=τ/2`**에 위치합니다. 이로 인해 수치해석 응답은 해석해보다 약간 늦게 피크에 도달하는 시간 지연이 발생합니다. 아래 그래프는 수치해석 결과의 **면적을 1로 보정**하고, 응답을 **`-τ/2`만큼 시간축으로 이동(shift)**하여 위상을 맞춘 결과입니다.
""")
p_corrected = np.zeros_like(t)
num_nonzero_points = len(pulse_indices[0])
if tau > 0 and num_nonzero_points > 1:
    effective_duration = (num_nonzero_points - 0.5) * dt
    corrected_magnitude = 1.0 / effective_duration
    p_corrected[pulse_indices] = corrected_magnitude
elif num_nonzero_points == 1:
    p_corrected[pulse_indices] = 1.0 / dt

u_numerical_corrected = newmark_beta(m, c, k, p_corrected, dt)
t_shifted = t - tau / 2.0

fig_resp2, (ax_r2a, ax_r2b) = plt.subplots(1, 2, figsize=(14, 5))
ax_r2a.plot(t, u_analytical, 'r--', label='Analytical (Impulse)')
ax_r2a.plot(t_shifted, u_numerical_corrected, 'g-', label='Numerical (Corrected & Shifted)')
ax_r2a.set_title("Full Response (Corrected & Shifted)")
ax_r2a.set_xlabel("Time (s)")
ax_r2a.set_ylabel("Displacement, u(t)")
ax_r2a.legend()
ax_r2a.grid(True)
ax_r2a.set_xlim(left=0)
ax_r2b.plot(t, u_analytical, 'r--o', label='Analytical (Impulse)', markersize=4)
ax_r2b.plot(t_shifted, u_numerical_corrected, 'g-o', label='Numerical (Corrected & Shifted)', markersize=4)
ax_r2b.set_title("Zoomed-in Response (Corrected & Shifted)")
ax_r2b.set_xlabel("Time (s)")
ax_r2b.set_ylabel("Displacement, u(t)")
ax_r2b.legend()
ax_r2b.grid(True)
ax_r2b.set_xlim(0, 0.1 * Tn)
st.pyplot(fig_resp2)