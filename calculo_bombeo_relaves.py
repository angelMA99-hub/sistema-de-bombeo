"""
Cálculo de sistema de bombeo de relaves espesados (fluido de Bingham)
======================================================================
Implementa:
  - Reología de Bingham plástico (tau0, mu_p)
  - Ecuación de Buckingham-Reiner (régimen laminar, solución iterativa)
  - Número de Hedström y criterio de transición de Hanks
  - Pérdida de carga, curva del sistema, potencia hidráulica
  - Radio del núcleo de flujo tapón (plug flow)

Los valores de ejemplo son TÍPICOS de literatura técnica para relave/pasta
espesada (no de un proyecto confidencial específico). Reemplaza el bloque
DATOS DE ENTRADA con los valores reales de tu proyecto para comparar.
"""

import numpy as np
from scipy.optimize import brentq

# ----------------------------------------------------------------------
# 1. DATOS DE ENTRADA
# ----------------------------------------------------------------------

# --- Datos del proceso ---
Q_m3h   = 250.0        # Caudal de diseño [m3/h]
D_m     = 0.25         # Diámetro interno de tubería [m]
L_m     = 3000.0       # Longitud de tubería [m]
H_m     = 60.0         # Desnivel geodésico (elevación neta) [m]

# --- Datos de la pulpa ---
Cw      = 0.62         # Concentración de sólidos en peso [-]
SG_s    = 4.20         # Gravedad específica de sólidos (ej. concentrado Fe) [-]
SG_l    = 1.00         # Gravedad específica del líquido (agua) [-]

# --- Datos reológicos (modelo de Bingham), típicos a Cw=62% ---
tau0_Pa = 28.0         # Esfuerzo de fluencia (yield stress) [Pa]
mu_p_Pa_s = 0.045       # Viscosidad plástica [Pa.s]

# --- Otros ---
g = 9.81                # [m/s2]
eta_bomba = 0.72         # Eficiencia de la bomba [-]
eta_transmision = 0.97   # Eficiencia mecánica de transmisión [-]

# ----------------------------------------------------------------------
# 2. PROPIEDADES DERIVADAS DE LA PULPA
# ----------------------------------------------------------------------

def densidad_pulpa(Cw, SG_s, SG_l):
    """Densidad de la mezcla a partir de %sólidos en peso."""
    return 1.0 / (Cw / SG_s + (1 - Cw) / SG_l)  # SG de la pulpa

SG_m = densidad_pulpa(Cw, SG_s, SG_l)
rho_m = SG_m * 1000.0  # kg/m3

A_m2 = np.pi * D_m**2 / 4.0
Q_m3s = Q_m3h / 3600.0
V_ms = Q_m3s / A_m2

print("="*70)
print("1) PROPIEDADES DE LA PULPA")
print("="*70)
print(f"SG pulpa (rho_m)       : {SG_m:.3f}  ({rho_m:.1f} kg/m3)")
print(f"Área tubería            : {A_m2:.5f} m2")
print(f"Velocidad V              : {V_ms:.3f} m/s")

# ----------------------------------------------------------------------
# 3. NÚMEROS ADIMENSIONALES: Re_Bingham, Hedström
# ----------------------------------------------------------------------

Re_B = (rho_m * V_ms * D_m) / mu_p_Pa_s
He = (rho_m * tau0_Pa * D_m**2) / mu_p_Pa_s**2

print("\n" + "="*70)
print("2) NÚMEROS ADIMENSIONALES")
print("="*70)
print(f"Re_Bingham               : {Re_B:.1f}")
print(f"Número de Hedström (He)  : {He:.1f}")

# --- Reynolds crítico de transición (criterio de Hanks, forma implícita) ---
# Hanks (1963): Re_c/He = ( 1 - (4/3)xc + (1/3)xc^4 ) / (8*xc)   ... resolviendo xc = tau0/tau_w,c
# y  Re_c = He * xc / (8*(1-xc)) ... se resuelve xc de la ecuación característica:
#     xc / (1-xc)^3 = He / 16800   (aprox. de Hanks-Pratt, referencia Chhabra & Richardson)
def hanks_xc(He):
    f = lambda xc: xc / (1 - xc)**3 - He / 16800.0
    return brentq(f, 1e-8, 0.999999)

xc = hanks_xc(He)
Re_crit = He * xc / (8 * (1 - xc))

regimen = "LAMINAR" if Re_B < Re_crit else "TURBULENTO"

print(f"Re crítico (Hanks)       : {Re_crit:.1f}")
print(f"Régimen de flujo         : {regimen}")

# ----------------------------------------------------------------------
# 4. ECUACIÓN DE BUCKINGHAM-REINER (régimen laminar)
#    Resuelta iterativamente para tau_w dado V (caudal conocido)
# ----------------------------------------------------------------------

def Q_bingham(tau_w, tau0, mu_p, R):
    """Caudal teórico de Buckingham-Reiner para un tau_w dado (flujo laminar)."""
    if tau_w <= tau0:
        return 0.0
    x = tau0 / tau_w
    return (np.pi * R**3 * tau_w / (4 * mu_p)) * (1 - (4.0/3.0)*x + (1.0/3.0)*x**4)

def resolver_tau_w(Q_obj, tau0, mu_p, R):
    """Encuentra tau_w tal que Q_bingham(tau_w) = Q_obj."""
    f = lambda tw: Q_bingham(tw, tau0, mu_p, R) - Q_obj
    # límites de búsqueda: desde justo sobre tau0 hasta un valor alto
    lo = tau0 * 1.0000001
    hi = tau0 * 1000
    return brentq(f, lo, hi, xtol=1e-8)

R_m = D_m / 2.0

if regimen == "LAMINAR":
    tau_w = resolver_tau_w(Q_m3s, tau0_Pa, mu_p_Pa_s, R_m)
    dP_dL = 4 * tau_w / D_m          # Pa/m
else:
    # Régimen turbulento: correlación de Darby-Melson (aproximación práctica)
    He_ = He
    Re_ = Re_B
    f_L = 64/Re_ * (1 + (1/6)*(He_/Re_))   # factor laminar de referencia (Darby)
    a = -1.378 * (1 + 0.146 * np.exp(-2.9e-5 * He_))
    f_T = 10**a * Re_**(-0.193)
    f_mix = (f_L**8 + f_T**8) ** (1/8)     # combinación suave (Darby-Melson)
    dP_dL = f_mix * 2 * rho_m * V_ms**2 / D_m
    tau_w = dP_dL * D_m / 4

print("\n" + "="*70)
print("3) ESFUERZO Y GRADIENTE DE PRESIÓN")
print("="*70)
print(f"tau_w (pared)            : {tau_w:.2f} Pa")
print(f"dP/dL                    : {dP_dL:.2f} Pa/m")

# ----------------------------------------------------------------------
# 5. PÉRDIDA DE CARGA Y CURVA DEL SISTEMA
# ----------------------------------------------------------------------

Hf_friccion = (dP_dL * L_m) / (rho_m * g)   # m columna de pulpa
H_sistema = H_m + Hf_friccion

print("\n" + "="*70)
print("4) PÉRDIDA DE CARGA Y ALTURA DEL SISTEMA")
print("="*70)
print(f"Hf (fricción)            : {Hf_friccion:.2f} m")
print(f"H estática (desnivel)    : {H_m:.2f} m")
print(f"H sistema total (TDH)    : {H_sistema:.2f} m")

# ----------------------------------------------------------------------
# 6. RADIO DEL NÚCLEO TAPÓN (PLUG FLOW)
# ----------------------------------------------------------------------

r_plug_R = tau0_Pa / tau_w
print("\n" + "="*70)
print("5) NÚCLEO DE FLUJO TAPÓN")
print("="*70)
print(f"r_plug / R                : {r_plug_R:.3f}  "
      f"({'plug ocupa gran parte del área' if r_plug_R>0.5 else 'plug moderado'})")

# ----------------------------------------------------------------------
# 7. POTENCIA
# ----------------------------------------------------------------------

dP_total_Pa = dP_dL * L_m + rho_m * g * H_m   # incluye estática
Pot_hidraulica_W = Q_m3s * dP_total_Pa
Pot_eje_W = Pot_hidraulica_W / (eta_bomba * eta_transmision)

print("\n" + "="*70)
print("6) POTENCIA")
print("="*70)
print(f"ΔP total                 : {dP_total_Pa/1e3:.1f} kPa")
print(f"Potencia hidráulica      : {Pot_hidraulica_W/1000:.1f} kW")
print(f"Potencia al eje (motor)  : {Pot_eje_W/1000:.1f} kW")

# ----------------------------------------------------------------------
# 8. RESUMEN
# ----------------------------------------------------------------------

print("\n" + "="*70)
print("RESUMEN")
print("="*70)
resumen = {
    "Q [m3/h]": Q_m3h,
    "V [m/s]": round(V_ms, 3),
    "SG pulpa": round(SG_m, 3),
    "Re_Bingham": round(Re_B, 1),
    "Hedström": round(He, 1),
    "Re crítico": round(Re_crit, 1),
    "Régimen": regimen,
    "Hf [m]": round(Hf_friccion, 2),
    "TDH [m]": round(H_sistema, 2),
    "r_plug/R": round(r_plug_R, 3),
    "Potencia eje [kW]": round(Pot_eje_W/1000, 1),
}
for k, v in resumen.items():
    print(f"  {k:<22}: {v}")
