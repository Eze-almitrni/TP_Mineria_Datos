"""
AgroNoa Cia. Financiera - (v3: sin anom_prev por colinealidad con NDVI; motivo R05 corregido) SCORING POR CAPACIDAD DE REPAGO (flujo de caja)
==========================================================================
Etapa 1 (regresion):  predecir la COBERTURA DE REPAGO de la campana
                      = flujo disponible del productor / cuota (capital+interes)
Etapa 2 (calibracion): convertir cobertura prevista (+ atraso con proveedores)
                      en PD (prob. de mora > 90 dias) y luego en score 1-1000.
Decision:             corte optimo calculado con costo de default vs. rechazo.

Uso:  pip install pandas numpy scikit-learn requests
      python scoring_agro_noa_v3.py

DATOS
  REAL (si hay internet): clima mensual NASA POWER por departamento.
  REAL (opcional)       : 'rendimientos_magyp.csv' con columnas
                          depto, anio, rend_t_ha  (datosagro.magyp.gob.ar).
                          Si existe, el shock productivo de la zona es el
                          rendimiento real; si no, se usa la anomalia de lluvia.
  SIMULADO              : productores individuales y su flujo (dato bancario
                          no publico). Parametros economicos = SUPUESTOS
                          ILUSTRATIVOS en USD: reemplazar con Margenes
                          Agropecuarios / INTA antes de presentar.
"""
import os, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(7)

# ============================ 0. DEFINICIONES DE NEGOCIO ======================
MAX_HA = 50          # "pequeno productor": hasta 50 ha (ajustar con CNA 2018)
FIN = 0.50           # se financia el 50% del costo directo de la campana
TASA = 0.12          # tasa efectiva de la campana (USD)
SUBSISTENCIA = 1200  # gasto familiar minimo por campana (USD)
LGD = 0.60           # perdida si hay default: 60% del monto prestado
MARGEN = 0.08        # margen neto si el cliente paga: 8% del monto
COSTO_DEFAULT = LGD  # por cada USD prestado a un moroso se pierden 0,60
COSTO_RECHAZO = MARGEN  # por cada USD no prestado a un buen pagador, se pierden 0,08
PD_CORTE = MARGEN / (LGD + MARGEN)   # aprobar si PD < 11,8%
TC_ARS = 1540        # $ por USD (dolar oficial BNA, oct-2026). ACTUALIZAR al presentar.

# Supuestos agronomicos ILUSTRATIVOS (USD/ha): rend t/ha, precio USD/t, costo, sensibilidad
CULT = {
    "cana":   dict(rend=58,  precio=30,  costo_ha=1100, sens=0.10),
    "poroto": dict(rend=1.8, precio=650, costo_ha=520,  sens=0.22),
    "soja":   dict(rend=2.6, precio=320, costo_ha=400,  sens=0.20),
}
# depto: (lat, lon, provincia, cultivo)   [centroides aproximados: verificar]
DEPTOS = {
    "Leales": (-27.19, -65.25, "Tucuman", "cana"),
    "Cruz Alta": (-26.95, -64.97, "Tucuman", "cana"),
    "Simoca": (-27.26, -65.35, "Tucuman", "cana"),
    "Anta": (-25.10, -64.10, "Salta", "poroto"),
    "Oran": (-23.13, -64.33, "Salta", "poroto"),
    "San Martin": (-22.50, -63.80, "Salta", "poroto"),
    "Moreno": (-27.60, -62.40, "Sgo del Estero", "soja"),
    "Copo": (-25.80, -62.80, "Sgo del Estero", "soja"),
    "Alberdi (SdE)": (-26.60, -62.85, "Sgo del Estero", "soja"),
}
ANIOS = list(range(2015, 2025))


# ================================== 1. CLIMA ==================================
def descargar_clima(cache="clima_nasa_power_v2.csv"):
    if os.path.exists(cache):
        return pd.read_csv(cache), False
    try:
        import requests
        filas = []
        for d, (lat, lon, _, _) in DEPTOS.items():
            url = ("https://power.larc.nasa.gov/api/temporal/monthly/point"
                   f"?parameters=PRECTOTCORR,T2M&community=AG&longitude={lon}"
                   f"&latitude={lat}&start=2001&end=2024&format=JSON")
            p = requests.get(url, timeout=60).json()["properties"]["parameter"]
            for ym, pr in p["PRECTOTCORR"].items():
                if ym.endswith("13") or pr < 0:
                    continue
                filas.append((d, int(ym[:4]), pr * pd.Period(ym, "M").days_in_month,
                              p["T2M"][ym]))
        m = pd.DataFrame(filas, columns=["depto", "anio", "mm", "temp"])
        c = m.groupby(["depto", "anio"]).agg(precip_anual=("mm", "sum"),
                                            temp_media=("temp", "mean")).reset_index()
        c.to_csv(cache, index=False)
        return c, False
    except Exception as e:
        print(f"[AVISO] Sin acceso a NASA POWER ({type(e).__name__}). "
              "Clima SIMULADO: correr en PC con internet para datos reales.")
        filas = []
        for d in DEPTOS:
            base, z = RNG.uniform(500, 900), 0.0
            for a in range(2001, 2025):
                z = 0.3 * z + np.sqrt(1 - 0.09) * RNG.normal()      # persistencia
                filas.append((d, a, max(200, base + 170 * z), RNG.normal(20, .6)))
        return pd.DataFrame(filas, columns=["depto", "anio", "precip_anual",
                                            "temp_media"]), True


def preparar_clima(c):
    g = c.groupby("depto")["precip_anual"]
    c["anom_lluvia"] = (c.precip_anual - g.transform("mean")) / g.transform("std")
    c = c.sort_values(["depto", "anio"])
    c["anom_prev"] = c.groupby("depto")["anom_lluvia"].shift(1)
    c["shock"] = c["anom_lluvia"]
    if os.path.exists("rendimientos_magyp.csv"):          # dato real de rendimiento
        r = pd.read_csv("rendimientos_magyp.csv")
        r["z_rend"] = r.groupby("depto").rend_t_ha.transform(lambda s: (s - s.mean()) / s.std())
        c = c.merge(r[["depto", "anio", "z_rend"]], on=["depto", "anio"], how="left")
        c["shock"] = c.z_rend.fillna(c.anom_lluvia)
        print("Usando rendimientos REALES (MAGyP) como shock productivo zonal.")
    return c


# ====================== 2. PRODUCTORES Y FLUJO DE CAJA (sim) ==================
def simular(clima, n=120):
    precio_idx = {(c, a): np.exp(RNG.normal(0, 0.12)) for c in CULT for a in ANIOS}
    out = []
    for _, r in clima[clima.anio.isin(ANIOS)].iterrows():
        prov, cult = DEPTOS[r.depto][2:4]
        cp, k = CULT[cult], n
        sup = np.clip(RNG.lognormal(np.log(18), 0.7, k), 4, MAX_HA)
        ten = RNG.choice(["propietario", "arrendatario", "ocupante"], k, p=[.55, .30, .15])
        ant = RNG.integers(0, 35, k)
        u = RNG.normal(0, 0.15, k)                       # "calidad de manejo" latente
        ins = np.exp(RNG.normal(0, 0.25, k))             # intensidad de insumos
        atraso = np.clip(RNG.gamma(1.5, 8, k), 0, 120)   # dias de atraso con proveedores
        ndvi = np.clip(0.55 + 0.06 * r.anom_prev + 0.5 * u + RNG.normal(0, .04, k), .2, .9)

        eff = (0.004 * np.minimum(ant, 25)
               + np.select([ten == "arrendatario", ten == "ocupante"], [-.04, -.08], 0)
               + u + 0.12 * np.log(ins))
        rend = np.exp(np.log(cp["rend"]) + cp["sens"] * r.shock + eff + RNG.normal(0, .08, k))
        ingreso = rend * sup * cp["precio"] * precio_idx[(cult, r.anio)]
        costo = cp["costo_ha"] * sup * ins
        monto = FIN * costo
        deuda = monto * (1 + TASA)
        flujo = ingreso - costo - SUBSISTENCIA
        cobertura = (ingreso - (1 - FIN) * costo - SUBSISTENCIA) / deuda
        p_conducta = 1 / (1 + np.exp(-(-3.6 + 0.035 * atraso)))
        default = (cobertura < 1) | (RNG.random(k) < p_conducta)
        financiado = RNG.random(k) < np.where((sup > 8) & (ten != "ocupante"), .9, .25)

        out.append(pd.DataFrame({
            "depto": r.depto, "provincia": prov, "cultivo": cult, "anio": r.anio,
            "superficie_ha": sup, "tenencia": ten, "antiguedad_anios": ant,
            "ndvi_pre": ndvi, "anom_prev": r.anom_prev, "atraso_prov_dias": atraso,
            "log_ins_ratio": np.log(ins), "monto_usd": monto,
            "flujo_neto_usd": flujo, "cobertura": cobertura,
            "log_cob": np.log(np.clip(cobertura, 0.05, None)),
            "default": default.astype(int), "financiado": financiado}))
    return pd.concat(out, ignore_index=True)


# =============================== 3. MODELO ====================================
def design(df):
    return pd.DataFrame({
        "log_sup": np.log(df.superficie_ha),
        "antiguedad": df.antiguedad_anios.clip(upper=25),
        "ndvi_pre": df.ndvi_pre,
        "log_ins_ratio": df.log_ins_ratio,
        "ten_arrendatario": (df.tenencia == "arrendatario").astype(float),
        "ten_ocupante": (df.tenencia == "ocupante").astype(float),
        "cult_poroto": (df.cultivo == "poroto").astype(float),
        "cult_soja": (df.cultivo == "soja").astype(float)})


MOTIVOS = {
    "log_sup": "R01 Superficie insuficiente para cubrir la cuota",
    "antiguedad": "R02 Poca experiencia en la actividad",
    "ndvi_pre": "R03 Baja vigorosidad del cultivo (NDVI)",
    "log_ins_ratio": "R05 Gasto en insumos alto respecto del ingreso esperado (cuota elevada)",
    "ten_arrendatario": "R06 Tenencia por arrendamiento",
    "ten_ocupante": "R07 Tenencia sin titulo / ocupacion",
    "atraso": "R08 Atrasos de pago con proveedores"}


class ScoringFlujo:
    def fit(self, df):
        X, y = design(df), df.log_cob
        self.lin = LinearRegression().fit(X, y)
        mu = self.lin.predict(X)
        self.sigma = np.std(y - mu)
        self.lr = LogisticRegression(C=10, max_iter=1000).fit(
            np.c_[mu, df.atraso_prov_dias], df["default"])
        b, c = self.lr.coef_[0]
        self.eff = {col: b * w for col, w in zip(X.columns, self.lin.coef_)
                    if not col.startswith("cult_")}
        self.eff["atraso"] = c
        Xa = X.assign(atraso=df.atraso_prov_dias.values)
        self.ref = {}
        for col, e in self.eff.items():
            if col.startswith("ten_"):
                self.ref[col] = 0.0 if e > 0 else 1.0
            else:
                self.ref[col] = Xa[col].quantile(.9 if e < 0 else .1)
        return self

    def mu(self, df): return self.lin.predict(design(df))

    def pd_(self, df):
        return self.lr.predict_proba(np.c_[self.mu(df), df.atraso_prov_dias])[:, 1]

    def score(self, df):
        p = np.clip(self.pd_(df), 1e-4, 1 - 1e-4)
        return np.clip(700 + 100 / np.log(2) * (np.log((1 - p) / p) - np.log(30)), 1, 1000)

    def reasons(self, df, k=3):
        Xa = design(df).assign(atraso=df.atraso_prov_dias.values)
        C = pd.DataFrame({c: (self.eff[c] * (Xa[c] - self.ref[c])).clip(lower=0)
                          for c in self.eff}, index=df.index)
        return C.apply(lambda r: [MOTIVOS[c] for c in r.nlargest(k).index if r[c] > 0], axis=1)


def ks(y, s):
    d = pd.DataFrame({"y": y, "s": s}).sort_values("s")
    return np.max(np.abs(np.cumsum(d.y) / d.y.sum() - np.cumsum(1 - d.y) / (1 - d.y).sum()))


# ============================== 4. EJECUCION ==================================
def main():
    clima, sim = descargar_clima()
    clima = preparar_clima(clima).dropna(subset=["anom_prev"])
    df = simular(clima)
    print(f"\nFilas: {len(df):,} | default medio: {df['default'].mean():.1%} | "
          f"clima {'SIMULADO' if sim else 'REAL (NASA POWER)'}")
    print(f"Tipo de cambio de referencia: ${TC_ARS:,} por USD (costos en pesos = USD x TC)")
    print(f"Costo de default: {COSTO_DEFAULT:.2f} USD por USD prestado | "
          f"costo de rechazo: {COSTO_RECHAZO:.2f} | corte de PD optimo: {PD_CORTE:.1%}")
    print("\nDefault por ano (riesgo sistemico):")
    print(df.groupby("anio")["default"].mean().round(3).to_string())

    seco = clima[clima.anio.isin(ANIOS)].groupby("anio").shock.mean().idxmin()
    print(f"\nAno de test (shock productivo mas negativo): {seco}")
    tr, te = df[(df.anio != seco) & df.financiado], df[df.anio == seco].copy()

    m = ScoringFlujo().fit(tr)
    te["pd"], te["score"] = m.pd_(te), m.score(te)
    te["cob_p50"] = np.exp(m.mu(te))
    te["cob_p10"] = np.exp(m.mu(te) - 1.28 * m.sigma)

    # --- Benchmarks de caja negra
    Xtr = design(tr).assign(atraso=tr.atraso_prov_dias.values)
    Xte = design(te).assign(atraso=te.atraso_prov_dias.values)
    gbr = HistGradientBoostingRegressor(max_iter=200).fit(Xtr, tr.log_cob)
    gbc = HistGradientBoostingClassifier(max_iter=200).fit(Xtr, tr["default"])
    te["pd_gb"] = gbc.predict_proba(Xte)[:, 1]

    print("\n== ETAPA 1: prediccion de capacidad de repago (log cobertura) ==")
    for nom, msk in [("Financiados", te.financiado), ("Rechazados", ~te.financiado)]:
        t, x = te[msk], Xte[msk.values]
        print(f"{nom:12s} R2 lineal={r2_score(t.log_cob, m.mu(t)):.3f} "
              f"GB={r2_score(t.log_cob, gbr.predict(x)):.3f} | "
              f"MAE lineal={mean_absolute_error(t.log_cob, m.mu(t)):.3f}")

    print("\n== ETAPA 2: discriminacion de default (ano de test) ==")
    for nom, msk in [("Financiados", te.financiado), ("Rechazados", ~te.financiado)]:
        t = te[msk]
        print(f"{nom:12s} AUC score={roc_auc_score(t['default'], t.pd):.3f} "
              f"GB={roc_auc_score(t['default'], t.pd_gb):.3f} "
              f"KS={ks(t['default'], t.pd):.3f}")
    print(f"Calibracion: PD media predicha={te.pd.mean():.1%} vs default real={te['default'].mean():.1%}")

    te["banda"] = pd.cut(te.score, [0, 500, 600, 750, 1000],
                         labels=["D rechazo", "C monto reducido", "B", "A"])
    print("\nBandas de riesgo:")
    print(te.groupby("banda").agg(clientes=("default", "size"),
          default=("default", "mean"), score_medio=("score", "mean")).round(3).to_string())

    # --- Resultado economico: politica de aprobacion
    def resultado(aprueba):
        g = np.where(te["default"] == 1, -LGD, MARGEN) * te.monto_usd
        return (g * aprueba).sum()
    pol = {"Aprobar a todos": np.ones(len(te), bool),
           "Scorecard (corte PD optimo)": (te.pd < PD_CORTE).values,
           "Gradient Boosting (mismo corte)": (te.pd_gb < PD_CORTE).values,
           "Oraculo (cota maxima)": (te["default"] == 0).values}
    print(f"\n== RESULTADO ECONOMICO en el ano seco ({len(te):,} solicitudes) ==")
    for k_, a in pol.items():
        print(f"{k_:32s} aprobacion={a.mean():5.1%}  resultado = USD {resultado(a):>10,.0f}")

    # --- Codigos de razon
    rech = te[te.score < 500].copy()
    rech["motivos"] = m.reasons(rech)
    print("\nEjemplos de rechazo con codigos de razon:")
    for _, r in rech.head(4).iterrows():
        print(f"  {r.depto:12s} {r.superficie_ha:5.1f} ha {r.tenencia:12s} score={r.score:4.0f}"
              f" -> {r.motivos}")

    # --- Justicia: provincia/depto NO son variables del modelo
    te["aprobado"] = te.pd < PD_CORTE
    imp = te.groupby("provincia").agg(aprobacion=("aprobado", "mean"),
                                      default_real=("default", "mean")).round(3)
    imp["ratio_vs_mejor"] = (imp.aprobacion / imp.aprobacion.max()).round(2)
    print("\nImpacto por provincia (regla 80%: ratio >= 0.80). Cultivo y clima son "
          "posibles proxies de zona:")
    print(imp.to_string())

    te.to_csv("resultados_scoring_v3.csv", index=False)
    df.to_csv("dataset_completo_v3.csv", index=False)
    print("\nGuardados: dataset_completo_v3.csv, resultados_scoring_v3.csv")


if __name__ == "__main__":
    main()
