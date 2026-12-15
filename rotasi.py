"""rotasi.py - Model dinamika rotasi: benda menggelinding / selip pada bidang miring.

Konvensi
--------
* Sumbu x searah lereng ke bawah (positif); x = 0 di posisi awal pusat massa.
* omega positif = putaran yang menyertai menggelinding ke bawah (kondisi tanpa slip: v = R*omega).
* u = v - R*omega = kecepatan selip titik kontak (u > 0: benda "meluncur" lebih cepat dari putarannya).
* Gaya gesek f diambil positif bila searah naik lereng (melawan gerak turun).

Model (benda tegar, bidang miring datar, gerak 2D dalam bidang)
-------------------------------------------------------------
Translasi : M a = M g sin(th) - f - c|v|v
Rotasi    : I alpha = f R            , I = k M R^2
Menggelinding (u = 0): a = R alpha  ->  f = k M a ,  a = (M g sin th - c|v|v) / (M (1+k))
Selip (u != 0)       : f = sgn(u) mu_k M g cos(th)
Syarat tanpa slip    : |f| <= mu_s M g cos(th)   (tanpa hambatan udara: mu_s >= k/(1+k) tan th)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

import numpy as np

G = 9.80665  # m/s^2, gravitasi standar (CGPM 1901)

# Faktor bentuk k = I/(M R^2) untuk benda homogen standar
BENTUK = {
    "gelang_tipis": 1.0,
    "silinder_pejal": 0.5,
    "bola_pejal": 0.4,
    "kulit_bola_tipis": 2.0 / 3.0,
}


@dataclass(frozen=True)
class Params:
    M: float = 0.5301        # massa [kg]
    R: float = 0.025         # jari-jari [m]
    k: float = 0.5           # faktor bentuk I/(M R^2) [-]
    theta_deg: float = 20.0  # sudut bidang miring [derajat]
    L: float = 1.0           # panjang lintasan [m]
    mu_s: float = 0.30       # koefisien gesek statis [-]
    mu_k: float = 0.27       # koefisien gesek kinetik [-]
    c_drag: float = 0.003    # koefisien hambat udara kuadratik c = 0.5*rho*Cd*A [kg/m]
    v0: float = 0.0          # kecepatan awal [m/s]
    w0: float = 0.0          # kecepatan sudut awal [rad/s]
    dt: float = 1e-3         # langkah waktu [s]
    metode: str = "rk4"      # "rk4" atau "euler"

    @property
    def I(self) -> float:
        return self.k * self.M * self.R ** 2

    @property
    def th(self) -> float:
        return math.radians(self.theta_deg)


def ubah(p: Params, **kw) -> Params:
    """Salinan Params dengan beberapa nilai diubah."""
    return replace(p, **kw)


def params_dari_config(cfg: dict, **override) -> Params:
    """Bangun Params dari config.json (massa dihitung dari rapat massa dan dimensi)."""
    b, bid, u, n = cfg["benda"], cfg["bidang"], cfg["udara"], cfg["numerik"]
    R = b["R_m"]
    M = b["rho_kg_m3"] * math.pi * R ** 2 * b["panjang_m"]
    A = 2 * R * b["panjang_m"]  # luas frontal silinder (aliran tegak lurus sumbu)
    c = 0.5 * u["rho_kg_m3"] * u["Cd"] * A
    p = Params(M=M, R=R, k=b["k"], theta_deg=bid["theta_deg"], L=bid["L_m"],
               mu_s=bid["mu_s"], mu_k=bid["mu_k"], c_drag=c, dt=n["dt_s"], metode=n["metode"])
    return replace(p, **override) if override else p


# ---------------------------------------------------------------- integrator
def _rhs(y, p: Params, mode: int):
    """Turunan keadaan y = [x, v, phi, w, W_udara, W_gesek, S_selip]."""
    v, w = y[1], y[3]
    s, c = math.sin(p.th), math.cos(p.th)
    Fd = p.c_drag * v * abs(v)
    u = v - p.R * w
    if mode == 0:  # menggelinding tanpa slip
        a = (p.M * G * s - Fd) / (p.M * (1.0 + p.k))
        al = a / p.R
        dWf = 0.0
        dS = 0.0
    else:          # selip: gesek kinetik melawan arah u
        f = mode * p.mu_k * p.M * G * c
        a = (p.M * G * s - Fd - f) / p.M
        al = f * p.R / p.I
        dWf = abs(f * u)
        dS = abs(u)
    return np.array([v, a, w, al, Fd * v, dWf, dS])


def _step(y, p: Params, mode: int, h: float):
    if p.metode == "euler":
        return y + h * _rhs(y, p, mode)
    k1 = _rhs(y, p, mode)
    k2 = _rhs(y + 0.5 * h * k1, p, mode)
    k3 = _rhs(y + 0.5 * h * k2, p, mode)
    k4 = _rhs(y + h * k3, p, mode)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _mode(y, p: Params, tol: float = 1e-9) -> int:
    """0 = menggelinding, +1 / -1 = selip dengan tanda u."""
    v, w = y[1], y[3]
    u = v - p.R * w
    if abs(u) > tol:
        return 1 if u > 0 else -1
    s, c = math.sin(p.th), math.cos(p.th)
    a = (p.M * G * s - p.c_drag * v * abs(v)) / (p.M * (1.0 + p.k))
    f = p.k * p.M * a  # gesek yang diperlukan agar tanpa slip
    if abs(f) <= p.mu_s * p.M * G * c:
        return 0
    return 1 if f > 0 else -1


def _cari(y, p, mode, h, fungsi, iterasi=60):
    """Cari h* dalam [0, h] tempat fungsi(langkah) berganti tanda (bisection)."""
    f0 = fungsi(y)
    lo, hi = 0.0, h
    for _ in range(iterasi):
        mid = 0.5 * (lo + hi)
        if fungsi(_step(y, p, mode, mid)) * f0 > 0:
            lo = mid
        else:
            hi = mid
    return hi


def simulasi(p: Params, t_max: float = 10.0, berhenti_di_L: bool = True) -> dict:
    """Integrasi waktu dengan pergantian mode (menggelinding <-> selip) dan deteksi kejadian."""
    y = np.array([0.0, p.v0, 0.0, p.w0, 0.0, 0.0, 0.0])
    t = 0.0
    T, Y, MODE = [t], [y.copy()], []
    t_L = None
    while t < t_max - 1e-12:
        mode = _mode(y, p)
        if mode == 0:
            y[3] = y[1] / p.R  # hilangkan drift numerik pada kendala
        h = min(p.dt, t_max - t)
        yn = _step(y, p, mode, h)
        kejadian = []
        if berhenti_di_L and yn[0] >= p.L:
            kejadian.append(("L", _cari(y, p, mode, h, lambda z: z[0] - p.L)))
        if mode != 0 and (y[1] - p.R * y[3]) * (yn[1] - p.R * yn[3]) < 0:
            kejadian.append(("u", _cari(y, p, mode, h, lambda z: z[1] - p.R * z[3])))
        if kejadian:
            nama, he = min(kejadian, key=lambda e: e[1])
            yn = _step(y, p, mode, he)
            h = he
            if nama == "u":
                yn[3] = yn[1] / p.R  # selip berhenti: kunci kendala
        t += h
        y = yn
        T.append(t)
        Y.append(y.copy())
        MODE.append(mode)
        if kejadian and nama == "L":
            t_L = t
            break
    Y = np.array(Y)
    return {"t": np.array(T), "x": Y[:, 0], "v": Y[:, 1], "phi": Y[:, 2], "w": Y[:, 3],
            "W_udara": Y[:, 4], "W_gesek": Y[:, 5], "S_selip": Y[:, 6],
            "mode": np.array(MODE + [MODE[-1] if MODE else 0]), "t_L": t_L}


def residu_energi(p: Params, h: dict) -> np.ndarray:
    """Neraca energi: M g x sin(th) + KE0 - KE - W_udara - W_gesek (harus ~ 0)."""
    ke0 = 0.5 * p.M * p.v0 ** 2 + 0.5 * p.I * p.w0 ** 2
    ke = 0.5 * p.M * h["v"] ** 2 + 0.5 * p.I * h["w"] ** 2
    return p.M * G * math.sin(p.th) * h["x"] + ke0 - ke - h["W_udara"] - h["W_gesek"]


# ------------------------------------------------------- pembanding analitik
def mu_min(k: float, theta_deg: float) -> float:
    """Gesek statis minimum agar menggelinding tanpa slip (tanpa hambatan udara)."""
    return k / (1.0 + k) * math.tan(math.radians(theta_deg))


def theta_kritis_deg(mu_s: float, k: float) -> float:
    """Sudut maksimum agar masih menggelinding tanpa slip."""
    return math.degrees(math.atan(mu_s * (1.0 + k) / k))


def analitik_ideal(p: Params) -> dict:
    """Menggelinding tanpa hambatan udara: percepatan konstan."""
    a = G * math.sin(p.th) / (1.0 + p.k)
    t_L = math.sqrt(2.0 * p.L / a)
    return {"a": a, "t_L": t_L, "v_L": a * t_L, "f": p.k * p.M * a}


def analitik_selip(p: Params) -> dict:
    """Selip dari diam tanpa hambatan udara: percepatan translasi dan sudut konstan."""
    a = G * (math.sin(p.th) - p.mu_k * math.cos(p.th))
    aR = p.mu_k * G * math.cos(p.th) / p.k  # R*alpha
    return {"a": a, "aR": aR, "t_L": math.sqrt(2.0 * p.L / a), "s": 1.0 - aR / a}


def analitik_drag(p: Params, t) -> dict:
    """Menggelinding dengan hambatan udara kuadratik: m_eff dv/dt = F0 - c v^2 (solusi tanh)."""
    t = np.asarray(t, dtype=float)
    F0 = p.M * G * math.sin(p.th)
    me = p.M * (1.0 + p.k)
    c = p.c_drag
    q = math.sqrt(F0 * c) / me
    vt = math.sqrt(F0 / c)
    return {"v": vt * np.tanh(q * t), "x": (me / c) * np.log(np.cosh(q * t)),
            "t_L": math.acosh(math.exp(c * p.L / me)) / q, "v_terminal": vt}


def muat_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
