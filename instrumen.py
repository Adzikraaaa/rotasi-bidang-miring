"""instrumen.py - Rantai ukur: rotary encoder (sudut) + sensor jarak linier (posisi).

Rantai ukur
-----------
 phi(t) --[rotary encoder inkremental, kuadratur x4]--> cacah N(t) --[cuplik fs]--> fit kuadrat --> alpha
 x(t)   --[sensor jarak laser/ultrasonik]-------------> x_ukur(t) --[cuplik fs]--> fit kuadrat --> a_lin
 Rasio selip  s = 1 - (R*alpha)/a_lin   (s ~ 0: menggelinding; s > 0: selip)
"""
from __future__ import annotations

import math

import numpy as np

import rotasi as ro


def resolusi_encoder(ppr: int, kali: int, R: float) -> dict:
    """Resolusi sudut dan resolusi linier ekuivalen pada keliling roda."""
    dphi = 2 * math.pi / (ppr * kali)
    return {"counts_per_rev": ppr * kali, "dphi_rad": dphi, "dphi_deg": math.degrees(dphi),
            "dx_ekuivalen_m": R * dphi}


def frekuensi_pulsa_maks(w_maks: float, ppr: int) -> float:
    """Frekuensi pulsa fasa-A [Hz] pada kecepatan sudut maksimum."""
    return w_maks * ppr / (2 * math.pi)


def kuantisasi_encoder(phi, ppr: int, kali: int, offset: float = 0.0):
    res = 2 * math.pi / (ppr * kali)
    return np.floor(phi / res + offset) * res


def kuantisasi(x, resolusi: float, offset: float = 0.0):
    return np.floor(x / resolusi + offset) * resolusi


def _fit_kuadrat(t, y):
    """y = c0 + c1 t + 0.5 c2 t^2  ->  kembalikan c2."""
    return 2.0 * np.polyfit(t, y, 2)[0]


def ukur_dari_simulasi(hasil: dict, R_nom: float, sensor: dict, rng, dR: float = 0.0):
    """Terapkan model sensor pada keluaran simulasi (dicuplik pada fs; sampel terakhir tidak seragam dibuang).

    dR : selisih R sejati terhadap R nominal [m] (R_sejati = R_nom + dR). Karena alpha ~ 1/R pada
         kedua rezim (menggelinding maupun selip, a tetap), alpha sejati = alpha_sim*R_nom/R_sejati.
    Mengembalikan (a_rot = R_nom*alpha, a_lin).
    """
    t, x, phi = hasil["t"][:-1], hasil["x"][:-1], hasil["phi"][:-1]
    phi_q = kuantisasi_encoder(phi, sensor["encoder_ppr"], sensor["encoder_kali"], rng.random())
    x_n = x + rng.normal(0.0, sensor["sigma_jarak_m"], x.size)
    x_q = kuantisasi(x_n, sensor["resolusi_jarak_m"], rng.random())
    alpha = _fit_kuadrat(t, phi_q)
    a_lin = _fit_kuadrat(t, x_q)
    return R_nom * alpha * (R_nom / (R_nom + dR)), a_lin


def monte_carlo_percepatan(p: ro.Params, sensor: dict, n: int = 500, seed: int = 20260101):
    """Galat relatif a_ukur (dari encoder, R nominal) terhadap prediksi model (theta nominal).

    Sumber ketidakpastian: jari-jari (kaliper), sudut (inklinometer), kuantisasi encoder.
    Kebenaran dihitung dengan solusi analitik (hambatan udara disertakan) memakai R dan theta 'sejati'.
    """
    rng = np.random.default_rng(seed)
    fs = sensor["fs_Hz"]
    a_model = ro.analitik_ideal(p)["a"]
    galat = np.empty(n)
    for i in range(n):
        R_t = p.R + rng.normal(0.0, sensor["u_R_m"])
        th_t = p.theta_deg + rng.normal(0.0, sensor["u_theta_deg"])
        pt = ro.ubah(p, R=R_t, theta_deg=th_t)
        t_L = ro.analitik_drag(pt, 0.0)["t_L"]
        t = np.arange(0.0, t_L, 1.0 / fs)
        phi = ro.analitik_drag(pt, t)["x"] / R_t
        phi_q = kuantisasi_encoder(phi, sensor["encoder_ppr"], sensor["encoder_kali"], rng.random())
        a_est = p.R * _fit_kuadrat(t, phi_q)
        galat[i] = (a_est - a_model) / a_model
    # penjumlahan GUM (komponen tak berkorelasi) untuk perbandingan
    u_R = sensor["u_R_m"] / p.R
    u_th = (1.0 / math.tan(p.th)) * math.radians(sensor["u_theta_deg"])
    return {"galat_rel": galat, "mean": float(galat.mean()), "std": float(galat.std(ddof=1)),
            "u_R_rel": u_R, "u_theta_rel": u_th, "u_gabungan_gum": math.hypot(u_R, u_th)}


def deteksi_selip(p: ro.Params, sensor: dict, n: int = 200, seed: int = 7):
    """Rasio selip terukur s = 1 - a_rot/a_lin (rata-rata dan simpangan baku dari n pengulangan)."""
    rng = np.random.default_rng(seed)
    p_s = ro.ubah(p, dt=1.0 / sensor["fs_Hz"])
    h = ro.simulasi(p_s)
    s = np.empty(n)
    for i in range(n):
        a_rot, a_lin = ukur_dari_simulasi(h, p.R, sensor, rng, dR=rng.normal(0.0, sensor['u_R_m']))
        s[i] = 1.0 - a_rot / a_lin
    s_sejati = 1.0 - p.R * h["w"][-1] / h["v"][-1]
    return {"s_mean": float(s.mean()), "s_std": float(s.std(ddof=1)), "s_sejati": float(s_sejati)}
