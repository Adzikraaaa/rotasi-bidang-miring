"""run_all.py - Menjalankan seluruh alur: verifikasi -> eksperimen numerik -> instrumentasi -> grafik.

Pemakaian:  python run_all.py [--config config.json] [--out output]
Semua parameter berada di config.json. Keluaran: output/data/*.csv, output/fig/*.png, output/ringkasan.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import instrumen as ins
import rotasi as ro

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def tulis_csv(path, header, baris):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(baris)


# ======================================================================= VERIFIKASI
def rhs_reg(t, z, p, eps):
    """Formulasi independen tanpa kendala: gesek diregularisasi f = mu_k N tanh(u/eps)."""
    x, v, w = z
    f = p.mu_k * p.M * ro.G * math.cos(p.th) * math.tanh((v - p.R * w) / eps)
    a = (p.M * ro.G * math.sin(p.th) - p.c_drag * v * abs(v) - f) / p.M
    return [v, a, f * p.R / p.I]


def t_L_reg(p, eps):
    ev = lambda t, z, p, eps: z[0] - p.L
    ev.terminal = True
    sol = solve_ivp(rhs_reg, (0, 10), [0, 0, 0], args=(p, eps), method="Radau", events=ev,
                    rtol=1e-10, atol=1e-12)
    return float(sol.t_events[0][0])


def verifikasi(cfg, p0, figdir):
    out = {}
    # V1 - pembanding analitik (ideal, tanpa udara)
    p = ro.ubah(p0, c_drag=0.0)
    h, an = ro.simulasi(p), ro.analitik_ideal(p)
    out["V1"] = {"t_L_sim": h["t_L"], "t_L_analitik": an["t_L"],
                 "galat_rel_t_L": abs(h["t_L"] - an["t_L"]) / an["t_L"],
                 "galat_rel_v_L": abs(h["v"][-1] - an["v_L"]) / an["v_L"]}

    # V2 - pembanding analitik dengan hambatan udara (solusi tanh)
    h = ro.simulasi(p0)
    an = ro.analitik_drag(p0, h["t"])
    out["V2"] = {"t_L_sim": h["t_L"], "t_L_analitik": an["t_L"],
                 "galat_rel_t_L": abs(h["t_L"] - an["t_L"]) / an["t_L"],
                 "galat_abs_x_maks_m": float(np.max(np.abs(h["x"] - an["x"]))),
                 "selisih_t_L_vs_ideal_pct": 100 * (h["t_L"] - ro.analitik_ideal(p0)["t_L"]) / ro.analitik_ideal(p0)["t_L"]}

    # V3 - konvergensi terhadap dt (c diperbesar 100x agar galat diskretisasi > galat pembulatan)
    pc = ro.ubah(p0, c_drag=p0.c_drag * 100)
    T = 1.0
    x_ref = ro.analitik_drag(pc, T)["x"]
    dts = [0.2, 0.1, 0.05, 0.025]
    kon = {}
    for met in ("euler", "rk4"):
        gal = [abs(ro.simulasi(ro.ubah(pc, dt=d, metode=met), t_max=T, berhenti_di_L=False)["x"][-1] - x_ref) for d in dts]
        orde = [math.log(gal[i] / gal[i + 1]) / math.log(2) for i in range(len(gal) - 1)]
        kon[met] = {"dt": dts, "galat": gal, "orde": orde}
    out["V3"] = kon
    plt.figure(figsize=(4.6, 3.4))
    for met, mk in (("euler", "o-"), ("rk4", "s-")):
        plt.loglog(dts, kon[met]["galat"], mk, label=f"{met.upper()} (orde ~ {np.mean(kon[met]['orde']):.2f})")
    plt.xlabel("Langkah waktu $\\Delta t$ (s)"); plt.ylabel("Galat posisi $|x_{sim}-x_{analitik}|$ pada $t=1$ s (m)")
    plt.title("Uji konvergensi terhadap $\\Delta t$"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig7_konvergensi.png")); plt.close()

    # V4 - neraca energi (menggelinding, selip dari diam, selip dengan putaran awal)
    kasus = {"menggelinding 20 deg": p0,
             "selip 50 deg (k=0,5)": ro.ubah(p0, theta_deg=50.0),
             "selip + putaran awal (w0=-60 rad/s, 30 deg)": ro.ubah(p0, theta_deg=30.0, w0=-60.0)}
    ener = {}
    plt.figure(figsize=(4.6, 3.4))
    for nama, pk in kasus.items():
        hk = ro.simulasi(pk)
        res = ro.residu_energi(pk, hk)
        pot = pk.M * ro.G * math.sin(pk.th) * hk["x"][-1]
        ener[nama] = {"residu_maks_J": float(np.max(np.abs(res))), "residu_rel": float(np.max(np.abs(res)) / pot),
                      "W_gesek_J": float(hk["W_gesek"][-1])}
        plt.semilogy(hk["t"], np.abs(res) + 1e-18, label=nama)
    plt.xlabel("$t$ (s)"); plt.ylabel("|Residu energi| (J)"); plt.title("Uji neraca energi")
    plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig8_energi.png")); plt.close()
    out["V4"] = ener

    # V5 - formula selip dan sudut kritis
    ps = ro.ubah(p0, c_drag=0.0, theta_deg=50.0)
    hs, ans = ro.simulasi(ps), ro.analitik_selip(ps)
    a_sim = hs["v"][-1] / hs["t"][-1]
    aR_sim = ps.R * hs["w"][-1] / hs["t"][-1]
    out["V5_selip"] = {"a_sim": a_sim, "a_analitik": ans["a"], "aR_sim": aR_sim, "aR_analitik": ans["aR"],
                       "galat_rel_a": abs(a_sim - ans["a"]) / ans["a"], "galat_rel_aR": abs(aR_sim - ans["aR"]) / ans["aR"]}
    krit = {}
    for nama, k in (("gelang_tipis", 1.0), ("silinder_pejal", 0.5), ("bola_pejal", 0.4)):
        pk = ro.ubah(p0, c_drag=0.0, k=k)
        lo, hi = 5.0, 80.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            slip = ro.simulasi(ro.ubah(pk, theta_deg=mid))["S_selip"][-1] > 1e-6
            lo, hi = (lo, mid) if slip else (mid, hi)
        krit[nama] = {"theta_c_sim_deg": hi, "theta_c_analitik_deg": ro.theta_kritis_deg(pk.mu_s, k),
                      "mu_min_formula_20deg": ro.mu_min(k, 20.0)}
    out["V5_kritis"] = krit

    # V6 - pembanding independen: formulasi gesek teregularisasi + Radau (scipy)
    reg = {}
    for nama, pk in (("menggelinding 20 deg", p0), ("selip 50 deg", ro.ubah(p0, theta_deg=50.0))):
        t_ref = ro.simulasi(pk)["t_L"]
        reg[nama] = {"t_L_kendala": t_ref,
                     "eps": {str(e): {"t_L_reg": (tr := t_L_reg(pk, e)), "galat_rel": abs(tr - t_ref) / t_ref}
                             for e in (1e-2, 1e-3, 1e-4)}}
    out["V6"] = reg
    return out


# ======================================================================= EKSPERIMEN
def ringkas_lari(p, h):
    tL = h["t_L"]
    vL, wL = h["v"][-1], h["w"][-1]
    pot = p.M * ro.G * math.sin(p.th) * p.L
    return {"t_L": tL, "v_L": vL, "a_eff": vL / tL, "aR_eff": p.R * wL / tL, "s_akhir": 1 - p.R * wL / vL,
            "S_selip": h["S_selip"][-1], "frak_disipasi": h["W_gesek"][-1] / pot}


def eksperimen(cfg, p0, figdir, datadir):
    E = cfg["eksperimen"]
    res = {}
    sudut = E["sudut_deg"]

    # --- E1: variasi sudut x bentuk
    baris, tabel = [], {}
    for nama, k in E["bentuk"].items():
        for th in sudut:
            pk = ro.ubah(p0, k=k, theta_deg=th)
            r = ringkas_lari(pk, ro.simulasi(pk))
            thc = ro.theta_kritis_deg(pk.mu_s, k)
            tabel[(nama, th)] = r
            baris.append([nama, k, th, round(thc, 2), "selip" if th > thc else "menggelinding"] +
                         [r[c] for c in ("t_L", "a_eff", "aR_eff", "s_akhir", "S_selip", "frak_disipasi")])
    tulis_csv(os.path.join(datadir, "E1_sudut_bentuk.csv"),
              ["bentuk", "k", "theta_deg", "theta_kritis_deg", "rezim", "t_L_s", "a_eff_m_s2", "aR_eff_m_s2",
               "rasio_selip_akhir", "jarak_selip_m", "frak_energi_disipasi"], baris)
    res["E1"] = {f"{n}|{t}": v for (n, t), v in tabel.items()}

    # Fig 1: lintasan dasar & kasus selip
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for a_, th in zip(ax, (p0.theta_deg, 50.0)):
        pk = ro.ubah(p0, theta_deg=th)
        h = ro.simulasi(pk)
        a_.plot(h["t"], h["v"], label="$v$ (pusat massa)")
        a_.plot(h["t"], pk.R * h["w"], "--", label="$R\\omega$ (titik terluar)")
        a_.set_title(f"$\\theta$ = {th:.0f}\u00b0, $\\mu_s$ = {pk.mu_s}, k = {pk.k}")
        a_.set_xlabel("$t$ (s)")
    ax[0].set_ylabel("Kecepatan (m/s)"); ax[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig1_lintasan.png")); plt.close(fig)

    # Fig 2: percepatan vs sudut (silinder pejal), simulasi vs analitik
    th_g = np.linspace(5, 55, 200)
    ak = {"a": [], "aR": []}
    for th in th_g:
        pk = ro.ubah(p0, theta_deg=th, c_drag=0.0)
        if th <= ro.theta_kritis_deg(pk.mu_s, pk.k):
            a = ro.analitik_ideal(pk)["a"]; ak["a"].append(a); ak["aR"].append(a)
        else:
            s = ro.analitik_selip(pk); ak["a"].append(s["a"]); ak["aR"].append(s["aR"])
    plt.figure(figsize=(4.8, 3.5))
    plt.plot(th_g, ak["a"], "-", label="$a$ analitik"); plt.plot(th_g, ak["aR"], "--", label="$R\\alpha$ analitik")
    plt.plot(sudut, [tabel[("silinder_pejal", t)]["a_eff"] for t in sudut], "o", label="$a$ simulasi")
    plt.plot(sudut, [tabel[("silinder_pejal", t)]["aR_eff"] for t in sudut], "x", label="$R\\alpha$ simulasi")
    thc = ro.theta_kritis_deg(p0.mu_s, 0.5)
    plt.axvline(thc, color="k", ls=":"); plt.text(thc + 0.5, 1, f"$\\theta_c$={thc:.1f}\u00b0", fontsize=8)
    plt.xlabel("Sudut bidang miring $\\theta$ (derajat)"); plt.ylabel("Percepatan (m/s$^2$)")
    plt.title("Silinder pejal: translasi vs rotasi"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig2_percepatan_vs_sudut.png")); plt.close()

    # Fig 3: waktu tempuh vs sudut per bentuk
    plt.figure(figsize=(4.8, 3.5))
    for nama, k in E["bentuk"].items():
        plt.plot(sudut, [tabel[(nama, t)]["t_L"] for t in sudut], "o-", label=f"{nama} (k={k:.2f}, $\\theta_c$={ro.theta_kritis_deg(p0.mu_s, k):.0f}\u00b0)")
    plt.xlabel("Sudut bidang miring $\\theta$ (derajat)"); plt.ylabel("Waktu tempuh $t_L$ untuk $L$ = 1 m (s)")
    plt.title("Pengaruh bentuk dan sudut"); plt.legend(fontsize=6.5); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig3_waktu_vs_sudut_bentuk.png")); plt.close()

    # --- E2: bentuk pada sudut tetap (kontrol: M, R, mu, theta sama)
    th2 = E["sudut_bentuk_deg"]
    baris, e2 = [], {}
    for nama, k in E["bentuk"].items():
        pk = ro.ubah(p0, k=k, theta_deg=th2)
        r = ringkas_lari(pk, ro.simulasi(pk))
        an = ro.analitik_ideal(ro.ubah(pk, c_drag=0.0))
        e2[nama] = {**r, "t_L_ideal": an["t_L"], "mu_min": ro.mu_min(k, th2), "gesek_f_N": an["f"]}
        baris.append([nama, k, r["t_L"], an["t_L"], r["a_eff"], ro.mu_min(k, th2), an["f"]])
    tulis_csv(os.path.join(datadir, "E2_bentuk.csv"),
              ["bentuk", "k", "t_L_sim_s", "t_L_analitik_s", "a_eff_m_s2", "mu_min", "gaya_gesek_N"], baris)
    res["E2"] = e2
    plt.figure(figsize=(4.8, 3.5))
    nm = list(e2)
    plt.bar(nm, [e2[n]["t_L"] for n in nm], color="#6aa5d8", label="simulasi")
    plt.plot(nm, [e2[n]["t_L_ideal"] for n in nm], "ko", label="analitik (tanpa udara)")
    for i, n in enumerate(nm):
        plt.text(i, e2[n]["t_L"] + 0.02, f"$\\mu_{{min}}$={e2[n]['mu_min']:.3f}", ha="center", fontsize=7)
    plt.xticks(rotation=15, fontsize=7); plt.ylabel("Waktu tempuh $t_L$ (s)")
    plt.title(f"Urutan tiba pada $\\theta$ = {th2:.0f}\u00b0"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig4_bentuk.png")); plt.close()

    # --- E3: variasi mu_s pada sudut tetap (silinder pejal)
    th3 = E["sudut_mu_deg"]
    rasio = E["rasio_mu_k_terhadap_mu_s"]
    baris, e3 = [], {}
    for mu in E["mu_s"]:
        pk = ro.ubah(p0, theta_deg=th3, mu_s=mu, mu_k=rasio * mu)
        r = ringkas_lari(pk, ro.simulasi(pk))
        e3[str(mu)] = r
        baris.append([mu, rasio * mu, r["t_L"], r["a_eff"], r["aR_eff"], r["s_akhir"], r["S_selip"], r["frak_disipasi"]])
    tulis_csv(os.path.join(datadir, "E3_mu.csv"),
              ["mu_s", "mu_k", "t_L_s", "a_eff", "aR_eff", "rasio_selip_akhir", "jarak_selip_m", "frak_energi_disipasi"], baris)
    res["E3"] = {"mu_min": ro.mu_min(p0.k, th3), "data": e3}
    mus = E["mu_s"]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.3))
    ax[0].plot(mus, [e3[str(m)]["t_L"] for m in mus], "o-"); ax[0].axvline(ro.mu_min(p0.k, th3), color="k", ls=":")
    ax[0].text(ro.mu_min(p0.k, th3) + 0.01, ax[0].get_ylim()[0] + 0.01, "$\\mu_{min}$", fontsize=8)
    ax[0].set_xlabel("$\\mu_s$ (-)"); ax[0].set_ylabel("Waktu tempuh $t_L$ (s)"); ax[0].set_title(f"Waktu tempuh, $\\theta$ = {th3:.0f}\u00b0")
    ax[1].plot(mus, [e3[str(m)]["S_selip"] for m in mus], "s-", color="tab:red")
    ax[1].set_xlabel("$\\mu_s$ (-)"); ax[1].set_ylabel("Jarak selip total $\\int |u|dt$ (m)", color="tab:red")
    ax2 = ax[1].twinx(); ax2.plot(mus, [100 * e3[str(m)]["frak_disipasi"] for m in mus], "^--", color="tab:green")
    ax2.set_ylabel("Energi terdisipasi (% dari $MgL\\sin\\theta$)", color="tab:green"); ax2.grid(False)
    ax[1].set_title("Selip dan disipasi energi")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig5_mu.png")); plt.close(fig)

    # --- E4: kebebasan terhadap M dan R (kontrol)
    baris = []
    for M in E["M_kg"]:
        for R in E["R_m"]:
            # c_drag tetap dari baseline x (R/R0) agar luas frontal ikut berubah; M dibebaskan
            pk = ro.ubah(p0, M=M, R=R, c_drag=p0.c_drag * R / p0.R)
            r = ringkas_lari(pk, ro.simulasi(pk))
            baris.append([M, R, r["t_L"], r["a_eff"]])
    tulis_csv(os.path.join(datadir, "E4_M_R.csv"), ["M_kg", "R_m", "t_L_s", "a_eff_m_s2"], baris)
    tl = [b[2] for b in baris]
    res["E4"] = {"t_L_min": min(tl), "t_L_maks": max(tl), "selisih_pct": 100 * (max(tl) - min(tl)) / min(tl),
                 "tabel": baris}
    return res


# ======================================================================= INSTRUMENTASI
def instrumentasi(cfg, p0, figdir, datadir):
    S = cfg["sensor"]
    out = {}
    h = ro.simulasi(p0)
    w_maks = h["w"][-1]
    enc = ins.resolusi_encoder(S["encoder_ppr"], S["encoder_kali"], p0.R)
    out["encoder"] = {**enc, "w_maks_rad_s": w_maks, "f_pulsa_Hz": ins.frekuensi_pulsa_maks(w_maks, S["encoder_ppr"]),
                      "f_maks_encoder_Hz": S["encoder_f_maks_Hz"],
                      "cacah_per_cuplik": w_maks / S["fs_Hz"] / enc["dphi_rad"]}
    mc = ins.monte_carlo_percepatan(p0, S)
    out["mc_percepatan"] = {k: v for k, v in mc.items() if k != "galat_rel"}
    g = mc["galat_rel"] * 100
    plt.figure(figsize=(4.8, 3.4))
    plt.hist(g, bins=30, density=True, alpha=0.7, label="Monte Carlo (n=500)")
    xs = np.linspace(g.min(), g.max(), 200)
    sg = mc["u_gabungan_gum"] * 100
    plt.plot(xs, np.exp(-0.5 * ((xs - g.mean()) / sg) ** 2) / (sg * math.sqrt(2 * math.pi)), "r-",
             label=f"Normal GUM ($u$={sg:.2f} %)")
    plt.xlabel("Galat relatif $a_{ukur}$ terhadap prediksi model (%)"); plt.ylabel("Kerapatan")
    plt.title("Rantai ukur encoder: $a = R\\alpha$"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig9_encoder_mc.png")); plt.close()

    sudut = cfg["eksperimen"]["sudut_deg"]
    ds = [ins.deteksi_selip(ro.ubah(p0, theta_deg=th), S) for th in sudut]
    tulis_csv(os.path.join(datadir, "F_deteksi_selip.csv"), ["theta_deg", "s_sejati", "s_ukur_mean", "s_ukur_std"],
              [[th, d["s_sejati"], d["s_mean"], d["s_std"]] for th, d in zip(sudut, ds)])
    sig = max(d["s_std"] for d, th in zip(ds, sudut) if th <= ro.theta_kritis_deg(p0.mu_s, p0.k))
    out["deteksi_selip"] = {"ambang_3sigma": 3 * sig, "data": {str(th): d for th, d in zip(sudut, ds)}}
    plt.figure(figsize=(4.8, 3.4))
    plt.errorbar(sudut, [100 * d["s_mean"] for d in ds], yerr=[300 * d["s_std"] for d in ds], fmt="o", capsize=3,
                 label="$s$ terukur ($\\pm 3\\sigma$)")
    plt.plot(sudut, [100 * d["s_sejati"] for d in ds], "k--", label="$s$ sejati (simulasi)")
    plt.axhline(300 * sig, color="r", ls=":", label="ambang deteksi 3$\\sigma$")
    plt.xlabel("Sudut bidang miring $\\theta$ (derajat)"); plt.ylabel("Rasio selip $s = 1-R\\alpha/a$ (%)")
    plt.title("Deteksi selip dari dua sensor"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "fig10_deteksi_selip.png")); plt.close()

    # sensitivitas sudut kritis terhadap ketidakpastian mu_s (rambat ketidakpastian)
    for u_mu in (0.02, 0.05):
        lo = ro.theta_kritis_deg(p0.mu_s - u_mu, p0.k); hi = ro.theta_kritis_deg(p0.mu_s + u_mu, p0.k)
        out.setdefault("sensitivitas_theta_c", {})[f"u_mu_{u_mu}"] = {"theta_c_min": lo, "theta_c_maks": hi}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    cfg = ro.muat_config(a.config)
    figdir, datadir = os.path.join(a.out, "fig"), os.path.join(a.out, "data")
    os.makedirs(figdir, exist_ok=True); os.makedirs(datadir, exist_ok=True)
    p0 = ro.params_dari_config(cfg)
    ring = {"parameter_dasar": {"M_kg": p0.M, "R_m": p0.R, "k": p0.k, "theta_deg": p0.theta_deg, "L_m": p0.L,
                                "mu_s": p0.mu_s, "mu_k": p0.mu_k, "c_drag_kg_m": p0.c_drag, "dt_s": p0.dt}}
    print("[1/3] Verifikasi ..."); ring["verifikasi"] = verifikasi(cfg, p0, figdir)
    print("[2/3] Eksperimen numerik ..."); ring["eksperimen"] = eksperimen(cfg, p0, figdir, datadir)
    print("[3/3] Instrumentasi ..."); ring["instrumentasi"] = instrumentasi(cfg, p0, figdir, datadir)
    with open(os.path.join(a.out, "ringkasan.json"), "w", encoding="utf-8") as f:
        json.dump(ring, f, indent=2, ensure_ascii=False, default=float)
    print("Selesai. Lihat", a.out)


if __name__ == "__main__":
    main()
